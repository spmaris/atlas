// Consecutive tokens of one sequence without snapshots, as three stages over all of them: a preparation
// launch (conv, q/k norms, gate and decay) whose rows are independent, one recurrence launch over up to
// kGdnChunkRows tokens, and the output norm with the conv tail. A token owns gdn_chunk_stride floats of
// scratch; each array is contiguous over the tokens of a launch. Key and value dimension are kCachedDim and
// the conv kernel is kGdnChunkKernel.
constexpr uint32_t kGdnChunkRows = 512u;
constexpr uint32_t kGdnChunkTable = 64u;  // tokens whose pointers one preparation or output launch takes
constexpr uint32_t kGdnChunkTile = 16u;   // tokens whose k and q the recurrence holds in LDS at once
constexpr uint32_t kGdnChunkKernel = 4u;
constexpr uint32_t kGdnChunkTaps = kGdnChunkKernel - 1u;
constexpr uint32_t kGdnChunkThreads = 256u;
// Fewer tokens than this run the single launch.
constexpr uint32_t kGdnChunkMin = 4u;

struct GdnShape {
    uint64_t key_heads, value_heads, key_width, value_width, channels;
};

// `qkv[kGdnChunkTaps + r]` belongs to token r of the table; the entries before it to the tokens before it.
struct GdnPrepRows {
    const float* qkv[kGdnChunkTaps + kGdnChunkTable];
    const float* beta[kGdnChunkTable];
    const float* alpha[kGdnChunkTable];
};

struct GdnOutRows {
    const float* z[kGdnChunkTable];
    float* output[kGdnChunkTable];
};

struct GdnScratch {
    float *q, *k, *v, *raw, *beta, *decay;
};

__device__ __forceinline__ float gdn_fence(uint32_t i, float x) {
    // Keeps the scheduler from hoisting every k/q load, as the barriers of the single launch do.
    if ((i & 15u) == 15u) asm volatile("" : "+v"(x) :: "memory");
    return x;
}

// One workgroup per (key head, token); `first` is the launch's first token of the chunk, and inputs older
// than the chunk come from the conv state.
__global__ __launch_bounds__(kGdnChunkThreads) void gdn_chunk_prep(
    FlowGate gate, const GdnPrepRows rows, const GdnShape shape, const GdnScratch s, const unsigned char* conv,
    const unsigned char* a_log, const unsigned char* dt_bias, const float* conv_state, uint32_t first,
    float l2_epsilon, float query_scale, uint32_t dtype, uint32_t bf16) {
    atlas_flow_wait(gate);
    __shared__ float q[kCachedDim], k[kCachedDim], inverse[2];
    const uint32_t kh = blockIdx.x, r = blockIdx.y, at = first + r;
    const uint32_t repeat = static_cast<uint32_t>(shape.value_heads / shape.key_heads);
    if (threadIdx.x < repeat) {
        const uint64_t h = static_cast<uint64_t>(kh) * repeat + threadIdx.x;
        const uint64_t slot = static_cast<uint64_t>(at) * shape.value_heads + h;
        s.beta[slot] = atlas_q4_round(atlas_q4_sigmoid(rows.beta[r][h]), bf16);
        const float rate = __fmul_rn(-atlas_exp_rounded(atlas_q4_weight(a_log, h, dtype)),
                                     softplus(__fadd_rn(rows.alpha[r][h], atlas_q4_weight(dt_bias, h, dtype))));
        s.decay[slot] = atlas_exp_rounded(rate);
    }
    const uint32_t v_items = repeat * kCachedDim;
    for (uint32_t item = threadIdx.x; item < 2u * kCachedDim + v_items; item += blockDim.x) {
        const uint64_t channel = item < kCachedDim        ? kh * kCachedDim + item
                                 : item < 2u * kCachedDim ? shape.key_width + kh * kCachedDim + (item - kCachedDim)
                                                          : 2u * shape.key_width +
                                                                kh * static_cast<uint64_t>(v_items) +
                                                                (item - 2u * kCachedDim);
        float accumulator = 0.0f;
        for (uint32_t t = 0; t < kGdnChunkTaps; ++t) {
            const float x = at + t >= kGdnChunkTaps ? rows.qkv[r + t][channel]
                                                    : conv_state[channel * kGdnChunkTaps + at + t];
            accumulator = __fadd_rn(accumulator,
                                    __fmul_rn(x, atlas_q4_weight(conv, channel * kGdnChunkKernel + t, dtype)));
        }
        accumulator = __fadd_rn(
            accumulator, __fmul_rn(rows.qkv[r + kGdnChunkTaps][channel],
                                   atlas_q4_weight(conv, channel * kGdnChunkKernel + kGdnChunkTaps, dtype)));
        const float activated = atlas_q4_round(atlas_q4_silu(atlas_q4_round(accumulator, bf16)), bf16);
        if (item < kCachedDim) {
            q[item] = activated;
        } else if (item < 2u * kCachedDim) {
            k[item - kCachedDim] = activated;
        } else {
            s.v[at * shape.value_width + kh * static_cast<uint64_t>(v_items) + (item - 2u * kCachedDim)] = activated;
        }
    }
    __syncthreads();
    if (threadIdx.x < 2u) {
        const float* source = threadIdx.x == 0u ? q : k;
        float sum = 0.0f;
        for (uint32_t i = 0; i < kCachedDim; ++i) sum = __fadd_rn(sum, __fmul_rn(source[i], source[i]));
        inverse[threadIdx.x] = __fdiv_rn(1.0f, sqrtf(__fadd_rn(sum, l2_epsilon)));
    }
    __syncthreads();
    if (threadIdx.x < kCachedDim) {
        const uint64_t slot = at * shape.key_width + kh * kCachedDim + threadIdx.x;
        s.q[slot] = __fmul_rn(__fmul_rn(q[threadIdx.x], inverse[0]), query_scale);
        s.k[slot] = __fmul_rn(k[threadIdx.x], inverse[1]);
    }
    atlas_flow_done(gate);
}

// One workgroup per value head: thread j keeps column j of the head's state in registers over all tokens,
// with the sums of the single launch in its order. k and q are staged through LDS a tile at a time.
__global__ __launch_bounds__(kCachedDim) void gdn_chunk_recurrence(FlowGate gate, const GdnShape shape,
                                                                  const GdnScratch s, uint32_t count, uint32_t bf16,
                                                                  float* recurrent) {
    atlas_flow_wait(gate);
    __shared__ __align__(16) float k[kGdnChunkTile][kCachedDim], q[kGdnChunkTile][kCachedDim];
    __shared__ float decays[kGdnChunkTile], betas[kGdnChunkTile];
    const uint32_t head = blockIdx.x, j = threadIdx.x;
    const uint32_t kh = head / static_cast<uint32_t>(shape.value_heads / shape.key_heads);
    float* state = recurrent + static_cast<uint64_t>(head) * kCachedDim * kCachedDim;
    float column[kCachedDim];
#pragma unroll
    for (uint32_t i = 0; i < kCachedDim; ++i) column[i] = state[i * kCachedDim + j];
    constexpr uint32_t quads = kCachedDim / 4u;
    for (uint32_t start = 0; start < count; start += kGdnChunkTile) {
        const uint32_t used = count - start < kGdnChunkTile ? count - start : kGdnChunkTile;
        float v[kGdnChunkTile];
#pragma unroll
        for (uint32_t u = 0; u < kGdnChunkTile; ++u) {
            v[u] = u < used ? s.v[(start + u) * shape.value_width + head * kCachedDim + j] : 0.0f;
        }
        __syncthreads();
        for (uint32_t item = threadIdx.x; item < used * quads; item += blockDim.x) {
            const uint32_t u = item / quads, a = item % quads;
            const uint64_t at = (start + u) * shape.key_width + kh * kCachedDim + a * 4u;
            *reinterpret_cast<float4*>(&k[u][a * 4u]) = *reinterpret_cast<const float4*>(s.k + at);
            *reinterpret_cast<float4*>(&q[u][a * 4u]) = *reinterpret_cast<const float4*>(s.q + at);
        }
        if (threadIdx.x < used) {
            const uint64_t slot = (start + threadIdx.x) * shape.value_heads + head;
            decays[threadIdx.x] = s.decay[slot];
            betas[threadIdx.x] = s.beta[slot];
        }
        __syncthreads();
        for (uint32_t u = 0; u < used; ++u) {
            const float decay = decays[u];
            float kv = 0.0f;
            float result = 0.0f;
#pragma unroll
            for (uint32_t i = 0; i < kCachedDim; ++i) {
                column[i] = __fmul_rn(column[i], decay);
                kv = gdn_fence(i, __fadd_rn(kv, __fmul_rn(column[i], k[u][i])));
            }
            const float delta = __fmul_rn(__fsub_rn(v[u], kv), betas[u]);
#pragma unroll
            for (uint32_t i = 0; i < kCachedDim; ++i) {
                column[i] = __fadd_rn(column[i], __fmul_rn(k[u][i], delta));
                result = gdn_fence(i, __fadd_rn(result, __fmul_rn(column[i], q[u][i])));
            }
            s.raw[(start + u) * shape.value_width + head * kCachedDim + j] = atlas_q4_round(result, bf16);
        }
    }
#pragma unroll
    for (uint32_t i = 0; i < kCachedDim; ++i) state[i * kCachedDim + j] = column[i];
    atlas_flow_done(gate);
}

// The output norm and z gate, one workgroup per (value head, token).
__global__ __launch_bounds__(kCachedDim) void gdn_chunk_output(FlowGate gate, const GdnOutRows rows,
                                                              const GdnShape shape, const float* raw,
                                                              const unsigned char* norm, uint32_t first,
                                                              float norm_epsilon, uint32_t dtype, uint32_t bf16) {
    atlas_flow_wait(gate);
    __shared__ float lds[kCachedDim], scale;
    const uint64_t at = static_cast<uint64_t>(blockIdx.x) * kCachedDim + threadIdx.x;
    const float h = raw[(first + blockIdx.y) * shape.value_width + at];
    lds[threadIdx.x] = h;
    __syncthreads();
    if (threadIdx.x == 0u) {
        float sum = 0.0f;
        for (uint32_t i = 0; i < kCachedDim; ++i) sum = __fadd_rn(sum, __fmul_rn(lds[i], lds[i]));
        scale = __fdiv_rn(1.0f, sqrtf(__fadd_rn(__fdiv_rn(sum, static_cast<float>(kCachedDim)), norm_epsilon)));
    }
    __syncthreads();
    const float normed = atlas_q4_round(__fmul_rn(h, scale), bf16);
    const float scaled = atlas_q4_round(__fmul_rn(atlas_q4_weight(norm, threadIdx.x, dtype), normed), bf16);
    rows.output[blockIdx.y][at] =
        atlas_q4_round(__fmul_rn(scaled, atlas_q4_sigmoid(rows.z[blockIdx.y][at])), bf16);
    atlas_flow_done(gate);
}

// The conv tail after `count` tokens: `last` holds the qkv of the final kGdnChunkTaps of them.
struct GdnLast {
    const float* qkv[kGdnChunkTaps];
};

__global__ __launch_bounds__(kGdnChunkThreads) void gdn_chunk_tail(FlowGate gate, const GdnLast last,
                                                                  uint64_t channels, uint32_t count,
                                                                  float* conv_state) {
    atlas_flow_wait(gate);
    const uint64_t c = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (c < channels) {
        float values[kGdnChunkTaps];
        float* tail = conv_state + c * kGdnChunkTaps;
        for (uint32_t t = 0; t < kGdnChunkTaps; ++t) {
            values[t] = count + t >= kGdnChunkTaps ? last.qkv[t][c] : tail[count + t];
        }
        for (uint32_t t = 0; t < kGdnChunkTaps; ++t) tail[t] = values[t];
    }
    atlas_flow_done(gate);
}

inline uint64_t gdn_chunk_stride(const GdnShape& shape) {
    return 2u * (shape.key_width + shape.value_width + shape.value_heads);
}

// The weights, states and constants the stages share.
struct GdnChunk {
    const unsigned char *conv, *a_log, *dt_bias, *norm;
    float *conv_state, *recurrent;
    float l2_epsilon, norm_epsilon, query_scale;
    uint32_t dtype, bf16;
};

// The per-token spans of the tokens of one launch of the recurrence, as the entry point takes them.
struct GdnViews {
    const void* const* qkv;
    const uint64_t* qkv_offsets;
    const void* const* z;
    const uint64_t* z_offsets;
    const void* const* beta;
    const uint64_t* beta_offsets;
    const void* const* alpha;
    const uint64_t* alpha_offsets;
    void* const* outputs;
    const uint64_t* output_offsets;
};

// The stages of `count` <= kGdnChunkRows tokens.
int32_t launch_gdn_chunk(const GdnShape& shape, const GdnChunk& w, const GdnViews& v, float* scratch, uint32_t count) {
    GdnScratch s = {};
    s.q = scratch;
    s.k = s.q + count * shape.key_width;
    s.v = s.k + count * shape.key_width;
    s.raw = s.v + count * shape.value_width;
    s.beta = s.raw + count * shape.value_width;
    s.decay = s.beta + count * shape.value_heads;
    const uint32_t heads = static_cast<uint32_t>(shape.key_heads);
    const uint32_t value_heads = static_cast<uint32_t>(shape.value_heads);
    for (uint32_t start = 0; start < count; start += kGdnChunkTable) {
        const uint32_t group = count - start < kGdnChunkTable ? count - start : kGdnChunkTable;
        GdnPrepRows rows = {};
        // Tokens before this launch's first are in the conv state.
        for (uint32_t t = start < kGdnChunkTaps ? kGdnChunkTaps - start : 0u; t < kGdnChunkTaps + group; ++t) {
            const uint32_t n = start + t - kGdnChunkTaps;
            rows.qkv[t] = atlas_input_at(v.qkv[n], v.qkv_offsets[n]);
        }
        for (uint32_t r = 0; r < group; ++r) {
            rows.beta[r] = atlas_input_at(v.beta[start + r], v.beta_offsets[start + r]);
            rows.alpha[r] = atlas_input_at(v.alpha[start + r], v.alpha_offsets[start + r]);
        }
        const int32_t status = ATLAS_HIP_FLOW(gdn_chunk_prep, dim3(heads, group), dim3(kGdnChunkThreads), 0, nullptr,
                                              rows, shape, s, w.conv, w.a_log, w.dt_bias, w.conv_state, start,
                                              w.l2_epsilon, w.query_scale, w.dtype, w.bf16);
        if (status != 0) return status;
    }
    int32_t status = ATLAS_HIP_FLOW(gdn_chunk_recurrence, dim3(value_heads), dim3(kCachedDim), 0, nullptr, shape, s,
                                    count, w.bf16, w.recurrent);
    if (status != 0) return status;
    for (uint32_t start = 0; start < count; start += kGdnChunkTable) {
        const uint32_t group = count - start < kGdnChunkTable ? count - start : kGdnChunkTable;
        GdnOutRows rows = {};
        for (uint32_t r = 0; r < group; ++r) {
            rows.z[r] = atlas_input_at(v.z[start + r], v.z_offsets[start + r]);
            rows.output[r] = atlas_output_at(v.outputs[start + r], v.output_offsets[start + r]);
        }
        status = ATLAS_HIP_FLOW(gdn_chunk_output, dim3(value_heads, group), dim3(kCachedDim), 0, nullptr, rows, shape,
                                s.raw, w.norm, start, w.norm_epsilon, w.dtype, w.bf16);
        if (status != 0) return status;
    }
    GdnLast last = {};
    for (uint32_t t = count < kGdnChunkTaps ? kGdnChunkTaps - count : 0u; t < kGdnChunkTaps; ++t) {
        const uint32_t n = count + t - kGdnChunkTaps;
        last.qkv[t] = atlas_input_at(v.qkv[n], v.qkv_offsets[n]);
    }
    return ATLAS_HIP_FLOW(gdn_chunk_tail, dim3(atlas_q4_grid(shape.channels, kGdnChunkThreads)),
                          dim3(kGdnChunkThreads), 0, nullptr, last, shape.channels, count, w.conv_state);
}
