// Consecutive tokens of one sequence without snapshots, as three stages over all of them: a preparation
// launch (conv, q/k norms, gate and decay) whose rows are independent, one recurrence launch over up to
// kGdnChunkRows tokens, and the output norm with the conv tail. A token owns gdn_chunk_stride floats of
// scratch; each array is contiguous over the tokens of a launch. Key and value dimension are kCachedDim and
// the conv kernel is kGdnChunkKernel.
constexpr uint32_t kGdnChunkRows = 512u;
constexpr uint32_t kGdnChunkTable = 128u;  // tokens whose pointers one preparation or output launch takes
constexpr uint32_t kGdnChunkRun = 4u;      // tokens one preparation workgroup owns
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

// The sum of squares of one row in LDS, left to right.
__device__ __forceinline__ float gdn_square_sum(const float* row) {
    float sum = 0.0f;
#pragma unroll 16
    for (uint32_t i = 0; i < kCachedDim; i += 4u) {
        const float4 x = *reinterpret_cast<const float4*>(row + i);
        sum = __fadd_rn(sum, __fmul_rn(x.x, x.x));
        sum = __fadd_rn(sum, __fmul_rn(x.y, x.y));
        sum = __fadd_rn(sum, __fmul_rn(x.z, x.z));
        sum = __fadd_rn(sum, __fmul_rn(x.w, x.w));
    }
    return sum;
}

// One workgroup per (key head, run of kGdnChunkRun tokens), so that a channel's inputs and taps are read once for
// the run. The launch owns tokens [first, first + group) of the chunk; inputs older than the chunk come from the
// conv state.
__global__ __launch_bounds__(kGdnChunkThreads) void gdn_chunk_prep(
    FlowGate gate, const GdnPrepRows rows, const GdnShape shape, const GdnScratch s, const unsigned char* conv,
    const unsigned char* a_log, const unsigned char* dt_bias, const float* conv_state, uint32_t first, uint32_t group,
    float l2_epsilon, float query_scale, uint32_t dtype, uint32_t bf16) {
    atlas_flow_wait(gate);
    __shared__ __align__(16) float qk[2][kGdnChunkRun][kCachedDim];
    __shared__ float inverse[2][kGdnChunkRun];
    const uint32_t kh = blockIdx.x, base = blockIdx.y * kGdnChunkRun, at = first + base;
    const uint32_t used = group - base < kGdnChunkRun ? group - base : kGdnChunkRun;
    const uint32_t repeat = static_cast<uint32_t>(shape.value_heads / shape.key_heads);
    for (uint32_t item = threadIdx.x; item < repeat * used; item += blockDim.x) {
        const uint32_t u = item / repeat;
        const uint64_t h = static_cast<uint64_t>(kh) * repeat + item % repeat;
        const uint64_t slot = static_cast<uint64_t>(at + u) * shape.value_heads + h;
        s.beta[slot] = atlas_q4_round(atlas_q4_sigmoid(rows.beta[base + u][h]), bf16);
        const float rate = __fmul_rn(-atlas_exp_rounded(atlas_q4_weight(a_log, h, dtype)),
                                     softplus(__fadd_rn(rows.alpha[base + u][h], atlas_q4_weight(dt_bias, h, dtype))));
        s.decay[slot] = atlas_exp_rounded(rate);
    }
    const uint32_t v_items = repeat * kCachedDim;
    for (uint32_t item = threadIdx.x; item < 2u * kCachedDim + v_items; item += blockDim.x) {
        const uint64_t channel = item < kCachedDim        ? kh * kCachedDim + item
                                 : item < 2u * kCachedDim ? shape.key_width + kh * kCachedDim + (item - kCachedDim)
                                                          : 2u * shape.key_width +
                                                                kh * static_cast<uint64_t>(v_items) +
                                                                (item - 2u * kCachedDim);
        float x[kGdnChunkTaps + kGdnChunkRun], taps[kGdnChunkKernel];
#pragma unroll
        for (uint32_t t = 0; t < kGdnChunkTaps + kGdnChunkRun; ++t) {
            x[t] = t >= kGdnChunkTaps + used ? 0.0f
                   : at + t >= kGdnChunkTaps ? rows.qkv[base + t][channel]
                                             : conv_state[channel * kGdnChunkTaps + at + t];
        }
#pragma unroll
        for (uint32_t t = 0; t < kGdnChunkKernel; ++t) taps[t] = atlas_q4_weight(conv, channel * kGdnChunkKernel + t, dtype);
#pragma unroll
        for (uint32_t u = 0; u < kGdnChunkRun; ++u) {
            float accumulator = 0.0f;
#pragma unroll
            for (uint32_t t = 0; t < kGdnChunkKernel; ++t) accumulator = __fadd_rn(accumulator, __fmul_rn(x[u + t], taps[t]));
            const float activated = atlas_q4_round(atlas_q4_silu(atlas_q4_round(accumulator, bf16)), bf16);
            if (item < 2u * kCachedDim) {
                qk[item / kCachedDim][u][item % kCachedDim] = activated;
            } else if (u < used) {
                s.v[(at + u) * shape.value_width + kh * static_cast<uint64_t>(v_items) + (item - 2u * kCachedDim)] = activated;
            }
        }
    }
    __syncthreads();
    if (threadIdx.x < 2u * kGdnChunkRun) {
        const uint32_t half = threadIdx.x / kGdnChunkRun, u = threadIdx.x % kGdnChunkRun;
        inverse[half][u] = __fdiv_rn(1.0f, sqrtf(__fadd_rn(gdn_square_sum(qk[half][u]), l2_epsilon)));
    }
    __syncthreads();
    const uint32_t half = threadIdx.x / kCachedDim, i = threadIdx.x % kCachedDim;
#pragma unroll
    for (uint32_t u = 0; u < kGdnChunkRun; ++u) {
        if (u >= used) break;
        const uint64_t slot = (at + u) * shape.key_width + kh * kCachedDim + i;
        const float unit = __fmul_rn(qk[half][u][i], inverse[half][u]);
        if (half == 0u) {
            s.q[slot] = __fmul_rn(unit, query_scale);
        } else {
            s.k[slot] = unit;
        }
    }
    atlas_flow_done(gate);
}

#include "atlas_qwen4_gdn_recurrence.inc"

// The output norm and z gate, one workgroup per (value head, token).
__global__ __launch_bounds__(kCachedDim) void gdn_chunk_output(FlowGate gate, const GdnOutRows rows,
                                                              const GdnShape shape, const float* raw,
                                                              const unsigned char* norm, uint32_t first,
                                                              float norm_epsilon, uint32_t dtype, uint32_t bf16) {
    atlas_flow_wait(gate);
    __shared__ __align__(16) float lds[kCachedDim];
    __shared__ float scale;
    const uint64_t at = static_cast<uint64_t>(blockIdx.x) * kCachedDim + threadIdx.x;
    const float h = raw[(first + blockIdx.y) * shape.value_width + at];
    const float z = rows.z[blockIdx.y][at];
    lds[threadIdx.x] = h;
    __syncthreads();
    if (threadIdx.x == 0u) {
        const float mean = __fdiv_rn(gdn_square_sum(lds), static_cast<float>(kCachedDim));
        scale = __fdiv_rn(1.0f, sqrtf(__fadd_rn(mean, norm_epsilon)));
    }
    __syncthreads();
    const float normed = atlas_q4_round(__fmul_rn(h, scale), bf16);
    const float scaled = atlas_q4_round(__fmul_rn(atlas_q4_weight(norm, threadIdx.x, dtype), normed), bf16);
    rows.output[blockIdx.y][at] = atlas_q4_round(__fmul_rn(scaled, atlas_q4_sigmoid(z)), bf16);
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
    bool fused;  // the recurrence in fused operations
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

std::atomic<uint64_t> gdn_fused_engaged{0};
std::atomic<uint64_t> gdn_fused_steps_engaged{0};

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
        // The launches of a stage read nothing another one writes; the first waits for the inputs.
        const dim3 grid(heads, (group + kGdnChunkRun - 1u) / kGdnChunkRun);
#define ATLAS_GDN_PREP_ARGS                                                                                          \
    rows, shape, s, w.conv, w.a_log, w.dt_bias, w.conv_state, start, group, w.l2_epsilon, w.query_scale, w.dtype, w.bf16
        const int32_t status = start == 0u ? ATLAS_HIP_FLOW(gdn_chunk_prep, grid, dim3(kGdnChunkThreads), 0, nullptr,
                                                            ATLAS_GDN_PREP_ARGS)
                                           : ATLAS_HIP_FLOW_BESIDE("gdn_chunk_prep", gdn_chunk_prep, grid,
                                                                   dim3(kGdnChunkThreads), 0, nullptr,
                                                                   ATLAS_GDN_PREP_ARGS);
#undef ATLAS_GDN_PREP_ARGS
        if (status != 0) return status;
    }
    const dim3 columns(value_heads, kCachedDim / kGdnColumns);
    int32_t status = w.fused ? ATLAS_HIP_FLOW(gdn_chunk_recurrence_fused, columns, dim3(kGdnColumns), 0, nullptr, shape,
                                              s, count, w.bf16, w.recurrent)
                             : ATLAS_HIP_FLOW(gdn_chunk_recurrence, columns, dim3(kGdnColumns), 0, nullptr, shape, s,
                                              count, w.bf16, w.recurrent);
    if (status != 0) return status;
    if (w.fused) gdn_fused_engaged.fetch_add(1u, std::memory_order_relaxed);
    for (uint32_t start = 0; start < count; start += kGdnChunkTable) {
        const uint32_t group = count - start < kGdnChunkTable ? count - start : kGdnChunkTable;
        GdnOutRows rows = {};
        for (uint32_t r = 0; r < group; ++r) {
            rows.z[r] = atlas_input_at(v.z[start + r], v.z_offsets[start + r]);
            rows.output[r] = atlas_output_at(v.outputs[start + r], v.output_offsets[start + r]);
        }
        const dim3 grid(value_heads, group);
#define ATLAS_GDN_OUT_ARGS rows, shape, s.raw, w.norm, start, w.norm_epsilon, w.dtype, w.bf16
        status = start == 0u ? ATLAS_HIP_FLOW(gdn_chunk_output, grid, dim3(kCachedDim), 0, nullptr, ATLAS_GDN_OUT_ARGS)
                             : ATLAS_HIP_FLOW_BESIDE("gdn_chunk_output", gdn_chunk_output, grid, dim3(kCachedDim), 0,
                                                     nullptr, ATLAS_GDN_OUT_ARGS);
#undef ATLAS_GDN_OUT_ARGS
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
