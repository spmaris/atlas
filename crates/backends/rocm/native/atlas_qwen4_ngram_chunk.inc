// Consecutive tokens of one sequence, up to kNgramChunkRows per launch group: one launch per stage for
// all of them instead of three per token. Token `n` owns `stride` floats of scratch from `n * stride`: the
// key projection, later overwritten by the gated value, then the value projection, then the streams'
// inverse RMS of the gated value. So the conv of a token can recompute the normalised inputs of the
// tokens before it, and its history is only written after every conv block has read it.
constexpr uint32_t kNgramChunkRows = 64u;
constexpr uint32_t kNgramChunkTile = 4u;
constexpr uint32_t kNgramChunkWindow = 2u;
constexpr uint32_t kNgramChunkThreads = 256u;
constexpr uint64_t kNgramChunkHidden = 2048u;
// Fewer tokens than this run the three launches per token.
constexpr uint32_t kNgramChunkMin = 2u;

struct NgramChunk {
    const float* rows[kNgramChunkRows];
    const float* streams[kNgramChunkRows];
    float* output[kNgramChunkRows];
};

__device__ inline uint64_t ngram_chunk_stride(const NgramShared& w) { return w.streams * w.hidden + w.hidden + w.streams; }

__device__ inline float ngram_chunk_normed(const NgramShared& w, const float* scratch, uint32_t n, uint64_t c) {
    const float* row = scratch + n * ngram_chunk_stride(w);
    const float inverse = row[w.streams * w.hidden + w.hidden + c / w.hidden];
    return atlas_q4_round(
        __fmul_rn(__fmul_rn(row[c], inverse), __fadd_rn(1.0f, atlas_q4_weight(w.norm_conv, c, w.dtype))), w.bf16);
}

// `ngram_projection_int8` with the weights of each row loaded once for kNgramChunkTile tokens.
__global__ __launch_bounds__(kParallelBlock) void ngram_chunk_projection(FlowGate gate, const NgramChunk table,
                                                                        const NgramShared w, float* scratch,
                                                                        uint32_t count) {
    atlas_flow_wait(gate);
    constexpr uint32_t teams = kParallelBlock / kSummationLanes;
    const uint32_t first = blockIdx.y * kNgramChunkTile;
    const float* inputs[kNgramChunkTile];
#pragma unroll
    for (uint32_t t = 0; t < kNgramChunkTile; ++t) inputs[t] = table.rows[first + t < count ? first + t : count - 1u];
    const uint64_t width = w.streams * w.hidden;
    const uint64_t stride = ngram_chunk_stride(w);
    parallel_rows_few<3u, kSummationLanes, kParallelBlock, kNgramChunkWindow, kNgramChunkTile>(
        inputs, w.embed_dim, width + w.hidden, static_cast<uint64_t>(blockIdx.x) * teams,
        static_cast<uint64_t>(gridDim.x) * teams,
        [=](uint64_t row) { return row < width ? w.key + row * w.embed_dim : w.value + (row - width) * w.embed_dim; },
        [=](uint32_t t, uint64_t row, float sum) {
            const float scale = row < width ? w.key_scales[row] : w.value_scales[row - width];
            if (first + t < count) scratch[(first + t) * stride + row] = atlas_q4_round(__fmul_rn(scale, sum), w.bf16);
        });
    atlas_flow_done(gate);
}

// `ngram_tail` of one stream of one token per workgroup.
__global__ __launch_bounds__(kNgramChunkThreads) void ngram_chunk_tail(FlowGate gate, const NgramChunk table,
                                                                      const NgramShared w, float* scratch) {
    atlas_flow_wait(gate);
    __shared__ float lds[kNgramChunkHidden];
    __shared__ float shared;
    const uint64_t s = blockIdx.x;
    const uint64_t hidden = w.hidden;
    const uint64_t base = s * hidden;
    float* row = scratch + blockIdx.y * ngram_chunk_stride(w);
    const float* streams_data = table.streams[blockIdx.y] + base;
    float* output = row + base;
    const float* value = row + w.streams * hidden;
    for (uint64_t i = threadIdx.x; i < hidden; i += blockDim.x) {
        const float v = output[i];
        lds[i] = __fmul_rn(v, v);
    }
    __syncthreads();
    if (threadIdx.x == 0u) shared = inverse_rms(ordered_sum(lds, hidden), hidden, w.epsilon);
    __syncthreads();
    const float key_inverse = shared;
    __syncthreads();
    for (uint64_t i = threadIdx.x; i < hidden; i += blockDim.x) {
        output[i] = atlas_q4_round(
            __fmul_rn(__fmul_rn(output[i], key_inverse),
                      __fadd_rn(1.0f, atlas_q4_weight(w.norm_key, base + i, w.dtype))),
            w.bf16);
        const float v = streams_data[i];
        lds[i] = __fmul_rn(v, v);
    }
    __syncthreads();
    if (threadIdx.x == 0u) shared = inverse_rms(ordered_sum(lds, hidden), hidden, w.epsilon);
    __syncthreads();
    const float query_inverse = shared;
    __syncthreads();
    for (uint64_t i = threadIdx.x; i < hidden; i += blockDim.x) {
        const float query = atlas_q4_round(
            __fmul_rn(__fmul_rn(streams_data[i], query_inverse),
                      __fadd_rn(1.0f, atlas_q4_weight(w.norm_query, base + i, w.dtype))),
            w.bf16);
        lds[i] = atlas_q4_round(__fmul_rn(output[i], query), w.bf16);
    }
    __syncthreads();
    if (threadIdx.x == 0u) shared = ngram_gate(ordered_sum(lds, hidden), w.gate_scale, w.bf16);
    __syncthreads();
    const float gate_value = shared;
    __syncthreads();
    for (uint64_t i = threadIdx.x; i < hidden; i += blockDim.x) {
        const float gated = atlas_q4_round(__fmul_rn(gate_value, value[i]), w.bf16);
        output[i] = gated;
        lds[i] = __fmul_rn(gated, gated);
    }
    __syncthreads();
    if (threadIdx.x == 0u) {
        row[w.streams * hidden + hidden + s] = inverse_rms(ordered_sum(lds, hidden), hidden, w.epsilon);
    }
    atlas_flow_done(gate);
}

// One thread per (channel, token): inputs older than the token come from the history or are normalised
// again from the gated values of the earlier tokens of the launch.
__global__ __launch_bounds__(kNgramChunkThreads) void ngram_chunk_conv(FlowGate gate, const NgramChunk table,
                                                                      const NgramShared w, const float* scratch,
                                                                      const float* history) {
    atlas_flow_wait(gate);
    const uint64_t width = w.streams * w.hidden;
    const uint64_t c = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint32_t n = blockIdx.y;
    if (c < width) {
        const int64_t history_rows = static_cast<int64_t>((w.kernel - 1u) * w.dilation);
        const float gated = scratch[n * ngram_chunk_stride(w) + c];
        const float normed = ngram_chunk_normed(w, scratch, n, c);
        float accumulator = 0.0f;
        for (uint64_t k = 0; k < w.kernel; ++k) {
            const int64_t row = static_cast<int64_t>(w.dilation * k);
            float input = normed;
            if (row < history_rows) {
                const int64_t at = static_cast<int64_t>(n) - history_rows + row;
                input = at < 0 ? history[(history_rows + at) * width + c]
                               : ngram_chunk_normed(w, scratch, static_cast<uint32_t>(at), c);
            }
            accumulator = __fadd_rn(accumulator, __fmul_rn(atlas_q4_weight(w.conv, c * w.kernel + k, w.dtype), input));
        }
        const float convolved = atlas_q4_round(atlas_q4_silu(atlas_q4_round(accumulator, w.bf16)), w.bf16);
        table.output[n][c] = atlas_q4_round(__fadd_rn(gated, convolved), w.bf16);
    }
    atlas_flow_done(gate);
}

// The history after `count` tokens. Row `r` comes from row `r + count` or later, so the in-place shift
// runs upwards.
__global__ __launch_bounds__(kNgramChunkThreads) void ngram_chunk_history(FlowGate gate, const NgramShared w,
                                                                         const float* scratch, float* history,
                                                                         uint32_t count) {
    atlas_flow_wait(gate);
    const uint64_t width = w.streams * w.hidden;
    const uint64_t c = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (c < width) {
        const int64_t history_rows = static_cast<int64_t>((w.kernel - 1u) * w.dilation);
        for (int64_t r = 0; r < history_rows; ++r) {
            const int64_t at = static_cast<int64_t>(count) - history_rows + r;
            history[r * width + c] = at < 0 ? history[(r + count) * width + c]
                                            : ngram_chunk_normed(w, scratch, static_cast<uint32_t>(at), c);
        }
    }
    atlas_flow_done(gate);
}

// The four launches of `count` tokens of one sequence.
int32_t launch_ngram_chunk(const NgramShared& w, const NgramChunk& table, float* scratch, float* history,
                           uint32_t count) {
    const uint64_t width = w.streams * w.hidden;
    const uint32_t channels = atlas_q4_grid(width, kNgramChunkThreads);
    int32_t status = ATLAS_HIP_FLOW(
        ngram_chunk_projection,
        dim3(atlas_q4_grid(width + w.hidden, kParallelBlock / kSummationLanes),
             static_cast<uint32_t>(atlas_ceil_div(count, kNgramChunkTile))),
        dim3(kParallelBlock), 0, nullptr, table, w, scratch, count);
    if (status != 0) return status;
    status = ATLAS_HIP_FLOW(ngram_chunk_tail, dim3(static_cast<uint32_t>(w.streams), count), dim3(kNgramChunkThreads), 0,
                            nullptr, table, w, scratch);
    if (status != 0) return status;
    status = ATLAS_HIP_FLOW(ngram_chunk_conv, dim3(channels, count), dim3(kNgramChunkThreads), 0, nullptr, table, w,
                            scratch, history);
    if (status != 0) return status;
    return ATLAS_HIP_FLOW(ngram_chunk_history, dim3(channels), dim3(kNgramChunkThreads), 0, nullptr, w, scratch,
                          history, count);
}
