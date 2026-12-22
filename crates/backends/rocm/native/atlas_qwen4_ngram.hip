#include "atlas_hip_bridge.h"
#include "atlas_qwen4_common.h"
#include "atlas_qwen4_parallel.h"

#pragma clang fp contract(off)

namespace {
constexpr uint32_t kProjectionThreads = 64u;
constexpr uint32_t kProjectionWindow = 8u;
constexpr uint64_t kMaxWidth = 8192u;
constexpr uint64_t kMaxStreams = 16u;
constexpr uint32_t kTailThreads = 1024u;
constexpr uint32_t kShiftBatch = 8u;
constexpr uint32_t kNgramRowsMax = 16u;

// Per-row pointers of up to kNgramRowsMax tokens sharing one layer's weights. Scratch holds the row's
// value projection, then its streams' inverse RMS of the gated value.
struct NgramRows {
    const float* rows[kNgramRowsMax];
    const float* streams[kNgramRowsMax];
    float* history[kNgramRowsMax];
    float* scratch[kNgramRowsMax];
    float* output[kNgramRowsMax];
};

// The weights and shape every row of one launch shares.
struct NgramShared {
    const unsigned char* key;
    const unsigned char* value;
    const float* key_scales;
    const float* value_scales;
    const unsigned char* norm_key;
    const unsigned char* norm_query;
    const unsigned char* norm_conv;
    const unsigned char* conv;
    uint64_t streams, hidden, embed_dim, kernel, dilation;
    float epsilon, gate_scale;
    uint32_t dtype, bf16, vector;
};

// Inverse RMS from the plain left-to-right sum of squares of a `hidden`-wide group.
__device__ inline float inverse_rms(float sum, uint64_t hidden, float epsilon) {
    return __fdiv_rn(1.0f, sqrtf(__fadd_rn(__fdiv_rn(sum, static_cast<float>(hidden)), epsilon)));
}

// The plain left-to-right sum of `count` terms staged in LDS.
__device__ inline float ordered_sum(const float* terms, uint64_t count) {
    float sum = 0.0f;
#pragma unroll 8
    for (uint64_t j = 0; j < count; ++j) sum = __fadd_rn(sum, terms[j]);
    return sum;
}

// The signed square-root gate of one stream from the sum of its key-query products.
__device__ inline float ngram_gate(float sum, float gate_scale, uint32_t bf16) {
    float g = atlas_q4_round(sum, bf16);
    g = atlas_q4_round(__fdiv_rn(g, gate_scale), bf16);
    const float magnitude = atlas_q4_round(sqrtf(atlas_q4_round(fmaxf(fabsf(g), 1e-6f), bf16)), bf16);
    const float signed_gate = g == 0.0f ? 0.0f : copysignf(magnitude, g);
    return atlas_q4_round(atlas_q4_sigmoid(signed_gate), bf16);
}

// Rows `[0, width)` are the key projection, written to `output` (scratch until the tail writes the
// final contents); rows `[width, width + hidden)` the value projection, written to `value`.
template <uint32_t Dtype>
__global__ void ngram_projection(FlowGate gate, const NgramRows table, const unsigned char* __restrict__ key_weights,
                                 const unsigned char* __restrict__ value_weights, uint64_t width, uint64_t hidden,
                                 uint64_t embed_dim, uint32_t bf16, uint32_t vector) {
    atlas_flow_wait(gate);
    const float* __restrict__ rows = table.rows[blockIdx.y];
    float* __restrict__ output = table.output[blockIdx.y];
    float* __restrict__ value = table.scratch[blockIdx.y];
    const uint64_t row = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t row_bytes = embed_dim * (Dtype == 2u ? 2u : 4u);
    if (row < width) {
        output[row] = atlas_q4_round(
            atlas_q4_row_dot<Dtype, kProjectionWindow>(key_weights + row * row_bytes, embed_dim, rows, vector != 0u), bf16);
    } else if (row < width + hidden) {
        const uint64_t r = row - width;
        value[r] = atlas_q4_round(
            atlas_q4_row_dot<Dtype, kProjectionWindow>(value_weights + r * row_bytes, embed_dim, rows, vector != 0u), bf16);
    }
    atlas_flow_done(gate);
}

// The same rows from int8 codes and their F32 row scales, in the parallel order (one team per row).
__global__ __launch_bounds__(kParallelBlock) void ngram_projection_int8(
    FlowGate gate, const NgramRows table, const unsigned char* __restrict__ key_weights,
    const float* __restrict__ key_scales, const unsigned char* __restrict__ value_weights,
    const float* __restrict__ value_scales, uint64_t width, uint64_t hidden, uint64_t embed_dim, uint32_t bf16,
    uint32_t vector) {
    atlas_flow_wait(gate);
    constexpr uint32_t teams = kParallelBlock / kSummationLanes;
    const float* __restrict__ rows = table.rows[blockIdx.y];
    float* __restrict__ output = table.output[blockIdx.y];
    float* __restrict__ value = table.scratch[blockIdx.y];
    parallel_rows_from<3u, kSummationLanes, kParallelBlock, kWindowOf<3u>>(
        PlainInput{rows}, embed_dim, width + hidden, static_cast<uint64_t>(blockIdx.x) * teams,
        static_cast<uint64_t>(gridDim.x) * teams, vector != 0u,
        [=](uint64_t row) { return row < width ? key_weights + row * embed_dim : value_weights + (row - width) * embed_dim; },
        [=](uint64_t row, float sum) {
            if (row < width) {
                output[row] = atlas_q4_round(__fmul_rn(key_scales[row], sum), bf16);
            } else {
                value[row - width] = atlas_q4_round(__fmul_rn(value_scales[row - width], sum), bf16);
            }
        });
    atlas_flow_done(gate);
}

// One workgroup per row forms the stream-wide quantities. Every elementwise term is computed by all
// threads into LDS and each serial chain (one thread per stream) then sums its terms from LDS in order,
// so no chain waits on global loads. The F32 output holds the key, then the gated value, until
// `ngram_conv` finishes it.
__global__ __launch_bounds__(kTailThreads) void ngram_tail(
    FlowGate flow, const NgramRows table, const unsigned char* norm_key, const unsigned char* norm_query,
    uint64_t streams, uint64_t hidden, float epsilon, float gate_scale, uint32_t dtype, uint32_t bf16) {
    atlas_flow_wait(flow);
    __shared__ float lds[kMaxWidth];
    __shared__ float inverse[kMaxStreams];
    __shared__ float gate[kMaxStreams];
    const float* streams_data = table.streams[blockIdx.x];
    float* scratch = table.scratch[blockIdx.x];
    float* output = table.output[blockIdx.x];
    const uint64_t width = streams * hidden;
    const float* value = scratch;
    for (uint64_t i = threadIdx.x; i < width; i += blockDim.x) {
        const float v = output[i];
        lds[i] = __fmul_rn(v, v);
    }
    __syncthreads();
    if (threadIdx.x < streams) inverse[threadIdx.x] = inverse_rms(ordered_sum(lds + threadIdx.x * hidden, hidden), hidden, epsilon);
    __syncthreads();
    // Key norm in place, and the squares of the streams for their inverse RMS.
    for (uint64_t i = threadIdx.x; i < width; i += blockDim.x) {
        output[i] = atlas_q4_round(
            __fmul_rn(__fmul_rn(output[i], inverse[i / hidden]), __fadd_rn(1.0f, atlas_q4_weight(norm_key, i, dtype))), bf16);
        const float v = streams_data[i];
        lds[i] = __fmul_rn(v, v);
    }
    __syncthreads();
    if (threadIdx.x < streams) inverse[threadIdx.x] = inverse_rms(ordered_sum(lds + threadIdx.x * hidden, hidden), hidden, epsilon);
    __syncthreads();
    // Signed square-root gate of each stream: key against the normed query, then sigmoid.
    for (uint64_t i = threadIdx.x; i < width; i += blockDim.x) {
        const float query = atlas_q4_round(
            __fmul_rn(__fmul_rn(streams_data[i], inverse[i / hidden]), __fadd_rn(1.0f, atlas_q4_weight(norm_query, i, dtype))), bf16);
        lds[i] = atlas_q4_round(__fmul_rn(output[i], query), bf16);
    }
    __syncthreads();
    if (threadIdx.x < streams) {
        gate[threadIdx.x] = ngram_gate(ordered_sum(lds + threadIdx.x * hidden, hidden), gate_scale, bf16);
    }
    __syncthreads();
    for (uint64_t i = threadIdx.x; i < width; i += blockDim.x) {
        const float gated = atlas_q4_round(__fmul_rn(gate[i / hidden], value[i % hidden]), bf16);
        output[i] = gated;
        lds[i] = __fmul_rn(gated, gated);
    }
    __syncthreads();
    if (threadIdx.x < streams) {
        scratch[hidden + threadIdx.x] = inverse_rms(ordered_sum(lds + threadIdx.x * hidden, hidden), hidden, epsilon);
    }
    atlas_flow_done(flow);
}

// Channel `c` normalises its gated value, convolves it over the history of its channel, shifts that
// history and adds the convolution to the gated value. The shift loads a batch of rows before storing them.
__device__ inline void ngram_conv_body(const NgramRows table, const unsigned char* __restrict__ norm_conv,
                                       const unsigned char* __restrict__ conv, uint64_t width, uint64_t hidden,
                                       uint64_t kernel, uint64_t dilation, uint32_t dtype, uint32_t bf16) {
    const float* __restrict__ inverse = table.scratch[blockIdx.y] + hidden;
    float* __restrict__ history = table.history[blockIdx.y];
    float* __restrict__ output = table.output[blockIdx.y];
    const uint64_t c = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (c >= width) return;
    const uint64_t history_rows = (kernel - 1u) * dilation;
    const float gated = output[c];
    const float normed = atlas_q4_round(
        __fmul_rn(__fmul_rn(gated, inverse[c / hidden]), __fadd_rn(1.0f, atlas_q4_weight(norm_conv, c, dtype))), bf16);
    float accumulator = 0.0f;
    for (uint64_t k = 0; k < kernel; ++k) {
        const uint64_t row = dilation * k;
        const float input = row < history_rows ? history[row * width + c] : normed;
        accumulator = __fadd_rn(accumulator, __fmul_rn(atlas_q4_weight(conv, c * kernel + k, dtype), input));
    }
    const float convolved = atlas_q4_round(atlas_q4_silu(atlas_q4_round(accumulator, bf16)), bf16);
    for (uint64_t row = 0; row + 1u < history_rows; row += kShiftBatch) {
        float moved[kShiftBatch];
#pragma unroll
        for (uint32_t u = 0; u < kShiftBatch; ++u) {
            moved[u] = row + u + 1u < history_rows ? history[(row + u + 1u) * width + c] : 0.0f;
        }
#pragma unroll
        for (uint32_t u = 0; u < kShiftBatch; ++u) {
            if (row + u + 1u < history_rows) history[(row + u) * width + c] = moved[u];
        }
    }
    history[(history_rows - 1u) * width + c] = normed;
    output[c] = atlas_q4_round(__fadd_rn(gated, convolved), bf16);
}

__global__ void ngram_conv(FlowGate gate, const NgramRows table, const unsigned char* __restrict__ norm_conv,
                           const unsigned char* __restrict__ conv, uint64_t width, uint64_t hidden, uint64_t kernel,
                           uint64_t dilation, uint32_t dtype, uint32_t bf16) {
    atlas_flow_wait(gate);
    ngram_conv_body(table, norm_conv, conv, width, hidden, kernel, dilation, dtype, bf16);
    atlas_flow_done(gate);
}

// Validates the shape and the shared weight spans and resolves their pointers into `w`.
int32_t ngram_shared(const void* key, uint64_t key_offset, const void* value, uint64_t value_offset,
                     const void* key_scales, uint64_t key_scales_offset, const void* value_scales,
                     uint64_t value_scales_offset, const void* norm_key, uint64_t norm_key_offset,
                     const void* norm_query, uint64_t norm_query_offset, const void* norm_conv,
                     uint64_t norm_conv_offset, const void* conv, uint64_t conv_offset, uint64_t streams,
                     uint64_t hidden, uint64_t embed_dim, uint64_t kernel, uint64_t dilation, float epsilon,
                     float gate_scale, uint32_t dtype, uint32_t bf16_rounding, NgramShared& w) {
    const uint64_t element = dtype == 2u ? 2u : 4u;
    // Int8 key and value come together: both scale vectors or neither.
    const bool int8 = key_scales != nullptr;
    const uint64_t matrix_element = int8 ? 1u : element;
    if ((dtype != 1u && dtype != 2u) || int8 != (value_scales != nullptr) || bf16_rounding > 1u || streams == 0u || streams > kMaxStreams || hidden == 0u ||
        hidden > kMaxWidth / streams || embed_dim == 0u || kernel < 2u || dilation == 0u ||
        !atlas_positive_finite(epsilon) || !atlas_positive_finite(gate_scale) ||
        (kernel - 1u) > UINT64_MAX / dilation) {
        return atlas_q4_invalid();
    }
    const uint64_t width = streams * hidden;
    const uint64_t history_rows = (kernel - 1u) * dilation;
    if (history_rows > UINT64_MAX / width || width > UINT64_MAX / embed_dim || width > UINT64_MAX / kernel ||
        !atlas_q4_valid_span(key, key_offset, width * embed_dim, matrix_element) ||
        !atlas_q4_valid_span(value, value_offset, hidden * embed_dim, matrix_element) ||
        (int8 && (!atlas_q4_valid_span(key_scales, key_scales_offset, width, 4u) ||
                  !atlas_q4_valid_span(value_scales, value_scales_offset, hidden, 4u))) ||
        !atlas_q4_valid_span(norm_key, norm_key_offset, width, element) ||
        !atlas_q4_valid_span(norm_query, norm_query_offset, width, element) ||
        !atlas_q4_valid_span(norm_conv, norm_conv_offset, width, element) ||
        !atlas_q4_valid_span(conv, conv_offset, width * kernel, element)) {
        return atlas_q4_invalid();
    }
    w.key = atlas_bytes_at(key, key_offset);
    w.value = atlas_bytes_at(value, value_offset);
    w.key_scales = int8 ? atlas_input_at(key_scales, key_scales_offset) : nullptr;
    w.value_scales = int8 ? atlas_input_at(value_scales, value_scales_offset) : nullptr;
    w.norm_key = atlas_bytes_at(norm_key, norm_key_offset);
    w.norm_query = atlas_bytes_at(norm_query, norm_query_offset);
    w.norm_conv = atlas_bytes_at(norm_conv, norm_conv_offset);
    w.conv = atlas_bytes_at(conv, conv_offset);
    w.streams = streams;
    w.hidden = hidden;
    w.embed_dim = embed_dim;
    w.kernel = kernel;
    w.dilation = dilation;
    w.epsilon = epsilon;
    w.gate_scale = gate_scale;
    w.dtype = dtype;
    w.bf16 = bf16_rounding;
    w.vector = atlas_q4_vector_rows(w.key, embed_dim, matrix_element) &&
               atlas_q4_vector_rows(w.value, embed_dim, matrix_element);
    return 0;
}

// Checks one row's spans and records its pointers at `slot`; `scratch` is the row's own scratch.
bool ngram_row(const NgramShared& w, const void* streams_data, uint64_t streams_offset, const void* rows,
               uint64_t rows_offset, void* history, uint64_t history_offset, float* scratch, void* output,
               uint64_t output_offset, NgramRows& table, uint32_t slot) {
    const uint64_t width = w.streams * w.hidden;
    if (!atlas_q4_valid_span(streams_data, streams_offset, width, 4u) ||
        !atlas_q4_valid_span(rows, rows_offset, w.embed_dim, 4u) ||
        !atlas_q4_valid_span(history, history_offset, (w.kernel - 1u) * w.dilation * width, 4u) ||
        !atlas_q4_valid_span(output, output_offset, width, 4u)) {
        return false;
    }
    table.rows[slot] = atlas_input_at(rows, rows_offset);
    table.streams[slot] = atlas_input_at(streams_data, streams_offset);
    table.history[slot] = atlas_output_at(history, history_offset);
    table.scratch[slot] = scratch;
    table.output[slot] = atlas_output_at(output, output_offset);
    return true;
}

// The three launches of `used` rows: projections, the stream-wide tail, then the conv.
int32_t launch_ngram(const NgramShared& w, const NgramRows& table, uint32_t used) {
    const uint64_t width = w.streams * w.hidden;
    const dim3 grid(atlas_q4_grid(width + w.hidden, kProjectionThreads), used);
    const int32_t status =
        w.key_scales != nullptr
            ? ATLAS_HIP_FLOW(ngram_projection_int8,
                               dim3(atlas_q4_grid(width + w.hidden, kParallelBlock / kSummationLanes), used),
                               dim3(kParallelBlock), 0, nullptr, table, w.key, w.key_scales, w.value, w.value_scales,
                               width, w.hidden, w.embed_dim, w.bf16, w.vector)
        : w.dtype == 2u ? ATLAS_HIP_FLOW(ngram_projection<2u>, grid, dim3(kProjectionThreads), 0, nullptr, table,
                                           w.key, w.value, width, w.hidden, w.embed_dim, w.bf16, w.vector)
                        : ATLAS_HIP_FLOW(ngram_projection<1u>, grid, dim3(kProjectionThreads), 0, nullptr, table,
                                           w.key, w.value, width, w.hidden, w.embed_dim, w.bf16, w.vector);
    if (status != 0) return status;
    const int32_t tail = ATLAS_HIP_FLOW(ngram_tail, dim3(used), dim3(kTailThreads), 0, nullptr, table, w.norm_key,
                                          w.norm_query, w.streams, w.hidden, w.epsilon, w.gate_scale, w.dtype, w.bf16);
    if (tail != 0) return tail;
    return ATLAS_HIP_FLOW(ngram_conv, dim3(atlas_q4_grid(width, atlas_q4_threads), used), dim3(atlas_q4_threads), 0,
                            nullptr, table, w.norm_conv, w.conv, width, w.hidden, w.kernel, w.dilation, w.dtype, w.bf16);
}

#include "atlas_qwen4_ngram_chunk.inc"
}  // namespace

extern "C" int32_t atlas_hip_ngram_embedding_v1(
    const void* streams_data, uint64_t streams_offset, const void* rows, uint64_t rows_offset, const void* key,
    uint64_t key_offset, const void* value, uint64_t value_offset, const void* key_scales, uint64_t key_scales_offset,
    const void* value_scales, uint64_t value_scales_offset, const void* norm_key, uint64_t norm_key_offset,
    const void* norm_query, uint64_t norm_query_offset, const void* norm_conv, uint64_t norm_conv_offset,
    const void* conv, uint64_t conv_offset, uint64_t streams, uint64_t hidden, uint64_t embed_dim, uint64_t kernel,
    uint64_t dilation, float epsilon, float gate_scale, uint32_t dtype, uint32_t bf16_rounding, void* history,
    uint64_t history_offset, void* scratch, uint64_t scratch_bytes, void* output, uint64_t output_offset) {
    NgramShared w = {};
    const int32_t shared = ngram_shared(key, key_offset, value, value_offset, key_scales, key_scales_offset,
                                        value_scales, value_scales_offset, norm_key, norm_key_offset, norm_query,
                                        norm_query_offset, norm_conv, norm_conv_offset, conv, conv_offset, streams,
                                        hidden, embed_dim, kernel, dilation, epsilon, gate_scale, dtype, bf16_rounding, w);
    if (shared != 0) return shared;
    NgramRows table = {};
    if (scratch == nullptr || hidden + streams > scratch_bytes / 4u ||
        !ngram_row(w, streams_data, streams_offset, rows, rows_offset, history, history_offset,
                   static_cast<float*>(scratch), output, output_offset, table, 0u)) {
        return atlas_q4_invalid();
    }
    return launch_ngram(w, table, 1u);
}

// `atlas_hip_ngram_embedding_v1` of `count` tokens with the same weights, up to kNgramRowsMax per launch;
// row `n` reads `streams_data[n]` and `rows[n]` and updates `histories[n]` and `outputs[n]`.
extern "C" int32_t atlas_hip_ngram_embedding_rows_v1(
    const void* const* streams_data, const uint64_t* streams_offsets, const void* const* rows,
    const uint64_t* rows_offsets, uint32_t count, const void* key, uint64_t key_offset, const void* value,
    uint64_t value_offset, const void* key_scales, uint64_t key_scales_offset, const void* value_scales,
    uint64_t value_scales_offset, const void* norm_key, uint64_t norm_key_offset, const void* norm_query,
    uint64_t norm_query_offset, const void* norm_conv, uint64_t norm_conv_offset, const void* conv,
    uint64_t conv_offset, uint64_t streams, uint64_t hidden, uint64_t embed_dim, uint64_t kernel, uint64_t dilation,
    float epsilon, float gate_scale, uint32_t dtype, uint32_t bf16_rounding, void* const* histories,
    const uint64_t* history_offsets, void* scratch, uint64_t scratch_bytes, void* const* outputs,
    const uint64_t* output_offsets) {
    if (streams_data == nullptr || streams_offsets == nullptr || rows == nullptr || rows_offsets == nullptr ||
        histories == nullptr || history_offsets == nullptr || outputs == nullptr || output_offsets == nullptr ||
        count == 0u || scratch == nullptr) {
        return atlas_q4_invalid();
    }
    NgramShared w = {};
    const int32_t shared = ngram_shared(key, key_offset, value, value_offset, key_scales, key_scales_offset,
                                        value_scales, value_scales_offset, norm_key, norm_key_offset, norm_query,
                                        norm_query_offset, norm_conv, norm_conv_offset, conv, conv_offset, streams,
                                        hidden, embed_dim, kernel, dilation, epsilon, gate_scale, dtype, bf16_rounding, w);
    if (shared != 0) return shared;
    const uint64_t per_row = hidden + streams;
    const uint32_t most = count < kNgramRowsMax ? count : kNgramRowsMax;
    if (per_row * most > scratch_bytes / 4u) return atlas_q4_invalid();
    for (uint32_t start = 0; start < count; start += kNgramRowsMax) {
        const uint32_t used = count - start < kNgramRowsMax ? count - start : kNgramRowsMax;
        NgramRows table = {};
        for (uint32_t u = 0; u < used; ++u) {
            const uint32_t n = start + u;
            if (!ngram_row(w, streams_data[n], streams_offsets[n], rows[n], rows_offsets[n], histories[n],
                           history_offsets[n], static_cast<float*>(scratch) + u * per_row, outputs[n],
                           output_offsets[n], table, u)) {
                return atlas_q4_invalid();
            }
        }
        const int32_t status = launch_ngram(w, table, used);
        if (status != 0) return status;
    }
    return 0;
}

// `atlas_hip_ngram_embedding_v1` of `count` consecutive tokens of one sequence: token `n` reads
// `streams_data[n]` and `rows[n]` and writes `outputs[n]`, and they update `history` in order.
extern "C" int32_t atlas_hip_ngram_embedding_chunk_v1(
    const void* const* streams_data, const uint64_t* streams_offsets, const void* const* rows,
    const uint64_t* rows_offsets, uint32_t count, const void* key, uint64_t key_offset, const void* value,
    uint64_t value_offset, const void* key_scales, uint64_t key_scales_offset, const void* value_scales,
    uint64_t value_scales_offset, const void* norm_key, uint64_t norm_key_offset, const void* norm_query,
    uint64_t norm_query_offset, const void* norm_conv, uint64_t norm_conv_offset, const void* conv,
    uint64_t conv_offset, uint64_t streams, uint64_t hidden, uint64_t embed_dim, uint64_t kernel, uint64_t dilation,
    float epsilon, float gate_scale, uint32_t dtype, uint32_t bf16_rounding, void* history, uint64_t history_offset,
    void* scratch, uint64_t scratch_bytes, void* const* outputs, const uint64_t* output_offsets) {
    if (streams_data == nullptr || streams_offsets == nullptr || rows == nullptr || rows_offsets == nullptr ||
        outputs == nullptr || output_offsets == nullptr || count == 0u || scratch == nullptr) {
        return atlas_q4_invalid();
    }
    NgramShared w = {};
    const int32_t shared = ngram_shared(key, key_offset, value, value_offset, key_scales, key_scales_offset,
                                        value_scales, value_scales_offset, norm_key, norm_key_offset, norm_query,
                                        norm_query_offset, norm_conv, norm_conv_offset, conv, conv_offset, streams,
                                        hidden, embed_dim, kernel, dilation, epsilon, gate_scale, dtype, bf16_rounding, w);
    if (shared != 0) return shared;
    float* work = static_cast<float*>(scratch);
    // Only int8 projections of aligned rows have the chunk kernels; the rest go token by token.
    const bool together = count >= kNgramChunkMin && w.key_scales != nullptr && w.vector != 0u &&
                          hidden <= kNgramChunkHidden;
    const uint64_t stride = together ? streams * hidden + hidden + streams : hidden + streams;
    const uint32_t most = together ? (count < kNgramChunkRows ? count : kNgramChunkRows) : 1u;
    if (stride * most > scratch_bytes / 4u) return atlas_q4_invalid();
    // Every token is checked before the first launch.
    for (uint32_t n = 0; n < count; ++n) {
        NgramRows one = {};
        if (!ngram_row(w, streams_data[n], streams_offsets[n], rows[n], rows_offsets[n], history, history_offset, work,
                       outputs[n], output_offsets[n], one, 0u)) {
            return atlas_q4_invalid();
        }
    }
    float* state = atlas_output_at(history, history_offset);
    const uint32_t group = together ? kNgramChunkRows : 1u;
    for (uint32_t start = 0; start < count; start += group) {
        const uint32_t used = count - start < group ? count - start : group;
        int32_t status = 0;
        if (together) {
            NgramChunk table = {};
            for (uint32_t u = 0; u < used; ++u) {
                table.rows[u] = atlas_input_at(rows[start + u], rows_offsets[start + u]);
                table.streams[u] = atlas_input_at(streams_data[start + u], streams_offsets[start + u]);
                table.output[u] = atlas_output_at(outputs[start + u], output_offsets[start + u]);
            }
            status = launch_ngram_chunk(w, table, work, state, used);
        } else {
            NgramRows one = {};
            if (!ngram_row(w, streams_data[start], streams_offsets[start], rows[start], rows_offsets[start], history,
                           history_offset, work, outputs[start], output_offsets[start], one, 0u)) {
                return atlas_q4_invalid();
            }
            status = launch_ngram(w, one, 1u);
        }
        if (status != 0) return status;
    }
    return 0;
}
