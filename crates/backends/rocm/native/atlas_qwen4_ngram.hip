#include "atlas_hip_bridge.h"
#include "atlas_qwen4_common.h"

#pragma clang fp contract(off)

namespace {
constexpr uint32_t kProjectionThreads = 64u;
constexpr uint32_t kProjectionWindow = 8u;
constexpr uint64_t kMaxWidth = 8192u;
constexpr uint64_t kMaxStreams = 16u;
constexpr uint32_t kTailThreads = 1024u;
constexpr uint32_t kShiftBatch = 8u;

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

// Rows `[0, width)` are the key projection, written to `output` (scratch until the tail writes the
// final contents); rows `[width, width + hidden)` the value projection, written to `value`.
template <uint32_t Dtype>
__global__ void ngram_projection(const float* __restrict__ rows, const unsigned char* __restrict__ key_weights,
                                 const unsigned char* __restrict__ value_weights, uint64_t width, uint64_t hidden,
                                 uint64_t embed_dim, uint32_t bf16, uint32_t vector, float* __restrict__ output,
                                 float* __restrict__ value) {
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
}

// One workgroup forms the stream-wide quantities. Every elementwise term is computed by all threads
// into LDS and each serial chain (one thread per stream) then sums its terms from LDS in order, so no
// chain waits on global loads. Scratch holds the value projection, then each stream's inverse RMS of the
// gated value. The F32 output holds the key, then the gated value, until `ngram_conv` finishes it.
__global__ __launch_bounds__(kTailThreads) void ngram_tail(
    const float* streams_data, const unsigned char* norm_key, const unsigned char* norm_query, uint64_t streams,
    uint64_t hidden, float epsilon, float gate_scale, uint32_t dtype, uint32_t bf16, float* scratch, float* output) {
    __shared__ float lds[kMaxWidth];
    __shared__ float inverse[kMaxStreams];
    __shared__ float gate[kMaxStreams];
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
        float g = atlas_q4_round(ordered_sum(lds + threadIdx.x * hidden, hidden), bf16);
        g = atlas_q4_round(__fdiv_rn(g, gate_scale), bf16);
        const float magnitude = atlas_q4_round(sqrtf(atlas_q4_round(fmaxf(fabsf(g), 1e-6f), bf16)), bf16);
        const float signed_gate = g == 0.0f ? 0.0f : copysignf(magnitude, g);
        gate[threadIdx.x] = atlas_q4_round(atlas_q4_sigmoid(signed_gate), bf16);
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
}

// Channel `c` normalises its gated value, convolves it over the history of its channel, shifts that
// history and adds the convolution to the gated value. The shift loads a batch of rows before storing them.
__global__ void ngram_conv(const float* __restrict__ inverse, const unsigned char* __restrict__ norm_conv,
                           const unsigned char* __restrict__ conv, uint64_t width, uint64_t hidden, uint64_t kernel,
                           uint64_t dilation, uint32_t dtype, uint32_t bf16, float* __restrict__ history,
                           float* __restrict__ output) {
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
}  // namespace

extern "C" int32_t atlas_hip_ngram_embedding_v1(
    const void* streams_data, uint64_t streams_offset, const void* rows, uint64_t rows_offset, const void* key,
    uint64_t key_offset, const void* value, uint64_t value_offset, const void* norm_key, uint64_t norm_key_offset,
    const void* norm_query, uint64_t norm_query_offset, const void* norm_conv, uint64_t norm_conv_offset,
    const void* conv, uint64_t conv_offset, uint64_t streams, uint64_t hidden, uint64_t embed_dim, uint64_t kernel,
    uint64_t dilation, float epsilon, float gate_scale, uint32_t dtype, uint32_t bf16_rounding, void* history,
    uint64_t history_offset, void* scratch, uint64_t scratch_bytes, void* output, uint64_t output_offset) {
    const uint64_t element = dtype == 2u ? 2u : 4u;
    if ((dtype != 1u && dtype != 2u) || bf16_rounding > 1u || streams == 0u || streams > kMaxStreams || hidden == 0u ||
        hidden > kMaxWidth / streams || embed_dim == 0u || kernel < 2u || scratch == nullptr ||
        hidden + streams > scratch_bytes / 4u ||
        dilation == 0u || !atlas_positive_finite(epsilon) || !atlas_positive_finite(gate_scale) ||
        (kernel - 1u) > UINT64_MAX / dilation) {
        return atlas_q4_invalid();
    }
    const uint64_t width = streams * hidden;
    const uint64_t history_rows = (kernel - 1u) * dilation;
    if (history_rows > UINT64_MAX / width || width > UINT64_MAX / embed_dim || width > UINT64_MAX / kernel ||
        !atlas_q4_valid_span(streams_data, streams_offset, width, 4u) ||
        !atlas_q4_valid_span(rows, rows_offset, embed_dim, 4u) ||
        !atlas_q4_valid_span(key, key_offset, width * embed_dim, element) ||
        !atlas_q4_valid_span(value, value_offset, hidden * embed_dim, element) ||
        !atlas_q4_valid_span(norm_key, norm_key_offset, width, element) ||
        !atlas_q4_valid_span(norm_query, norm_query_offset, width, element) ||
        !atlas_q4_valid_span(norm_conv, norm_conv_offset, width, element) ||
        !atlas_q4_valid_span(conv, conv_offset, width * kernel, element) ||
        !atlas_q4_valid_span(history, history_offset, history_rows * width, 4u) ||
        !atlas_q4_valid_span(output, output_offset, width, 4u)) {
        return atlas_q4_invalid();
    }
    const unsigned char* key_weights = atlas_bytes_at(key, key_offset);
    const unsigned char* value_weights = atlas_bytes_at(value, value_offset);
    const uint32_t vector =
        atlas_q4_vector_rows(key_weights, embed_dim, element) && atlas_q4_vector_rows(value_weights, embed_dim, element);
    const float* rows_data = atlas_input_at(rows, rows_offset);
    float* out = atlas_output_at(output, output_offset);
    float* value_scratch = static_cast<float*>(scratch);
    const dim3 grid(atlas_q4_grid(width + hidden, kProjectionThreads));
    const int32_t status =
        dtype == 2u ? ATLAS_HIP_LAUNCH(ngram_projection<2u>, grid, dim3(kProjectionThreads), 0, nullptr, rows_data,
                                       key_weights, value_weights, width, hidden, embed_dim, bf16_rounding, vector, out,
                                       value_scratch)
                    : ATLAS_HIP_LAUNCH(ngram_projection<1u>, grid, dim3(kProjectionThreads), 0, nullptr, rows_data,
                                       key_weights, value_weights, width, hidden, embed_dim, bf16_rounding, vector, out,
                                       value_scratch);
    if (status != 0) return status;
    const float* streams_input = atlas_input_at(streams_data, streams_offset);
    float* history_data = atlas_output_at(history, history_offset);
    const int32_t tail = ATLAS_HIP_LAUNCH(ngram_tail, dim3(1), dim3(kTailThreads), 0, nullptr, streams_input,
                                          atlas_bytes_at(norm_key, norm_key_offset),
                                          atlas_bytes_at(norm_query, norm_query_offset), streams, hidden, epsilon,
                                          gate_scale, dtype, bf16_rounding, value_scratch, out);
    if (tail != 0) return tail;
    return ATLAS_HIP_LAUNCH(ngram_conv, dim3(atlas_q4_grid(width, atlas_q4_threads)), dim3(atlas_q4_threads), 0,
                            nullptr, value_scratch + hidden, atlas_bytes_at(norm_conv, norm_conv_offset),
                            atlas_bytes_at(conv, conv_offset), width, hidden, kernel, dilation, dtype, bf16_rounding,
                            history_data, out);
}
