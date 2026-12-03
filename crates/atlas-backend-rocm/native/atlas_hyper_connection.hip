#include "atlas_hip_block_dot.h"
#include "atlas_hip_bridge.h"
#include "atlas_hip_math.h"
#include <hip/hip_runtime.h>
#include <cmath>
#include <limits>

// Scalar reference-order kernels. Every multiply, add, divide and square root
// is separately rounded (no contraction, no fast-math), and every long dot
// product sums 128-element blocks sequentially before adding the block
// partials, exactly like the CPU reference. The exponential (inside sigmoid and the
// softmax) uses atlas_exp_rounded (double result rounded to float), which agrees
// with the CPU except in rare double-rounding cases.
#pragma clang fp contract(off)

namespace {
constexpr uint32_t kThreads = ATLAS_DOT_THREADS;

__device__ float dot_blocked(const float* a, const float* b, uint64_t n) {
    return atlas_block_dot(n, [=](uint64_t k) { return __fmul_rn(a[k], b[k]); });
}

__device__ float sigmoid_f(float x) {
    return __fdiv_rn(1.0f, __fadd_rn(1.0f, atlas_exp_rounded(-x)));
}

// rsqrt(mean(x^2) + eps) as 1 / sqrt, over the flattened streams.
__device__ float norm_factor(const float* x, uint64_t n, float eps) {
    const float mean = __fdiv_rn(dot_blocked(x, x, n), static_cast<float>(n));
    // sqrtf, not __fsqrt_rn: in this toolchain __fsqrt_rn is the native v_sqrt_f32, which is
    // not correctly rounded, while sqrtf lowers to the correctly rounded sequence.
    return __fdiv_rn(1.0f, sqrtf(__fadd_rn(mean, eps)));
}

// y[d] = sum_h pre_h * x[h][d], accumulated into y in ascending h so each
// element sees the same ordered sum as the CPU reference. The calling block's threads stride over d.
__device__ void accumulate_stream(float* y, const float* x, uint64_t h, uint64_t hidden, float weight) {
    for (uint64_t d = threadIdx.x; d < hidden; d += blockDim.x) {
        const float accumulator = h == 0u ? 0.0f : y[d];
        y[d] = __fadd_rn(accumulator, __fmul_rn(weight, x[h * hidden + d]));
    }
}

// Column k of the row-major comb matrix: sum over j ascending, then each element divided by
// (sum + eps). Columns are independent, so thread k owns column k; the caller synchronises.
__device__ void normalise_column(float* comb, uint64_t streams, uint64_t k, float eps) {
    float column_sum = 0.0f;
    for (uint64_t j = 0; j < streams; ++j) column_sum = __fadd_rn(column_sum, comb[j * streams + k]);
    for (uint64_t j = 0; j < streams; ++j) comb[j * streams + k] = __fdiv_rn(comb[j * streams + k], __fadd_rn(column_sum, eps));
}

// Row j: sum over k ascending, then each element divided by (sum + eps). Rows are independent.
__device__ void normalise_row(float* comb, uint64_t streams, uint64_t j, float eps) {
    float* values = comb + j * streams;
    float row_sum = 0.0f;
    for (uint64_t k = 0; k < streams; ++k) row_sum = __fadd_rn(row_sum, values[k]);
    for (uint64_t k = 0; k < streams; ++k) values[k] = __fdiv_rn(values[k], __fadd_rn(row_sum, eps));
}

// Pass 1, one GPU block per mixing row (`2*streams + streams^2` rows, row r of `w` against the
// flattened streams): coefficients[r] = dot(w_row, x) * norm_factor, the raw mix before activation.
// Every block recomputes the same bit-identical norm factor, so no cross-block synchronisation or
// scratch is needed; the raw mixes are parked in the coefficient buffer, which has exactly one slot
// per row.
__global__ void hyper_connection_mixes(const float* x, const float* w, uint64_t streams, uint64_t hidden,
                                       float norm_eps, float* coefficients) {
    const uint64_t flat = streams * hidden;
    const float factor = norm_factor(x, flat, norm_eps);
    const float mix = __fmul_rn(dot_blocked(w + static_cast<uint64_t>(blockIdx.x) * flat, x, flat), factor);
    if (threadIdx.x == 0u) coefficients[blockIdx.x] = mix;
}

// Pass 2, one block: pre[h], post[k] and the comb logits are finished independently per slot (the
// raw mix is read from and written back to the same slot), then the threads run the small Sinkhorn
// one row or column per thread. pre at 0, post at `streams`, comb at `2 * streams`.
__global__ void hyper_connection_finish(const float* base, const float* scale, uint64_t streams,
                                        uint32_t iterations, float hc_eps, float* coefficients) {
    const uint64_t mixes = (streams + 2u) * streams;
    for (uint64_t row = threadIdx.x; row < mixes; row += blockDim.x) {
        const float mix = coefficients[row];
        if (row < streams) {
            coefficients[row] = __fadd_rn(sigmoid_f(__fadd_rn(__fmul_rn(mix, scale[0]), base[row])), hc_eps);
        } else if (row < 2u * streams) {
            coefficients[row] = __fmul_rn(2.0f, sigmoid_f(__fadd_rn(__fmul_rn(mix, scale[1]), base[row])));
        } else {
            coefficients[row] = __fadd_rn(__fmul_rn(mix, scale[2]), base[row]);
        }
    }
    __syncthreads();
    // The small Sinkhorn: every row (then every column) is independent within a pass and keeps its
    // sequential ascending order; passes are separated by barriers, in the original pass order.
    float* comb = coefficients + 2u * streams;
    for (uint64_t j = threadIdx.x; j < streams; j += blockDim.x) {
        float* values = comb + j * streams;
        float row_max = -INFINITY;
        for (uint64_t k = 0; k < streams; ++k) row_max = fmaxf(row_max, values[k]);
        for (uint64_t k = 0; k < streams; ++k) values[k] = atlas_exp_rounded(__fsub_rn(values[k], row_max));
        float row_sum = 0.0f;
        for (uint64_t k = 0; k < streams; ++k) row_sum = __fadd_rn(row_sum, values[k]);
        for (uint64_t k = 0; k < streams; ++k) values[k] = __fadd_rn(__fdiv_rn(values[k], row_sum), hc_eps);
    }
    __syncthreads();
    for (uint64_t k = threadIdx.x; k < streams; k += blockDim.x) normalise_column(comb, streams, k, hc_eps);
    __syncthreads();
    for (uint32_t iteration = 1; iteration < iterations; ++iteration) {
        for (uint64_t j = threadIdx.x; j < streams; j += blockDim.x) normalise_row(comb, streams, j, hc_eps);
        __syncthreads();
        for (uint64_t k = threadIdx.x; k < streams; k += blockDim.x) normalise_column(comb, streams, k, hc_eps);
        __syncthreads();
    }
}

__global__ void hyper_connection_mix(const float* x, const float* coefficients, uint64_t streams,
                                     uint64_t hidden, float* y) {
    const uint64_t d = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (d >= hidden) return;
    float accumulator = 0.0f;
    for (uint64_t h = 0; h < streams; ++h) {
        accumulator = __fadd_rn(accumulator, __fmul_rn(coefficients[h], x[h * hidden + d]));
    }
    y[d] = accumulator;
}

__global__ void hyper_connection_post(const float* x, const float* residual, const float* coefficients,
                                      uint64_t streams, uint64_t hidden, float* out) {
    const uint64_t element = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (element >= streams * hidden) return;
    const uint64_t k = element / hidden;
    const uint64_t d = element % hidden;
    const float* post = coefficients + streams;
    const float* comb = coefficients + 2u * streams;
    float sum = 0.0f;
    for (uint64_t j = 0; j < streams; ++j) sum = __fadd_rn(sum, __fmul_rn(comb[j * streams + k], residual[j * hidden + d]));
    out[element] = __fadd_rn(__fmul_rn(post[k], x[d]), sum);
}

// One block. The weight of each stream h is a block-parallel dot (every thread receives it), then
// the threads stride over d for that h, exactly the original h-outer order.
__global__ void hyper_connection_head(const float* x, const float* w, const float* base, const float* scale,
                                      uint64_t streams, uint64_t hidden, float norm_eps, float hc_eps, float* y) {
    const uint64_t flat = streams * hidden;
    const float factor = norm_factor(x, flat, norm_eps);
    for (uint64_t h = 0; h < streams; ++h) {
        const float mix = dot_blocked(w + h * flat, x, flat);
        const float argument = __fadd_rn(__fmul_rn(__fmul_rn(mix, factor), scale[0]), base[h]);
        accumulate_stream(y, x, h, hidden, __fadd_rn(sigmoid_f(argument), hc_eps));
    }
}

bool span(const void* p, uint64_t offset, uint64_t count) {
    const uint64_t max = static_cast<uint64_t>(std::numeric_limits<size_t>::max());
    return p != nullptr && count != 0u && offset <= max && count <= (max - offset) / 4u;
}

// streams * hidden, (2 + streams) * streams and their product, all checked.
bool geometry(uint64_t streams, uint64_t hidden, uint64_t* flat, uint64_t* mixes, uint64_t* matrix) {
    if (streams == 0u || hidden == 0u || streams > UINT64_MAX / hidden) return false;
    *flat = streams * hidden;
    if (streams > UINT64_MAX - 2u || streams + 2u > UINT64_MAX / streams) return false;
    *mixes = (streams + 2u) * streams;
    if (*mixes > UINT64_MAX / *flat) return false;
    *matrix = *mixes * *flat;
    return streams <= UINT64_MAX / streams && streams * streams <= UINT64_MAX - streams;
}

bool positive_finite(float value) { return std::isfinite(value) && value > 0.0f; }

const float* input_at(const void* p, uint64_t offset) {
    return reinterpret_cast<const float*>(static_cast<const unsigned char*>(p) + offset);
}
float* output_at(void* p, uint64_t offset) {
    return reinterpret_cast<float*>(static_cast<unsigned char*>(p) + offset);
}
}

extern "C" int32_t atlas_hip_hyper_connection_coefficients_v1(
    const void* streams, uint64_t streams_offset, const void* hc_fn, uint64_t fn_offset,
    const void* base, uint64_t base_offset, const void* scale, uint64_t scale_offset,
    uint64_t stream_count, uint64_t hidden, uint32_t iterations, float norm_eps, float hc_eps,
    void* coefficients, uint64_t coefficient_offset) {
    uint64_t flat = 0, mixes = 0, matrix = 0;
    if (!geometry(stream_count, hidden, &flat, &mixes, &matrix) || iterations == 0u ||
        !positive_finite(norm_eps) || !positive_finite(hc_eps) ||
        !span(streams, streams_offset, flat) || !span(hc_fn, fn_offset, matrix) ||
        !span(base, base_offset, mixes) || !span(scale, scale_offset, 3u) ||
        !span(coefficients, coefficient_offset, 2u * stream_count + stream_count * stream_count)) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    if (mixes > UINT32_MAX) return static_cast<int32_t>(hipErrorInvalidConfiguration);
    float* output = output_at(coefficients, coefficient_offset);
    hipLaunchKernelGGL(hyper_connection_mixes, dim3(static_cast<uint32_t>(mixes)), dim3(kThreads), 0, nullptr,
        input_at(streams, streams_offset), input_at(hc_fn, fn_offset), stream_count, hidden, norm_eps, output);
    const int32_t first = static_cast<int32_t>(hipGetLastError());
    if (first != static_cast<int32_t>(hipSuccess)) return first;
    hipLaunchKernelGGL(hyper_connection_finish, dim3(1), dim3(kThreads), 0, nullptr,
        input_at(base, base_offset), input_at(scale, scale_offset), stream_count, iterations, hc_eps, output);
    return static_cast<int32_t>(hipGetLastError());
}

extern "C" int32_t atlas_hip_hyper_connection_mix_v1(
    const void* streams, uint64_t streams_offset, const void* coefficients,
    uint64_t coefficient_offset, uint64_t stream_count, uint64_t hidden, void* mixed,
    uint64_t mixed_offset) {
    uint64_t flat = 0, mixes = 0, matrix = 0;
    if (!geometry(stream_count, hidden, &flat, &mixes, &matrix) ||
        !span(streams, streams_offset, flat) ||
        !span(coefficients, coefficient_offset, 2u * stream_count + stream_count * stream_count) ||
        !span(mixed, mixed_offset, hidden)) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    const uint64_t grid = hidden / kThreads + (hidden % kThreads != 0u ? 1u : 0u);
    if (grid > UINT32_MAX) return static_cast<int32_t>(hipErrorInvalidConfiguration);
    hipLaunchKernelGGL(hyper_connection_mix, dim3(static_cast<uint32_t>(grid)), dim3(kThreads), 0, nullptr,
        input_at(streams, streams_offset), input_at(coefficients, coefficient_offset), stream_count,
        hidden, output_at(mixed, mixed_offset));
    return static_cast<int32_t>(hipGetLastError());
}

extern "C" int32_t atlas_hip_hyper_connection_post_v1(
    const void* sublayer, uint64_t sublayer_offset, const void* residual, uint64_t residual_offset,
    const void* coefficients, uint64_t coefficient_offset, uint64_t stream_count, uint64_t hidden,
    void* output, uint64_t output_offset) {
    uint64_t flat = 0, mixes = 0, matrix = 0;
    if (!geometry(stream_count, hidden, &flat, &mixes, &matrix) ||
        !span(sublayer, sublayer_offset, hidden) || !span(residual, residual_offset, flat) ||
        !span(coefficients, coefficient_offset, 2u * stream_count + stream_count * stream_count) ||
        !span(output, output_offset, flat)) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    const uint64_t grid = flat / kThreads + (flat % kThreads != 0u ? 1u : 0u);
    if (grid > UINT32_MAX) return static_cast<int32_t>(hipErrorInvalidConfiguration);
    hipLaunchKernelGGL(hyper_connection_post, dim3(static_cast<uint32_t>(grid)), dim3(kThreads), 0, nullptr,
        input_at(sublayer, sublayer_offset), input_at(residual, residual_offset),
        input_at(coefficients, coefficient_offset), stream_count, hidden,
        output_at(output, output_offset));
    return static_cast<int32_t>(hipGetLastError());
}

extern "C" int32_t atlas_hip_hyper_connection_head_v1(
    const void* streams, uint64_t streams_offset, const void* hc_fn, uint64_t fn_offset,
    const void* base, uint64_t base_offset, const void* scale, uint64_t scale_offset,
    uint64_t stream_count, uint64_t hidden, float norm_eps, float hc_eps,
    void* output, uint64_t output_offset) {
    uint64_t flat = 0, mixes = 0, matrix = 0;
    if (!geometry(stream_count, hidden, &flat, &mixes, &matrix) ||
        !positive_finite(norm_eps) || !positive_finite(hc_eps) ||
        !span(streams, streams_offset, flat) ||
        stream_count > UINT64_MAX / flat || !span(hc_fn, fn_offset, stream_count * flat) ||
        !span(base, base_offset, stream_count) || !span(scale, scale_offset, 1u) ||
        !span(output, output_offset, hidden)) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    hipLaunchKernelGGL(hyper_connection_head, dim3(1), dim3(kThreads), 0, nullptr,
        input_at(streams, streams_offset), input_at(hc_fn, fn_offset), input_at(base, base_offset),
        input_at(scale, scale_offset), stream_count, hidden, norm_eps, hc_eps,
        output_at(output, output_offset));
    return static_cast<int32_t>(hipGetLastError());
}
