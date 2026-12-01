#include "atlas_hip_bridge.h"
#include <hip/hip_runtime.h>
#include <cmath>
#include <limits>

#pragma clang fp contract(off)

namespace {
constexpr uint64_t kBlock = 128u;

__device__ float dot_blocked(const float* a, const float* b, uint64_t n) {
    float total = 0.0f;
    for (uint64_t low = 0; low < n; low += kBlock) {
        const uint64_t high = low + kBlock < n ? low + kBlock : n;
        float partial = 0.0f;
        for (uint64_t k = low; k < high; ++k) partial = __fadd_rn(partial, __fmul_rn(a[k], b[k]));
        total = __fadd_rn(total, partial);
    }
    return total;
}

__device__ float sigmoid_f(float x) {
    return __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-x)));
}

// rsqrt(mean(x^2) + eps) as 1 / sqrt, over the flattened streams.
__device__ float norm_factor(const float* x, uint64_t n, float eps) {
    const float mean = __fdiv_rn(dot_blocked(x, x, n), static_cast<float>(n));
    // sqrtf, not __fsqrt_rn: in this toolchain __fsqrt_rn is the native v_sqrt_f32, which is
    // not correctly rounded, while sqrtf lowers to the correctly rounded sequence.
    return __fdiv_rn(1.0f, sqrtf(__fadd_rn(mean, eps)));
}

__device__ void accumulate_stream(float* y, const float* x, uint64_t h, uint64_t hidden, float weight) {
    for (uint64_t d = 0; d < hidden; ++d) {
        const float accumulator = h == 0u ? 0.0f : y[d];
        y[d] = __fadd_rn(accumulator, __fmul_rn(weight, x[h * hidden + d]));
    }
}

__device__ void normalise_columns(float* comb, uint64_t streams, float eps) {
    for (uint64_t k = 0; k < streams; ++k) {
        float column_sum = 0.0f;
        for (uint64_t j = 0; j < streams; ++j) column_sum = __fadd_rn(column_sum, comb[j * streams + k]);
        for (uint64_t j = 0; j < streams; ++j) comb[j * streams + k] = __fdiv_rn(comb[j * streams + k], __fadd_rn(column_sum, eps));
    }
}

__global__ void hyper_connection_coefficients(const float* x, const float* w, const float* base,
                                              const float* scale, uint64_t streams, uint64_t hidden,
                                              uint32_t iterations, float norm_eps, float hc_eps,
                                              float* coefficients) {
    const uint64_t flat = streams * hidden;
    const float factor = norm_factor(x, flat, norm_eps);
    for (uint64_t h = 0; h < streams; ++h) {
        const float mix = __fmul_rn(dot_blocked(w + h * flat, x, flat), factor);
        coefficients[h] = __fadd_rn(sigmoid_f(__fadd_rn(__fmul_rn(mix, scale[0]), base[h])), hc_eps);
    }
    for (uint64_t k = 0; k < streams; ++k) {
        const uint64_t row = streams + k;
        const float mix = __fmul_rn(dot_blocked(w + row * flat, x, flat), factor);
        coefficients[streams + k] = __fmul_rn(2.0f, sigmoid_f(__fadd_rn(__fmul_rn(mix, scale[1]), base[row])));
    }
    float* comb = coefficients + 2u * streams;
    for (uint64_t j = 0; j < streams; ++j) {
        for (uint64_t k = 0; k < streams; ++k) {
            const uint64_t row = 2u * streams + j * streams + k;
            const float mix = __fmul_rn(dot_blocked(w + row * flat, x, flat), factor);
            comb[j * streams + k] = __fadd_rn(__fmul_rn(mix, scale[2]), base[row]);
        }
    }
    for (uint64_t j = 0; j < streams; ++j) {
        float* values = comb + j * streams;
        float row_max = -INFINITY;
        for (uint64_t k = 0; k < streams; ++k) row_max = fmaxf(row_max, values[k]);
        for (uint64_t k = 0; k < streams; ++k) values[k] = expf(__fsub_rn(values[k], row_max));
        float row_sum = 0.0f;
        for (uint64_t k = 0; k < streams; ++k) row_sum = __fadd_rn(row_sum, values[k]);
        for (uint64_t k = 0; k < streams; ++k) values[k] = __fadd_rn(__fdiv_rn(values[k], row_sum), hc_eps);
    }
    normalise_columns(comb, streams, hc_eps);
    for (uint32_t iteration = 1; iteration < iterations; ++iteration) {
        for (uint64_t j = 0; j < streams; ++j) {
            float* values = comb + j * streams;
            float row_sum = 0.0f;
            for (uint64_t k = 0; k < streams; ++k) row_sum = __fadd_rn(row_sum, values[k]);
            for (uint64_t k = 0; k < streams; ++k) values[k] = __fdiv_rn(values[k], __fadd_rn(row_sum, hc_eps));
        }
        normalise_columns(comb, streams, hc_eps);
    }
}

__global__ void hyper_connection_mix(const float* x, const float* coefficients, uint64_t streams,
                                     uint64_t hidden, float* y) {
    for (uint64_t h = 0; h < streams; ++h) accumulate_stream(y, x, h, hidden, coefficients[h]);
}

__global__ void hyper_connection_post(const float* x, const float* residual, const float* coefficients,
                                      uint64_t streams, uint64_t hidden, float* out) {
    const float* post = coefficients + streams;
    const float* comb = coefficients + 2u * streams;
    for (uint64_t k = 0; k < streams; ++k) {
        for (uint64_t d = 0; d < hidden; ++d) {
            float sum = 0.0f;
            for (uint64_t j = 0; j < streams; ++j) sum = __fadd_rn(sum, __fmul_rn(comb[j * streams + k], residual[j * hidden + d]));
            out[k * hidden + d] = __fadd_rn(__fmul_rn(post[k], x[d]), sum);
        }
    }
}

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
    hipLaunchKernelGGL(hyper_connection_coefficients, dim3(1), dim3(1), 0, nullptr,
        input_at(streams, streams_offset), input_at(hc_fn, fn_offset), input_at(base, base_offset),
        input_at(scale, scale_offset), stream_count, hidden, iterations, norm_eps, hc_eps,
        output_at(coefficients, coefficient_offset));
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
    hipLaunchKernelGGL(hyper_connection_mix, dim3(1), dim3(1), 0, nullptr,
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
    hipLaunchKernelGGL(hyper_connection_post, dim3(1), dim3(1), 0, nullptr,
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
    hipLaunchKernelGGL(hyper_connection_head, dim3(1), dim3(1), 0, nullptr,
        input_at(streams, streams_offset), input_at(hc_fn, fn_offset), input_at(base, base_offset),
        input_at(scale, scale_offset), stream_count, hidden, norm_eps, hc_eps,
        output_at(output, output_offset));
    return static_cast<int32_t>(hipGetLastError());
}
