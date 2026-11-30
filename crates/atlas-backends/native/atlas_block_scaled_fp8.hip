#include "atlas_hip_bridge.h"
#include <hip/hip_runtime.h>
#include <limits>

// Separately rounded multiply and add, in exactly the CPU reference order.
// Contraction is disabled so no multiply-add is fused.
#pragma clang fp contract(off)

namespace {
__device__ float decode_e4m3(unsigned code) {
    if ((code & 0x7fu) == 0x7fu) return __uint_as_float(0x7fc00000u);
    const unsigned exponent = (code >> 3u) & 15u;
    const unsigned mantissa = code & 7u;
    const unsigned sign = (code & 0x80u) << 24u;
    if (exponent == 0u) {
        // mantissa/8 * 2^-6; 2^-9 is the f32 pattern 0x3b000000. Exact.
        const float magnitude = __fmul_rn(static_cast<float>(mantissa), __uint_as_float(0x3b000000u));
        return __uint_as_float(__float_as_uint(magnitude) | sign);
    }
    return __uint_as_float(sign | ((exponent + 120u) << 23u) | (mantissa << 20u));
}

__device__ float decode_ue8m0(unsigned encoded) {
    if (encoded == 0u) return __uint_as_float(0x00400000u);
    if (encoded == 255u) return __uint_as_float(0x7fc00000u);
    return __uint_as_float(encoded << 23u);
}

// `activation_scales` is null for an unquantized activation. Otherwise each
// block partial is multiplied by `activation_scale * weight_scale` (that
// product first) before it joins the accumulator, as the reference kernel.
__global__ void block_scaled_fp8_linear(const float* x, const float* activation_scales,
                                        const unsigned char* w, const unsigned char* s,
                                        uint64_t columns, uint64_t rows, uint64_t scale_columns, float* y) {
    const uint64_t row = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    float accumulator = 0.0f;
    for (uint64_t block = 0; block < scale_columns; ++block) {
        const uint64_t low = block * 128u;
        const uint64_t high = low + 128u < columns ? low + 128u : columns;
        float partial = 0.0f;
        for (uint64_t k = low; k < high; ++k) {
            partial = __fadd_rn(partial, __fmul_rn(x[k], decode_e4m3(w[row * columns + k])));
        }
        const float scale = decode_ue8m0(s[(row / 128u) * scale_columns + block]);
        if (activation_scales == nullptr) {
            accumulator = __fadd_rn(accumulator, __fmul_rn(partial, scale));
        } else {
            accumulator = __fadd_rn(accumulator,
                                    __fmul_rn(partial, __fmul_rn(activation_scales[block], scale)));
        }
    }
    y[row] = accumulator;
}

int32_t launch(const void* input, uint64_t input_offset, const void* activation_scales,
               uint64_t activation_scale_offset, const void* weights, uint64_t weight_offset,
               const void* scales, uint64_t scale_offset, uint64_t columns, uint64_t rows, void* output,
               uint64_t output_offset) {
    const uint64_t max_size = static_cast<uint64_t>(std::numeric_limits<size_t>::max());
    if (input == nullptr || weights == nullptr || scales == nullptr || output == nullptr ||
        columns == 0u || rows == 0u || input_offset > max_size || weight_offset > max_size ||
        scale_offset > max_size || output_offset > max_size || activation_scale_offset > max_size ||
        columns > UINT64_MAX / rows) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    const uint64_t scale_columns = columns / 128u + (columns % 128u != 0u);
    const uint64_t scale_rows = rows / 128u + (rows % 128u != 0u);
    if (columns * rows > max_size - weight_offset || scale_rows * scale_columns > max_size - scale_offset ||
        columns > (max_size - input_offset) / 4u || rows > (max_size - output_offset) / 4u) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    if (activation_scales != nullptr && scale_columns > (max_size - activation_scale_offset) / 4u) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    constexpr uint32_t block = 64u;
    const uint64_t grid = rows / block + (rows % block != 0u);
    if (grid > UINT32_MAX) return static_cast<int32_t>(hipErrorInvalidConfiguration);
    hipLaunchKernelGGL(block_scaled_fp8_linear, dim3(static_cast<uint32_t>(grid)), dim3(block), 0, nullptr,
        reinterpret_cast<const float*>(static_cast<const unsigned char*>(input) + input_offset),
        activation_scales == nullptr
            ? nullptr
            : reinterpret_cast<const float*>(static_cast<const unsigned char*>(activation_scales) +
                                             activation_scale_offset),
        static_cast<const unsigned char*>(weights) + weight_offset,
        static_cast<const unsigned char*>(scales) + scale_offset, columns, rows, scale_columns,
        reinterpret_cast<float*>(static_cast<unsigned char*>(output) + output_offset));
    return static_cast<int32_t>(hipGetLastError());
}
}

extern "C" int32_t atlas_hip_block_scaled_fp8_linear_v1(
    const void* input, uint64_t input_offset, const void* weights, uint64_t weight_offset,
    const void* scales, uint64_t scale_offset, uint64_t columns, uint64_t rows,
    void* output, uint64_t output_offset) {
    return launch(input, input_offset, nullptr, 0u, weights, weight_offset, scales, scale_offset, columns,
                  rows, output, output_offset);
}

extern "C" int32_t atlas_hip_block_scaled_fp8_linear_scaled_v1(
    const void* input, uint64_t input_offset, const void* activation_scales,
    uint64_t activation_scale_offset, const void* weights, uint64_t weight_offset, const void* scales,
    uint64_t scale_offset, uint64_t columns, uint64_t rows, void* output, uint64_t output_offset) {
    if (activation_scales == nullptr) return static_cast<int32_t>(hipErrorInvalidValue);
    return launch(input, input_offset, activation_scales, activation_scale_offset, weights, weight_offset,
                  scales, scale_offset, columns, rows, output, output_offset);
}
