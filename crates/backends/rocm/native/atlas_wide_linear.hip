#include "atlas_hip_block_dot.h"
#include "atlas_hip_bridge.h"
#include "atlas_hip_helpers.h"
#include "atlas_hip_launch.h"
#include <hip/hip_runtime.h>
#include <limits>

namespace {
constexpr uint32_t kQ8Columns = 32u;

// Partial sum of `count` columns that start at a multiple of 32, in ascending column order. A weight
// is code * scale: 8 bits times 11 bits, so the product is exact and the terms equal those of the
// decoded F32 matrix.
template <bool Vector>
__device__ inline float q8_partial(const float* x, const unsigned char* codes, const _Float16* scales,
                                   uint64_t count) {
    float partial = 0.0f;
    for (uint64_t block = 0; block * kQ8Columns < count; ++block) {
        const float scale = static_cast<float>(scales[block]);
        const float* xs = x + block * kQ8Columns;
        const unsigned char* q = codes + block * kQ8Columns;
        if (Vector) {
            for (uint32_t chunk = 0; chunk < kQ8Columns / 16u; ++chunk) {
                const uint4 packed = reinterpret_cast<const uint4*>(q)[chunk];
                const uint32_t words[4] = {packed.x, packed.y, packed.z, packed.w};
#pragma unroll
                for (uint32_t word = 0; word < 4u; ++word) {
                    const float4 v = reinterpret_cast<const float4*>(xs)[chunk * 4u + word];
                    const float values[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
                    for (uint32_t byte = 0; byte < 4u; ++byte) {
                        const int32_t code = static_cast<int32_t>(words[word] << (24u - 8u * byte)) >> 24;
                        const float weight = __fmul_rn(static_cast<float>(code), scale);
                        partial = __fadd_rn(partial, __fmul_rn(values[byte], weight));
                    }
                }
            }
        } else {
            for (uint32_t column = 0; column < kQ8Columns; ++column) {
                const float code = static_cast<float>(static_cast<signed char>(q[column]));
                partial = __fadd_rn(partial, __fmul_rn(xs[column], __fmul_rn(code, scale)));
            }
        }
    }
    return partial;
}

// Partials of `Block` columns from zero, added in block order. With 128 columns this is the
// accumulation of `linear_to_f32`; 32 columns serve activations scaled in groups of 32.
template <uint64_t Block>
__global__ void wide_linear_to_f32(const float* input, const float* activation_scales,
                                   const unsigned char* weights, uint64_t columns, uint64_t rows,
                                   uint64_t blocks, uint64_t stride, uint32_t dtype, bool vector,
                                   float* output) {
    atlas_row_block_dot(rows, blocks, [&](uint64_t row, uint64_t block) {
        const uint64_t start = block * Block;
        const uint64_t end = columns - start < Block ? columns : start + Block;
        const unsigned char* w = weights + row * stride;
        float partial = 0.0f;
        if (dtype == 3u) {
            const _Float16* scales = reinterpret_cast<const _Float16*>(w + columns) + start / kQ8Columns;
            partial = vector ? q8_partial<true>(input + start, w + start, scales, end - start)
                             : q8_partial<false>(input + start, w + start, scales, end - start);
        } else {
            for (uint64_t column = start; column < end; ++column) {
                const float weight = dtype == 1u
                    ? reinterpret_cast<const float*>(w)[column]
                    : __uint_as_float(static_cast<uint32_t>(reinterpret_cast<const uint16_t*>(w)[column]) << 16u);
                partial = __fadd_rn(partial, __fmul_rn(input[column], weight));
            }
        }
        return activation_scales == nullptr ? partial : __fmul_rn(partial, activation_scales[block]);
    }, output);
}
}

extern "C" int32_t atlas_hip_wide_linear_to_f32_v1(
    const void* input, uint64_t input_offset, const void* activation_scales,
    uint64_t activation_scales_offset, uint64_t activation_block, const void* weights, uint64_t weight_offset,
    uint64_t columns, uint64_t rows, uint32_t dtype, void* output, uint64_t output_offset) {
    const uint64_t max_size = static_cast<uint64_t>(std::numeric_limits<size_t>::max());
    if (input == nullptr || weights == nullptr || output == nullptr || columns == 0 || rows == 0 ||
        (activation_block != 32u && activation_block != 128u) || dtype < 1u || dtype > 3u || (dtype == 3u && columns % kQ8Columns != 0u) || input_offset > max_size ||
        activation_scales_offset > max_size || weight_offset > max_size || output_offset > max_size) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    const uint64_t blocks = atlas_ceil_div(columns, activation_block);
    const uint64_t grid = atlas_ceil_div(rows, atlas_rows_per_group(blocks));
    if (grid > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
        return static_cast<int32_t>(hipErrorInvalidConfiguration);
    }
    const uint64_t stride = dtype == 1u ? columns * 4u : dtype == 2u ? columns * 2u : columns / kQ8Columns * 34u;
    const float* x = reinterpret_cast<const float*>(static_cast<const unsigned char*>(input) + input_offset);
    const float* a = activation_scales == nullptr
        ? nullptr
        : reinterpret_cast<const float*>(static_cast<const unsigned char*>(activation_scales) + activation_scales_offset);
    const unsigned char* w = static_cast<const unsigned char*>(weights) + weight_offset;
    float* y = reinterpret_cast<float*>(static_cast<unsigned char*>(output) + output_offset);
    // 16-byte loads need every row and the input to start on 16 bytes.
    const bool vector = reinterpret_cast<uintptr_t>(x) % 16u == 0u && reinterpret_cast<uintptr_t>(w) % 16u == 0u &&
                        stride % 16u == 0u;
    if (activation_block == 32u) {
        return ATLAS_HIP_LAUNCH(wide_linear_to_f32<32u>, dim3(static_cast<uint32_t>(grid)),
                                dim3(ATLAS_DOT_THREADS), 0, nullptr, x, a, w, columns, rows, blocks, stride,
                                dtype, vector, y);
    }
    return ATLAS_HIP_LAUNCH(wide_linear_to_f32<128u>, dim3(static_cast<uint32_t>(grid)), dim3(ATLAS_DOT_THREADS),
                            0, nullptr, x, a, w, columns, rows, blocks, stride, dtype, vector, y);
}
