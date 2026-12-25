#include "atlas_hip_block_dot.h"
#include "atlas_hip_bridge.h"
#include "atlas_hip_helpers.h"
#include "atlas_hip_launch.h"
#include <hip/hip_runtime.h>
#include <limits>

// Separately rounded multiply and add, in exactly the CPU reference order.
// Contraction is disabled so no multiply-add is fused.
#pragma clang fp contract(off)

namespace {
__device__ float decode_ue8m0(unsigned encoded) {
    if (encoded == 0u) return __uint_as_float(0x00400000u);
    if (encoded == 255u) return __uint_as_float(0x7fc00000u);
    return __uint_as_float(encoded << 23u);
}

// `activation_scales` is null for an unquantized activation. Otherwise each
// block partial is multiplied by `activation_scale * weight_scale` (that
// product first) before it joins the accumulator, as the reference kernel.
// One thread forms one (row, 128-column block) partial with the reference's
// sequential inner loop and scale multiply; `atlas_row_block_dot` then adds a
// row's scaled partials in ascending block order from 0.0f.
//
// With `staged` set (16-byte aligned input and weights, columns a multiple of
// 128, at most ATLAS_DOT_THREADS blocks per row; checked by the launcher) the
// GPU block's rows, one contiguous span, are first copied to shared memory in
// coalesced 16-byte loads, and each thread then reads its block from there.
// Only where the bytes come from changes: every term, its decode and its
// position in the sum are the scalar loop's. Each 128-byte block is stored at
// a STAGED_STRIDE stride so the 16-byte shared reads of one wave do not
// collide on banks.
constexpr uint32_t STAGED_STRIDE = 144u;
static_assert(ATLAS_DOT_THREADS == 256u, "the E4M3 decode table is filled one code per thread");

__global__ void block_scaled_fp8_linear(const float* x, const float* activation_scales,
                                        const unsigned char* w, const unsigned char* s,
                                        uint64_t columns, uint64_t rows, uint64_t scale_columns,
                                        bool staged, float* y) {
    __shared__ uint4 stage[ATLAS_DOT_THREADS * STAGED_STRIDE / 16u];
    // atlas_decode_e4m3 of every code, computed once per GPU block by the same function (one code per
    // thread, ATLAS_DOT_THREADS == 256 codes), so a lookup returns the identical bits.
    __shared__ float decoded[256];
    decoded[threadIdx.x] = atlas_decode_e4m3(threadIdx.x);
    const uint64_t first_row = static_cast<uint64_t>(blockIdx.x) * atlas_rows_per_group(scale_columns);
    if (staged) {
        // scale_columns <= ATLAS_DOT_THREADS here, so the group is whole rows of full blocks.
        const uint64_t group_rows = atlas_rows_per_group(scale_columns);
        const uint64_t present = rows - first_row < group_rows ? rows - first_row : group_rows;
        const uint64_t chunks = present * scale_columns * 8u;
        const uint4* source = reinterpret_cast<const uint4*>(w + first_row * columns);
        for (uint64_t chunk = threadIdx.x; chunk < chunks; chunk += ATLAS_DOT_THREADS) {
            stage[(chunk / 8u) * (STAGED_STRIDE / 16u) + chunk % 8u] = source[chunk];
        }
    }
    __syncthreads();
    atlas_row_block_dot(rows, scale_columns, [&](uint64_t row, uint64_t block) {
        const uint64_t low = block * 128u;
        const uint64_t high = low + 128u < columns ? low + 128u : columns;
        float partial = 0.0f;
        if (staged) {
            const uint4* wv = stage + ((row - first_row) * scale_columns + block) * (STAGED_STRIDE / 16u);
            const float4* xv = reinterpret_cast<const float4*>(x + low);
#pragma unroll
            for (uint32_t chunk = 0; chunk < 8u; ++chunk) {
                const uint4 q = wv[chunk];
                const uint32_t words[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
                for (uint32_t word = 0; word < 4u; ++word) {
                    const float4 xs = xv[chunk * 4u + word];
                    const float xk[4] = {xs.x, xs.y, xs.z, xs.w};
#pragma unroll
                    for (uint32_t byte = 0; byte < 4u; ++byte) {
                        const unsigned code = (words[word] >> (8u * byte)) & 0xffu;
                        partial = __fadd_rn(partial, __fmul_rn(xk[byte], decoded[code]));
                    }
                }
            }
        } else {
            for (uint64_t k = low; k < high; ++k) {
                partial = __fadd_rn(partial, __fmul_rn(x[k], decoded[w[row * columns + k]]));
            }
        }
        const float scale = decode_ue8m0(s[(row / 128u) * scale_columns + block]);
        if (activation_scales == nullptr) return __fmul_rn(partial, scale);
        return __fmul_rn(partial, __fmul_rn(activation_scales[block], scale));
    }, y);
}

// The same product for weights scaled in 32x32 blocks and activations scaled per 32 values: one thread forms
// one (row, 32-column block) partial. Kept apart from the 128-wide kernel, whose staging assumes its width.
__global__ void block_scaled_fp8_linear_32(const float* x, const float* activation_scales, const unsigned char* w,
                                           const unsigned char* s, uint64_t columns, uint64_t rows,
                                           uint64_t scale_columns, float* y) {
    __shared__ float decoded[256];
    decoded[threadIdx.x] = atlas_decode_e4m3(threadIdx.x);
    __syncthreads();
    atlas_row_block_dot(rows, scale_columns, [&](uint64_t row, uint64_t block) {
        const uint64_t low = block * 32u;
        const uint64_t high = low + 32u < columns ? low + 32u : columns;
        float partial = 0.0f;
        for (uint64_t k = low; k < high; ++k) {
            partial = __fadd_rn(partial, __fmul_rn(x[k], decoded[w[row * columns + k]]));
        }
        const float scale = decode_ue8m0(s[(row / 32u) * scale_columns + block]);
        if (activation_scales == nullptr) return __fmul_rn(partial, scale);
        return __fmul_rn(partial, __fmul_rn(activation_scales[block], scale));
    }, y);
}

int32_t launch(const void* input, uint64_t input_offset, const void* activation_scales,
               uint64_t activation_scale_offset, const void* weights, uint64_t weight_offset,
               const void* scales, uint64_t scale_offset, uint64_t block_edge, uint64_t columns,
               uint64_t rows, void* output, uint64_t output_offset) {
    const uint64_t max_size = static_cast<uint64_t>(std::numeric_limits<size_t>::max());
    if (input == nullptr || weights == nullptr || scales == nullptr || output == nullptr ||
        columns == 0u || rows == 0u || (block_edge != 32u && block_edge != 128u) ||
        input_offset > max_size || weight_offset > max_size ||
        scale_offset > max_size || output_offset > max_size || activation_scale_offset > max_size ||
        columns > UINT64_MAX / rows) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    const uint64_t scale_columns = atlas_ceil_div(columns, block_edge);
    const uint64_t scale_rows = atlas_ceil_div(rows, block_edge);
    if (columns * rows > max_size - weight_offset || scale_rows * scale_columns > max_size - scale_offset ||
        columns > (max_size - input_offset) / 4u || rows > (max_size - output_offset) / 4u) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    if (activation_scales != nullptr && scale_columns > (max_size - activation_scale_offset) / 4u) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    const uint64_t per_group = atlas_rows_per_group(scale_columns);
    const uint64_t grid = atlas_ceil_div(rows, per_group);
    if (grid > UINT32_MAX) return static_cast<int32_t>(hipErrorInvalidConfiguration);
    const float* x = reinterpret_cast<const float*>(static_cast<const unsigned char*>(input) + input_offset);
    const unsigned char* w = static_cast<const unsigned char*>(weights) + weight_offset;
    const unsigned char* s = static_cast<const unsigned char*>(scales) + scale_offset;
    const float* a = activation_scales == nullptr
                         ? nullptr
                         : reinterpret_cast<const float*>(static_cast<const unsigned char*>(activation_scales) +
                                                          activation_scale_offset);
    float* y = reinterpret_cast<float*>(static_cast<unsigned char*>(output) + output_offset);
    const dim3 groups(static_cast<uint32_t>(grid));
    if (block_edge == 32u) {
        return ATLAS_HIP_LAUNCH(block_scaled_fp8_linear_32, groups, dim3(ATLAS_DOT_THREADS), 0, nullptr, x, a, w, s,
                                columns, rows, scale_columns, y);
    }
    const bool staged = reinterpret_cast<uintptr_t>(x) % 16u == 0u &&
                        reinterpret_cast<uintptr_t>(w) % 16u == 0u && columns % 128u == 0u &&
                        scale_columns <= ATLAS_DOT_THREADS;
    return ATLAS_HIP_LAUNCH(block_scaled_fp8_linear, groups, dim3(ATLAS_DOT_THREADS), 0, nullptr, x, a, w, s, columns,
                            rows, scale_columns, staged, y);
}
}

extern "C" int32_t atlas_hip_block_scaled_fp8_linear_v1(
    const void* input, uint64_t input_offset, const void* weights, uint64_t weight_offset,
    const void* scales, uint64_t scale_offset, uint64_t block_edge, uint64_t columns, uint64_t rows,
    void* output, uint64_t output_offset) {
    return launch(input, input_offset, nullptr, 0u, weights, weight_offset, scales, scale_offset, block_edge,
                  columns, rows, output, output_offset);
}

extern "C" int32_t atlas_hip_block_scaled_fp8_linear_scaled_v1(
    const void* input, uint64_t input_offset, const void* activation_scales,
    uint64_t activation_scale_offset, const void* weights, uint64_t weight_offset, const void* scales,
    uint64_t scale_offset, uint64_t block_edge, uint64_t columns, uint64_t rows, void* output,
    uint64_t output_offset) {
    if (activation_scales == nullptr) return static_cast<int32_t>(hipErrorInvalidValue);
    return launch(input, input_offset, activation_scales, activation_scale_offset, weights, weight_offset,
                  scales, scale_offset, block_edge, columns, rows, output, output_offset);
}
