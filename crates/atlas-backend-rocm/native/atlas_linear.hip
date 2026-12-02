#include "atlas_hip_block_dot.h"
#include "atlas_hip_bridge.h"
#include <hip/hip_runtime.h>
#include <limits>

namespace {
__global__ void linear_to_f32(const float* input, const unsigned char* weights,
                             uint64_t columns, uint64_t rows, uint64_t blocks, uint32_t dtype,
                             bool vector, float* output) {
    // Blocked accumulation shared with the CPU reference and the independent
    // oracle: each 128-column block is summed sequentially from zero and the
    // block partials are then summed in order. One thread forms one (row,
    // block) partial; `atlas_row_block_dot` adds a row's partials ascending.
    atlas_row_block_dot(rows, blocks, [&](uint64_t row, uint64_t block) {
        const uint64_t start = block * ATLAS_DOT_BLOCK;
        const uint64_t end = columns - start < ATLAS_DOT_BLOCK ? columns : start + ATLAS_DOT_BLOCK;
        float partial = 0.0f;
        if (vector && end - start == ATLAS_DOT_BLOCK) {
            // The same terms in the same order, fetched in 16-byte loads (alignment checked by the
            // launcher).
            const float4* xv = reinterpret_cast<const float4*>(input + start);
            if (dtype == 1u) {
                const float4* wv = reinterpret_cast<const float4*>(reinterpret_cast<const float*>(weights) + row * columns + start);
#pragma unroll 4
                for (uint32_t chunk = 0; chunk < ATLAS_DOT_BLOCK / 4u; ++chunk) {
                    const float4 ws = wv[chunk];
                    const float4 xs = xv[chunk];
                    partial = __fadd_rn(partial, __fmul_rn(xs.x, ws.x));
                    partial = __fadd_rn(partial, __fmul_rn(xs.y, ws.y));
                    partial = __fadd_rn(partial, __fmul_rn(xs.z, ws.z));
                    partial = __fadd_rn(partial, __fmul_rn(xs.w, ws.w));
                }
            } else {
                const uint4* wv = reinterpret_cast<const uint4*>(reinterpret_cast<const uint16_t*>(weights) + row * columns + start);
#pragma unroll 2
                for (uint32_t chunk = 0; chunk < ATLAS_DOT_BLOCK / 8u; ++chunk) {
                    const uint4 q = wv[chunk];
                    const uint32_t words[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
                    for (uint32_t word = 0; word < 4u; ++word) {
                        const float2 xs = reinterpret_cast<const float2*>(xv)[chunk * 4u + word];
                        partial = __fadd_rn(partial, __fmul_rn(xs.x, __uint_as_float(words[word] << 16u)));
                        partial = __fadd_rn(partial, __fmul_rn(xs.y, __uint_as_float(words[word] & 0xffff0000u)));
                    }
                }
            }
            return partial;
        }
        for (uint64_t column = start; column < end; ++column) {
            const uint64_t index = row * columns + column;
            const float weight = dtype == 1u
                ? reinterpret_cast<const float*>(weights)[index]
                : __uint_as_float(static_cast<uint32_t>(reinterpret_cast<const uint16_t*>(weights)[index]) << 16u);
            // Explicit separate roundings match the scalar CPU oracle's order.
            partial = __fadd_rn(partial, __fmul_rn(input[column], weight));
        }
        return partial;
    }, output);
}
}

extern "C" int32_t atlas_hip_linear_to_f32_v1(
    const void* input, uint64_t input_offset, const void* weights,
    uint64_t weight_offset, uint64_t columns, uint64_t rows, uint32_t dtype,
    void* output, uint64_t output_offset) {
    const uint64_t max_size = static_cast<uint64_t>(std::numeric_limits<size_t>::max());
    if (input == nullptr || weights == nullptr || output == nullptr || columns == 0 || rows == 0 ||
        (dtype != 1u && dtype != 2u) || input_offset > max_size || weight_offset > max_size || output_offset > max_size) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    const uint64_t blocks = columns / ATLAS_DOT_BLOCK + (columns % ATLAS_DOT_BLOCK != 0u);
    const uint64_t per_group = atlas_rows_per_group(blocks);
    const uint64_t grid = rows / per_group + (rows % per_group != 0);
    if (grid > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) return static_cast<int32_t>(hipErrorInvalidConfiguration);
    const float* x = reinterpret_cast<const float*>(static_cast<const unsigned char*>(input) + input_offset);
    const unsigned char* w = static_cast<const unsigned char*>(weights) + weight_offset;
    float* y = reinterpret_cast<float*>(static_cast<unsigned char*>(output) + output_offset);
    // 16-byte loads need 16-byte aligned rows: the input, the weight base and a row stride that is
    // a multiple of 16 bytes (four F32 or eight BF16 columns).
    const bool vector = reinterpret_cast<uintptr_t>(x) % 16u == 0u && reinterpret_cast<uintptr_t>(w) % 16u == 0u &&
                        columns % (dtype == 1u ? 4u : 8u) == 0u;
    hipLaunchKernelGGL(linear_to_f32, dim3(static_cast<uint32_t>(grid)), dim3(ATLAS_DOT_THREADS), 0, nullptr, x, w, columns, rows,
        blocks, dtype, vector, y);
    return static_cast<int32_t>(hipGetLastError());
}

extern "C" int32_t atlas_hip_synchronize_linear_v1(void) {
    return static_cast<int32_t>(hipDeviceSynchronize());
}
