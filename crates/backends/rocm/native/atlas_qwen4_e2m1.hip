#include "atlas_hip_bridge.h"
#include "atlas_qwen4_e2m1.h"

#pragma clang fp contract(off)

// Single product of the definition in atlas_qwen4_e2m1.h. Vector means the code row is 8-byte aligned,
// so a block's eight code bytes are one load.
namespace {
template <bool Vector>
__global__ __launch_bounds__(kThreads) void block_scaled_e2m1_linear(
    const float* __restrict__ input, const unsigned char* __restrict__ codes,
    const unsigned char* __restrict__ scales, const float* __restrict__ tensor_scale, uint64_t columns,
    uint64_t rows, uint32_t bf16, uint32_t vector_input, float* __restrict__ output) {
    const uint32_t lane = threadIdx.x % kLanes;
    const uint64_t row = static_cast<uint64_t>(blockIdx.x) * (kThreads / kLanes) + threadIdx.x / kLanes;
    const bool row_ok = row < rows;
    const uint64_t blocks = columns / kBlock;
    const unsigned char* row_codes = codes + (row_ok ? row : 0u) * (columns / 2u);
    const unsigned char* row_scales = scales + (row_ok ? row : 0u) * blocks;
    const float ts = tensor_scale[0];
    const float acc = e2m1_row_sum(row_ok ? e2m1_lane_partial(input, row_codes, row_scales, ts, blocks, lane, Vector,
                                                              vector_input != 0u)
                                          : 0.0f);
    if (lane == 0u && row_ok) output[row] = atlas_q4_round(acc, bf16);
}

template <bool Vector>
int32_t launch(const float* x, const unsigned char* c, const unsigned char* s, const float* ts, uint64_t columns,
               uint64_t rows, uint32_t bf16, float* y) {
    const uint32_t vector_input = reinterpret_cast<uintptr_t>(x) % 16u == 0u ? 1u : 0u;
    return ATLAS_HIP_LAUNCH(block_scaled_e2m1_linear<Vector>,
                            dim3(static_cast<uint32_t>(atlas_ceil_div(rows, kThreads / kLanes))), dim3(kThreads), 0,
                            nullptr, x, c, s, ts, columns, rows, bf16, vector_input, y);
}
}  // namespace

extern "C" int32_t atlas_hip_block_scaled_e2m1_linear_v1(const void* input, uint64_t input_offset, const void* codes,
                                                         uint64_t codes_offset, const void* scales,
                                                         uint64_t scales_offset, const void* tensor_scale,
                                                         uint64_t tensor_scale_offset, uint64_t columns,
                                                         uint64_t rows, uint32_t bf16_rounding, void* output,
                                                         uint64_t output_offset) {
    if (bf16_rounding > 1u || columns == 0u || rows == 0u || columns % kBlock != 0u ||
        rows > UINT64_MAX / columns || !atlas_q4_valid_span(input, input_offset, columns, 4u) ||
        !atlas_q4_valid_span(codes, codes_offset, rows * (columns / 2u), 1u) ||
        !atlas_q4_valid_span(scales, scales_offset, rows * (columns / kBlock), 1u) ||
        !atlas_q4_valid_span(tensor_scale, tensor_scale_offset, 1u, 4u) ||
        !atlas_q4_valid_span(output, output_offset, rows, 4u)) {
        return atlas_q4_invalid();
    }
    const unsigned char* c = atlas_bytes_at(codes, codes_offset);
    const uint64_t groups = atlas_ceil_div(rows, kThreads / kLanes);
    if (groups > UINT32_MAX) return atlas_q4_invalid();
    const auto run = reinterpret_cast<uintptr_t>(c) % 8u == 0u ? launch<true> : launch<false>;
    return run(atlas_input_at(input, input_offset), c, atlas_bytes_at(scales, scales_offset),
               atlas_input_at(tensor_scale, tensor_scale_offset), columns, rows, bf16_rounding,
               atlas_output_at(output, output_offset));
}
