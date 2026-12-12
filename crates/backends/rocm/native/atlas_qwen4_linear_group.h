#ifndef ATLAS_QWEN4_LINEAR_GROUP_H
#define ATLAS_QWEN4_LINEAR_GROUP_H

#include "atlas_hip_bridge.h"
#include "atlas_qwen4_common.h"
#include "atlas_qwen4_parallel.h"

#pragma clang fp contract(off)

namespace {
constexpr uint32_t kMaxSegments = 8u;

// One output tensor of a grouped linear: `rows` rows of the weights at `weights` into `output`, owning the
// blocks first_block, first_block + 1, ... of the grid.
struct LinearSegment {
    const unsigned char* weights;
    const float* scales;
    float* output;
    uint64_t rows;
    uint64_t first_block;
};

struct LinearSegments {
    LinearSegment items[kMaxSegments];
    uint32_t count;
};

// The parallel-order counterpart of `tiled_linear_group`: the same segment table, `kParallelTeams` rows per block.
constexpr uint32_t kParallelTeams = kParallelBlock / kSummationLanes;

// The rows of block `block` of a grid of `grid` blocks of a parallel grouped linear.
template <uint32_t Dtype>
__device__ inline void parallel_group_rows(const float* __restrict__ input, const LinearSegments& segments,
                                           uint64_t columns, uint32_t bf16, uint32_t block, uint32_t grid) {
    uint32_t index = 0u;
    for (uint32_t i = 1u; i < segments.count; ++i) {
        if (block >= segments.items[i].first_block) index = i;
    }
    const LinearSegment segment = segments.items[index];
    const uint64_t row_bytes = columns * atlas_q4_element(Dtype);
    parallel_rows_from<Dtype, kSummationLanes, kParallelBlock, kWindowOf<Dtype>>(
        PlainInput{input}, columns, segment.rows, (block - segment.first_block) * kParallelTeams,
        static_cast<uint64_t>(grid) * kParallelTeams, true,
        [=](uint64_t row) { return segment.weights + row * row_bytes; },
        [=](uint64_t row, float sum) {
            segment.output[row] = atlas_q4_round(atlas_q4_scaled<Dtype>(sum, segment.scales, row), bf16);
        });
}

// The segment table of a grouped linear and the grid it needs; `vector` is whether every row of every segment
// can be read as 16-byte chunks. False when a segment is invalid.
struct LinearGroupPlan {
    LinearSegments table;
    uint64_t blocks;
    bool vector;
};

bool plan_linear_group(const AtlasHipLinearSegmentV1* segments, uint32_t count, uint64_t columns, uint32_t dtype,
                       uint32_t parallel, LinearGroupPlan& plan) {
    const uint64_t element = atlas_q4_element(dtype);
    plan = {};
    plan.table.count = count;
    plan.vector = parallel != 0u || dtype == 2u;
    const uint64_t rows_per_block = parallel != 0u ? kParallelTeams : 16u;
    for (uint32_t i = 0; i < count; ++i) {
        const AtlasHipLinearSegmentV1& s = segments[i];
        if (s.rows == 0u || s.rows > UINT64_MAX / columns ||
            !atlas_q4_valid_span(s.weights, s.weights_offset, s.rows * columns, element) ||
            !atlas_q4_valid_span(s.output, s.output_offset, s.rows, 4u) ||
            !atlas_q4_valid_scales(dtype, s.scales, s.scales_offset, s.rows)) {
            return false;
        }
        const unsigned char* w = atlas_bytes_at(s.weights, s.weights_offset);
        plan.vector = plan.vector && atlas_q4_vector_rows(w, columns, element);
        const float* scales = dtype == 3u ? atlas_input_at(s.scales, s.scales_offset) : nullptr;
        plan.table.items[i] = {w, scales, atlas_output_at(s.output, s.output_offset), s.rows, plan.blocks};
        plan.blocks += atlas_ceil_div(s.rows, rows_per_block);
    }
    return true;
}
}  // namespace

#endif
