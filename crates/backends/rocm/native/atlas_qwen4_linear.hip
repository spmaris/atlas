#define ATLAS_Q4_NT_WEIGHTS 1
#include "atlas_qwen4_linear_group.h"

#pragma clang fp contract(off)

namespace {
constexpr uint32_t kLinearThreads = 64u;
constexpr uint32_t kLinearWindow = 8u;
constexpr uint64_t kTiledMinRows = 256u;

// One thread per output row, reading its row straight from global memory.
template <uint32_t Dtype>
__global__ void sequential_linear(const float* __restrict__ input, const unsigned char* __restrict__ weights,
                                  uint64_t columns, uint64_t rows, uint32_t bf16, uint32_t vector,
                                  float* __restrict__ output) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    const uint64_t row_bytes = columns * (Dtype == 2u ? 2u : 4u);
    for (uint64_t row = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; row < rows; row += stride) {
        const float sum = atlas_q4_row_dot<Dtype, kLinearWindow>(weights + row * row_bytes, columns, input, vector != 0u);
        output[row] = atlas_q4_round(sum, bf16);
    }
}

template <uint32_t Dtype, uint32_t R, uint32_t H, uint32_t T>
__global__ __launch_bounds__(R* H) void tiled_linear(const float* __restrict__ input,
                                                     const unsigned char* __restrict__ weights, uint64_t columns,
                                                     uint64_t rows, uint32_t bf16, float* __restrict__ output) {
    const Chunk* chunks = reinterpret_cast<const Chunk*>(weights);
    const uint64_t per_row = columns / (Dtype == 2u ? 8u : 4u);
    tiled_rows<Dtype, R, H, T>(
        input, columns, rows, [=](uint64_t row) { return chunks + row * per_row; },
        [=](uint64_t row, float sum) { output[row] = atlas_q4_round(sum, bf16); });
}

// The same rows as `tiled_linear` for several weight tensors that share one input vector, in one launch.
template <uint32_t Dtype, uint32_t R, uint32_t H, uint32_t T>
__global__ __launch_bounds__(R* H) void tiled_linear_group(const float* __restrict__ input, LinearSegments segments,
                                                           uint64_t columns, uint32_t bf16) {
    uint32_t index = 0u;
    for (uint32_t i = 1u; i < segments.count; ++i) {
        if (blockIdx.x >= segments.items[i].first_block) index = i;
    }
    const LinearSegment segment = segments.items[index];
    const Chunk* chunks = reinterpret_cast<const Chunk*>(segment.weights);
    const uint64_t per_row = columns / (Dtype == 2u ? 8u : 4u);
    tiled_rows_from<Dtype, R, H, T>(
        PlainInput{input}, columns, segment.rows, (blockIdx.x - segment.first_block) * R,
        static_cast<uint64_t>(gridDim.x) * R, [=](uint64_t row) { return chunks + row * per_row; },
        [=](uint64_t row, float sum) { segment.output[row] = atlas_q4_round(sum, bf16); });
}

// The activation vector of the shared expert, computed on load: `rounded_glu` of gate and up.
struct GluInput {
    const float* __restrict__ gate;
    const float* __restrict__ up;
    uint32_t bf16;
    __device__ inline float operator()(uint64_t column) const { return glu_value(gate[column], up[column], bf16); }
};

// `rounded_glu` into the input of a BF16 linear whose rounded rows `rounded_gated_add` folds into `base`.
template <uint32_t R, uint32_t H, uint32_t T>
__global__ __launch_bounds__(R* H) void glu_linear_gated_add(
    const float* __restrict__ gate, const float* __restrict__ up, const unsigned char* __restrict__ weights,
    uint64_t columns, uint64_t rows, uint32_t bf16, const float* __restrict__ base, const float* __restrict__ logit,
    float* __restrict__ output) {
    const Chunk* chunks = reinterpret_cast<const Chunk*>(weights);
    const uint64_t per_row = columns / 8u;
    const float gate_value = atlas_q4_round(atlas_q4_sigmoid(logit[0]), bf16);
    tiled_rows_from<2u, R, H, T>(
        GluInput{gate, up, bf16}, columns, rows, static_cast<uint64_t>(blockIdx.x) * R,
        static_cast<uint64_t>(gridDim.x) * R, [=](uint64_t row) { return chunks + row * per_row; },
        [=](uint64_t row, float sum) {
            output[row] = gated_add_value(base[row], gate_value, atlas_q4_round(sum, bf16), bf16);
        });
}

template <uint32_t Dtype>
__global__ __launch_bounds__(kParallelBlock) void parallel_linear_group(FlowGate gate,
                                                                        const float* __restrict__ input,
                                                                        LinearSegments segments, uint64_t columns,
                                                                        uint32_t bf16) {
    atlas_flow_wait(gate);
    parallel_group_rows<Dtype>(input, segments, columns, bf16, blockIdx.x, gridDim.x);
    atlas_flow_done(gate);
}

// `glu_linear_gated_add` in the parallel order: the rounded GLU vector is already in `activation`.
template <uint32_t Dtype>
__global__ __launch_bounds__(kParallelBlock) void parallel_linear_gated_add(
    const float* __restrict__ activation, const unsigned char* __restrict__ weights, const float* __restrict__ scales,
    uint64_t columns, uint64_t rows, uint32_t bf16, uint32_t vector, const float* __restrict__ base,
    const float* __restrict__ logit, float* __restrict__ output) {
    const uint64_t row_bytes = columns * atlas_q4_element(Dtype);
    const float gate_value = atlas_q4_round(atlas_q4_sigmoid(logit[0]), bf16);
    parallel_rows_from<Dtype, kSummationLanes, kParallelBlock, kWindowOf<Dtype>>(
        PlainInput{activation}, columns, rows, static_cast<uint64_t>(blockIdx.x) * kParallelTeams,
        static_cast<uint64_t>(gridDim.x) * kParallelTeams, vector != 0u,
        [=](uint64_t row) { return weights + row * row_bytes; },
        [=](uint64_t row, float sum) {
            const float rounded = atlas_q4_round(atlas_q4_scaled<Dtype>(sum, scales, row), bf16);
            output[row] = gated_add_value(base[row], gate_value, rounded, bf16);
        });
}

// Blocks [0, G) write the rounded GLU vector, the rest wait for all of them and run `parallel_linear_gated_add`.
// Blocks dispatch in id order, so a waiting block only waits for blocks that already run or finished.
__device__ uint32_t glu_chain_done[2];

template <uint32_t Dtype>
__device__ __forceinline__ void parallel_glu_chain_gated_add_body(
    const float* __restrict__ gate, const float* __restrict__ up, float* scratch,
    const unsigned char* __restrict__ weights, const float* __restrict__ scales, uint64_t columns, uint64_t rows,
    uint32_t bf16, uint32_t vector, const float* __restrict__ base, const float* __restrict__ logit,
    float* __restrict__ output, uint32_t glu_blocks, uint32_t row_blocks, uint32_t* fault) {
    if (blockIdx.x < glu_blocks) {
        const uint64_t i = static_cast<uint64_t>(blockIdx.x) * kParallelBlock + threadIdx.x;
        if (i < columns) scratch[i] = glu_value(gate[i], up[i], bf16);
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
        __syncthreads();
        if (threadIdx.x == 0) {
            __threadfence();
            atomicAdd(&glu_chain_done[0], 1u);
        }
        return;
    }
    if (threadIdx.x == 0) atlas_flow_spin(&glu_chain_done[0], glu_blocks, fault, 2u);
    __syncthreads();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    const uint64_t row_bytes = columns * atlas_q4_element(Dtype);
    const float gate_value = atlas_q4_round(atlas_q4_sigmoid(logit[0]), bf16);
    const uint32_t block = blockIdx.x - glu_blocks;
    parallel_rows_from<Dtype, kSummationLanes, kParallelBlock, kWindowOf<Dtype>>(
        PlainInput{static_cast<const float*>(scratch)}, columns, rows, static_cast<uint64_t>(block) * kParallelTeams,
        static_cast<uint64_t>(row_blocks) * kParallelTeams, vector != 0u,
        [=](uint64_t row) { return weights + row * row_bytes; },
        [=](uint64_t row, float sum) {
            const float rounded = atlas_q4_round(atlas_q4_scaled<Dtype>(sum, scales, row), bf16);
            output[row] = gated_add_value(base[row], gate_value, rounded, bf16);
        });
    __syncthreads();
    if (threadIdx.x == 0) {
        const uint32_t before = atomicAdd(&glu_chain_done[1], 1u);
        if (before >= row_blocks) atlas_flow_raise(fault, 4u);
        if (before == row_blocks - 1u) {
            __hip_atomic_store(&glu_chain_done[0], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            __hip_atomic_store(&glu_chain_done[1], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
    }
}

template <uint32_t Dtype>
__global__ __launch_bounds__(kParallelBlock) void parallel_glu_chain_gated_add(
    FlowGate flow, const float* __restrict__ gate, const float* __restrict__ up, float* scratch,
    const unsigned char* __restrict__ weights, const float* __restrict__ scales, uint64_t columns, uint64_t rows,
    uint32_t bf16, uint32_t vector, const float* __restrict__ base, const float* __restrict__ logit,
    float* __restrict__ output, uint32_t glu_blocks, uint32_t row_blocks) {
    atlas_flow_wait(flow);
    parallel_glu_chain_gated_add_body<Dtype>(gate, up, scratch, weights, scales, columns, rows, bf16, vector, base,
                                             logit, output, glu_blocks, row_blocks, flow.fault);
    atlas_flow_done(flow);
}

template <uint32_t Dtype>
int32_t launch_parallel_linear(const float* input, const unsigned char* weights, const float* scales,
                               uint64_t columns, uint64_t rows, uint32_t bf16, uint32_t vector, float* output) {
    return ATLAS_HIP_FLOW((parallel_linear<Dtype, kSummationLanes, kParallelBlock, kWindowOf<Dtype>>),
                            dim3(atlas_q4_grid(rows, kParallelTeams)), dim3(kParallelBlock), 0, nullptr, input,
                            weights, scales, columns, rows, bf16, vector, output);
}

__global__ void rounded_glu(const float* gate, const float* up, uint64_t n, uint32_t bf16, float* output) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
        output[i] = glu_value(gate[i], up[i], bf16);
    }
}

__global__ void rounded_add(FlowGate gate, const float* left, const float* right, uint64_t n, uint32_t bf16,
                            float* output) {
    atlas_flow_wait(gate);
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
        output[i] = atlas_q4_round(__fadd_rn(left[i], right[i]), bf16);
    }
    atlas_flow_done(gate);
}

__global__ void rounded_weighted_accumulate(const float* contribution, float weight, uint64_t n, uint32_t bf16,
                                            float* accumulator) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
        const float scaled = atlas_q4_round(__fmul_rn(contribution[i], weight), bf16);
        accumulator[i] = atlas_q4_round(__fadd_rn(accumulator[i], scaled), bf16);
    }
}

__global__ void rounded_gated_add(const float* base, const float* gated, const float* logit, uint64_t n,
                                  uint32_t bf16, float* output) {
    const float gate = atlas_q4_round(atlas_q4_sigmoid(logit[0]), bf16);
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
        output[i] = gated_add_value(base[i], gate, gated[i], bf16);
    }
}
}  // namespace

extern "C" int32_t atlas_hip_sequential_linear_v1(const void* input, uint64_t input_offset, const void* weights,
                                                  uint64_t weight_offset, const void* scales, uint64_t scales_offset,
                                                  uint64_t columns, uint64_t rows, uint32_t dtype,
                                                  uint32_t bf16_rounding, void* output, uint64_t output_offset,
                                                  uint32_t parallel) {
    const uint64_t element = atlas_q4_element(dtype);
    if (dtype < 1u || dtype > 3u || bf16_rounding > 1u || parallel > 1u || columns == 0u || rows == 0u ||
        rows > UINT64_MAX / columns || !atlas_q4_valid_span(input, input_offset, columns, 4u) ||
        !atlas_q4_valid_span(weights, weight_offset, rows * columns, element) ||
        !atlas_q4_valid_span(output, output_offset, rows, 4u) || !atlas_q4_valid_scales(dtype, scales, scales_offset, rows)) {
        return atlas_q4_invalid();
    }
    const unsigned char* w = atlas_bytes_at(weights, weight_offset);
    const uint32_t vector = atlas_q4_vector_rows(w, columns, element) ? 1u : 0u;
    if (parallel != 0u || dtype == 3u) {
        const float* in = atlas_input_at(input, input_offset);
        float* out = atlas_output_at(output, output_offset);
        if (dtype == 3u) {
            return launch_parallel_linear<3u>(in, w, atlas_input_at(scales, scales_offset), columns, rows,
                                              bf16_rounding, vector, out);
        }
        if (dtype == 2u) return launch_parallel_linear<2u>(in, w, nullptr, columns, rows, bf16_rounding, vector, out);
        return launch_parallel_linear<1u>(in, w, nullptr, columns, rows, bf16_rounding, vector, out);
    }
    // Swept over R x H x T on the 7900 XTX: BF16 rows are fastest as 16 rows per block of 256 threads and 512-column
    // tiles at every row count measured (1 to 248320). F32 keeps 32 x 4 x 128 and, with a single block's serial
    // chain unable to gain from tiling, the plain kernel for up to kTiledMinRows rows.
    if (vector != 0u && (dtype == 2u || rows > kTiledMinRows)) {
        const float* in = atlas_input_at(input, input_offset);
        float* out = atlas_output_at(output, output_offset);
#define ATLAS_TILED(DT, R, H, T)                                                                                  \
    return ATLAS_HIP_LAUNCH((tiled_linear<DT, R, H, T>), dim3(atlas_q4_grid(rows, R)), dim3(R* H), 0, nullptr, in, \
                            w, columns, rows, bf16_rounding, out)
        if (dtype == 2u) {
            ATLAS_TILED(2u, 16, 16, 512);
        }
        ATLAS_TILED(1u, 32, 4, 128);
#undef ATLAS_TILED
    }
    const dim3 grid(atlas_q4_grid(rows, kLinearThreads));
    if (dtype == 2u) {
        return ATLAS_HIP_LAUNCH(sequential_linear<2u>, grid, dim3(kLinearThreads), 0, nullptr,
                                atlas_input_at(input, input_offset), w, columns, rows, bf16_rounding, vector,
                                atlas_output_at(output, output_offset));
    }
    return ATLAS_HIP_LAUNCH(sequential_linear<1u>, grid, dim3(kLinearThreads), 0, nullptr,
                            atlas_input_at(input, input_offset), w, columns, rows, bf16_rounding, vector,
                            atlas_output_at(output, output_offset));
}

extern "C" int32_t atlas_hip_rounded_glu_v1(const void* gate, uint64_t gate_offset, const void* up,
                                            uint64_t up_offset, uint64_t features, uint32_t bf16_rounding,
                                            void* output, uint64_t output_offset) {
    if (bf16_rounding > 1u || !atlas_q4_valid_span(gate, gate_offset, features, 4u) ||
        !atlas_q4_valid_span(up, up_offset, features, 4u) ||
        !atlas_q4_valid_span(output, output_offset, features, 4u)) {
        return atlas_q4_invalid();
    }
    return ATLAS_HIP_LAUNCH(rounded_glu, dim3(atlas_q4_grid(features, atlas_q4_threads)), dim3(atlas_q4_threads), 0,
                            nullptr, atlas_input_at(gate, gate_offset), atlas_input_at(up, up_offset), features,
                            bf16_rounding, atlas_output_at(output, output_offset));
}

extern "C" int32_t atlas_hip_rounded_add_v1(const void* left, uint64_t left_offset, const void* right,
                                            uint64_t right_offset, uint64_t features, uint32_t bf16_rounding,
                                            void* output, uint64_t output_offset) {
    if (bf16_rounding > 1u || !atlas_q4_valid_span(left, left_offset, features, 4u) ||
        !atlas_q4_valid_span(right, right_offset, features, 4u) ||
        !atlas_q4_valid_span(output, output_offset, features, 4u)) {
        return atlas_q4_invalid();
    }
    return ATLAS_HIP_FLOW(rounded_add, dim3(atlas_q4_grid(features, atlas_q4_threads)), dim3(atlas_q4_threads), 0,
                            nullptr, atlas_input_at(left, left_offset), atlas_input_at(right, right_offset), features,
                            bf16_rounding, atlas_output_at(output, output_offset));
}

extern "C" int32_t atlas_hip_rounded_weighted_accumulate_v1(const void* contribution, uint64_t contribution_offset,
                                                            float weight, uint64_t features, uint32_t bf16_rounding,
                                                            void* accumulator, uint64_t accumulator_offset) {
    if (bf16_rounding > 1u || !std::isfinite(weight) ||
        !atlas_q4_valid_span(contribution, contribution_offset, features, 4u) ||
        !atlas_q4_valid_span(accumulator, accumulator_offset, features, 4u)) {
        return atlas_q4_invalid();
    }
    return ATLAS_HIP_LAUNCH(rounded_weighted_accumulate, dim3(atlas_q4_grid(features, atlas_q4_threads)),
                            dim3(atlas_q4_threads), 0, nullptr, atlas_input_at(contribution, contribution_offset),
                            weight, features, bf16_rounding, atlas_output_at(accumulator, accumulator_offset));
}

extern "C" int32_t atlas_hip_rounded_gated_add_v1(const void* base, uint64_t base_offset, const void* gated,
                                                  uint64_t gated_offset, const void* logit, uint64_t logit_offset,
                                                  uint64_t features, uint32_t bf16_rounding, void* output,
                                                  uint64_t output_offset) {
    if (bf16_rounding > 1u || !atlas_q4_valid_span(base, base_offset, features, 4u) ||
        !atlas_q4_valid_span(gated, gated_offset, features, 4u) || !atlas_q4_valid_span(logit, logit_offset, 1u, 4u) ||
        !atlas_q4_valid_span(output, output_offset, features, 4u)) {
        return atlas_q4_invalid();
    }
    return ATLAS_HIP_LAUNCH(rounded_gated_add, dim3(atlas_q4_grid(features, atlas_q4_threads)),
                            dim3(atlas_q4_threads), 0, nullptr, atlas_input_at(base, base_offset),
                            atlas_input_at(gated, gated_offset), atlas_input_at(logit, logit_offset), features,
                            bf16_rounding, atlas_output_at(output, output_offset));
}

extern "C" int32_t atlas_hip_sequential_linear_group_v1(const void* input, uint64_t input_offset,
                                                        const AtlasHipLinearSegmentV1* segments, uint32_t count,
                                                        uint64_t columns, uint32_t dtype, uint32_t bf16_rounding,
                                                        uint32_t parallel) {
    if (dtype < 1u || dtype > 3u || bf16_rounding > 1u || parallel > 1u || columns == 0u || segments == nullptr ||
        count == 0u || count > kMaxSegments || !atlas_q4_valid_span(input, input_offset, columns, 4u)) {
        return atlas_q4_invalid();
    }
    if (dtype == 3u) parallel = 1u;
    LinearGroupPlan plan;
    if (!plan_linear_group(segments, count, columns, dtype, parallel, plan)) return atlas_q4_invalid();
    const LinearSegments& table = plan.table;
    const uint64_t blocks = plan.blocks;
    if (!plan.vector || blocks > atlas_max_grid) {
        // F32 weights or a row that is not 16-byte aligned: one launch per segment, as the ungrouped calls would.
        for (uint32_t i = 0; i < count; ++i) {
            const AtlasHipLinearSegmentV1& s = segments[i];
            const int32_t status = atlas_hip_sequential_linear_v1(
                input, input_offset, s.weights, s.weights_offset, s.scales, s.scales_offset, columns, s.rows, dtype,
                bf16_rounding, s.output, s.output_offset, parallel);
            if (status != 0) return status;
        }
        return 0;
    }
    if (parallel != 0u) {
        const float* in = atlas_input_at(input, input_offset);
        const dim3 grid(static_cast<uint32_t>(blocks));
        if (dtype == 3u) {
            return ATLAS_HIP_FLOW(parallel_linear_group<3u>, grid, dim3(kParallelBlock), 0, nullptr, in, table,
                                    columns, bf16_rounding);
        }
        if (dtype == 2u) {
            return ATLAS_HIP_FLOW(parallel_linear_group<2u>, grid, dim3(kParallelBlock), 0, nullptr, in, table,
                                    columns, bf16_rounding);
        }
        return ATLAS_HIP_FLOW(parallel_linear_group<1u>, grid, dim3(kParallelBlock), 0, nullptr, in, table, columns,
                                bf16_rounding);
    }
    return ATLAS_HIP_LAUNCH((tiled_linear_group<2u, 16, 16, 512>), dim3(static_cast<uint32_t>(blocks)), dim3(256), 0,
                            nullptr, atlas_input_at(input, input_offset), table, columns, bf16_rounding);
}

extern "C" int32_t atlas_hip_glu_linear_gated_add_v1(const void* gate, uint64_t gate_offset, const void* up,
                                                     uint64_t up_offset, const void* weights, uint64_t weight_offset,
                                                     const void* scales, uint64_t scales_offset,
                                                     uint64_t columns, uint64_t rows, uint32_t dtype,
                                                     uint32_t bf16_rounding, const void* base, uint64_t base_offset,
                                                     const void* logit, uint64_t logit_offset, void* output,
                                                     uint64_t output_offset, void* scratch, uint64_t scratch_bytes,
                                                     uint32_t parallel) {
    const uint64_t element = atlas_q4_element(dtype);
    if (dtype < 1u || dtype > 3u || bf16_rounding > 1u || parallel > 1u || columns == 0u || rows == 0u ||
        !atlas_q4_valid_scales(dtype, scales, scales_offset, rows) ||
        rows > UINT64_MAX / columns || columns > UINT64_MAX / 4u - rows || scratch_bytes < (columns + rows) * 4u ||
        !atlas_q4_valid_span(gate, gate_offset, columns, 4u) || !atlas_q4_valid_span(up, up_offset, columns, 4u) ||
        !atlas_q4_valid_span(weights, weight_offset, rows * columns, element) ||
        !atlas_q4_valid_span(base, base_offset, rows, 4u) || !atlas_q4_valid_span(logit, logit_offset, 1u, 4u) ||
        !atlas_q4_valid_span(output, output_offset, rows, 4u) || !atlas_q4_valid_span(scratch, 0u, columns + rows, 4u)) {
        return atlas_q4_invalid();
    }
    const unsigned char* w = atlas_bytes_at(weights, weight_offset);
    if (parallel != 0u || dtype == 3u) {
        // The activation vector goes through the scratch once, so every row team reads it plainly.
        const uint32_t vector = atlas_q4_vector_rows(w, columns, element) ? 1u : 0u;
        const dim3 grid(atlas_q4_grid(rows, kParallelTeams));
        const float* act = static_cast<const float*>(scratch);
        const float* b = atlas_input_at(base, base_offset);
        const float* l = atlas_input_at(logit, logit_offset);
        float* out = atlas_output_at(output, output_offset);
        const uint64_t glu_blocks = (columns + kParallelBlock - 1u) / kParallelBlock;
        if (glu_blocks + grid.x <= atlas_max_grid) {
            const float* g = atlas_input_at(gate, gate_offset);
            const float* u = atlas_input_at(up, up_offset);
            float* sc = static_cast<float*>(scratch);
            const dim3 chain(static_cast<uint32_t>(glu_blocks) + grid.x);
#define ATLAS_CHAIN(DT, S)                                                                                         \
    return ATLAS_HIP_FLOW(parallel_glu_chain_gated_add<DT>, chain, dim3(kParallelBlock), 0, nullptr, g, u, sc, w, \
                            S, columns, rows, bf16_rounding, vector, b, l, out, static_cast<uint32_t>(glu_blocks),  \
                            grid.x)
            if (dtype == 3u) {
                ATLAS_CHAIN(3u, atlas_input_at(scales, scales_offset));
            }
            if (dtype == 2u) {
                ATLAS_CHAIN(2u, nullptr);
            }
            ATLAS_CHAIN(1u, nullptr);
#undef ATLAS_CHAIN
        }
        const int32_t glu = atlas_hip_rounded_glu_v1(gate, gate_offset, up, up_offset, columns, bf16_rounding, scratch,
                                                     0u);
        if (glu != 0) return glu;
#define ATLAS_GATED(DT, S)                                                                                       \
    return ATLAS_HIP_LAUNCH(parallel_linear_gated_add<DT>, grid, dim3(kParallelBlock), 0, nullptr, act, w, S, columns, \
                            rows, bf16_rounding, vector, b, l, out)
        if (dtype == 3u) {
            ATLAS_GATED(3u, atlas_input_at(scales, scales_offset));
        }
        if (dtype == 2u) {
            ATLAS_GATED(2u, nullptr);
        }
        ATLAS_GATED(1u, nullptr);
#undef ATLAS_GATED
    }
    if (dtype == 2u && atlas_q4_vector_rows(w, columns, element)) {
        return ATLAS_HIP_LAUNCH((glu_linear_gated_add<16, 16, 512>), dim3(atlas_q4_grid(rows, 16)), dim3(256), 0,
                                nullptr, atlas_input_at(gate, gate_offset), atlas_input_at(up, up_offset), w, columns,
                                rows, bf16_rounding, atlas_input_at(base, base_offset),
                                atlas_input_at(logit, logit_offset), atlas_output_at(output, output_offset));
    }
    // F32 weights or an unaligned row: the three ungrouped steps through the scratch.
    int32_t status = atlas_hip_rounded_glu_v1(gate, gate_offset, up, up_offset, columns, bf16_rounding, scratch, 0u);
    if (status != 0) return status;
    status = atlas_hip_sequential_linear_v1(scratch, 0u, weights, weight_offset, nullptr, 0u, columns, rows, dtype,
                                            bf16_rounding, scratch, columns * 4u, 0u);
    if (status != 0) return status;
    return atlas_hip_rounded_gated_add_v1(base, base_offset, scratch, columns * 4u, logit, logit_offset, rows,
                                          bf16_rounding, output, output_offset);
}
