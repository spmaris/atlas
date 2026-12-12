#include "atlas_qwen4_linear_group.h"
#include "atlas_qwen4_route.h"

#pragma clang fp contract(off)

// A parallel-order grouped linear with the routing of one token as one more block of the same launch: block 0
// runs `route_block` over the logits, every other block runs the group's rows as `parallel_linear_group` does.
namespace {
template <uint32_t Dtype>
__device__ __forceinline__ void parallel_linear_group_routed_body(
    const float* __restrict__ input, LinearSegments segments, uint64_t columns, uint32_t bf16,
    const float* __restrict__ logits, uint32_t candidates, uint32_t top_k, uint32_t* __restrict__ ids,
    float* __restrict__ weights) {
    if (blockIdx.x == 0u) {
        __shared__ RouteShared route;
        route_block<kParallelBlock>(logits, candidates, top_k, route);
        if (threadIdx.x < top_k) {
            ids[threadIdx.x] = route.id[threadIdx.x];
            weights[threadIdx.x] = route.weight[threadIdx.x];
        }
        return;
    }
    parallel_group_rows<Dtype>(input, segments, columns, bf16, blockIdx.x - 1u, gridDim.x - 1u);
}

template <uint32_t Dtype>
__global__ __launch_bounds__(kParallelBlock) void parallel_linear_group_routed(
    FlowGate gate, const float* __restrict__ input, LinearSegments segments, uint64_t columns, uint32_t bf16,
    const float* __restrict__ logits, uint32_t candidates, uint32_t top_k, uint32_t* __restrict__ ids,
    float* __restrict__ weights) {
    atlas_flow_wait(gate);
    parallel_linear_group_routed_body<Dtype>(input, segments, columns, bf16, logits, candidates, top_k, ids, weights);
    atlas_flow_done(gate);
}

// Counts the finished blocks of the group part that holds the router; the routing block zeroes it for the next launch.
__device__ uint32_t mixed_group_done;

// A grouped linear of two dtype parts as one launch: blocks [0, blocks_a) run part A, then (when routed) one
// routing block that waits for all of A, then part B. Blocks dispatch in id order, so the waiter only waits for
// blocks that already run or finished.
template <uint32_t DtypeA, uint32_t DtypeB>
__device__ __forceinline__ void parallel_linear_group_mixed_body(
    const float* __restrict__ input, LinearSegments a, uint32_t blocks_a, LinearSegments b, uint32_t blocks_b,
    uint64_t columns, uint32_t bf16, const float* __restrict__ logits, uint32_t candidates, uint32_t top_k,
    uint32_t* __restrict__ ids, float* __restrict__ weights, uint32_t* fault) {
    const uint32_t routed = logits != nullptr ? 1u : 0u;
    if (blockIdx.x < blocks_a) {
        parallel_group_rows<DtypeA>(input, a, columns, bf16, blockIdx.x, blocks_a);
        if (routed != 0u) {
            __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
            __syncthreads();
            if (threadIdx.x == 0) {
                __threadfence();
                atomicAdd(&mixed_group_done, 1u);
            }
        }
        return;
    }
    if (routed != 0u && blockIdx.x == blocks_a) {
        if (threadIdx.x == 0) atlas_flow_spin(&mixed_group_done, blocks_a, fault, 2u);
        __syncthreads();
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
        __shared__ RouteShared route;
        route_block<kParallelBlock>(logits, candidates, top_k, route);
        if (threadIdx.x < top_k) {
            ids[threadIdx.x] = route.id[threadIdx.x];
            weights[threadIdx.x] = route.weight[threadIdx.x];
        }
        if (threadIdx.x == 0) {
            __hip_atomic_store(&mixed_group_done, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
        return;
    }
    parallel_group_rows<DtypeB>(input, b, columns, bf16, blockIdx.x - blocks_a - routed, blocks_b);
}

template <uint32_t DtypeA, uint32_t DtypeB>
__global__ __launch_bounds__(kParallelBlock) void parallel_linear_group_mixed(
    FlowGate gate, const float* __restrict__ input, LinearSegments a, uint32_t blocks_a, LinearSegments b,
    uint32_t blocks_b, uint64_t columns, uint32_t bf16, const float* __restrict__ logits, uint32_t candidates,
    uint32_t top_k, uint32_t* __restrict__ ids, float* __restrict__ weights) {
    atlas_flow_wait(gate);
    parallel_linear_group_mixed_body<DtypeA, DtypeB>(input, a, blocks_a, b, blocks_b, columns, bf16, logits,
                                                     candidates, top_k, ids, weights, gate.fault);
    atlas_flow_done(gate);
}
}  // namespace

extern "C" int32_t atlas_hip_linear_group_routed_v1(const void* input, uint64_t input_offset,
                                                    const AtlasHipLinearSegmentV1* segments, uint32_t count,
                                                    uint64_t columns, uint32_t dtype, uint32_t bf16_rounding,
                                                    uint32_t parallel, const void* logits, uint64_t logits_offset,
                                                    uint32_t candidates, uint32_t top_k, void* selection,
                                                    uint64_t selection_offset) {
    if (dtype < 1u || dtype > 3u || bf16_rounding > 1u || parallel > 1u || columns == 0u || segments == nullptr ||
        count == 0u || count > kMaxSegments || !atlas_q4_valid_span(input, input_offset, columns, 4u) ||
        top_k == 0u || top_k > kExpertsMax || candidates < top_k || candidates > kCandidatesMax ||
        !atlas_q4_valid_span(logits, logits_offset, candidates, 4u) ||
        !atlas_q4_valid_span(selection, selection_offset, 2u * static_cast<uint64_t>(top_k), 4u)) {
        return atlas_q4_invalid();
    }
    if (dtype == 3u) parallel = 1u;
    if (parallel == 0u) return kNotApplicable;
    LinearGroupPlan plan;
    if (!plan_linear_group(segments, count, columns, dtype, parallel, plan)) return atlas_q4_invalid();
    const float* l = atlas_input_at(logits, logits_offset);
    uint32_t* ids = reinterpret_cast<uint32_t*>(atlas_output_at(selection, selection_offset));
    float* weights = atlas_output_at(selection, selection_offset) + top_k;
    if (!plan.vector || plan.blocks + 1u > atlas_max_grid) {
        // The group runs as its fallback launches, after a launch of its own for the routing.
        const int32_t routed =
            ATLAS_HIP_LAUNCH(route_one, dim3(1u), dim3(kRouteThreads), 0, nullptr, l, candidates, top_k, ids, weights);
        if (routed != 0) return routed;
        return atlas_hip_sequential_linear_group_v1(input, input_offset, segments, count, columns, dtype,
                                                    bf16_rounding, parallel);
    }
    const float* in = atlas_input_at(input, input_offset);
    const dim3 grid(static_cast<uint32_t>(plan.blocks + 1u));
#define ATLAS_ROUTED_GROUP(DT)                                                                                    \
    return ATLAS_HIP_FLOW(parallel_linear_group_routed<DT>, grid, dim3(kParallelBlock), 0, nullptr, in,        \
                            plan.table, columns, bf16_rounding, l, candidates, top_k, ids, weights)
    if (dtype == 3u) {
        ATLAS_ROUTED_GROUP(3u);
    }
    if (dtype == 2u) {
        ATLAS_ROUTED_GROUP(2u);
    }
    ATLAS_ROUTED_GROUP(1u);
#undef ATLAS_ROUTED_GROUP
}

// The grouped linear of two dtype parts, with an optional routing, as one launch. Returns -1 without launching
// unless both parts run the parallel order with 16-byte rows, the grid fits and the dtypes differ.
extern "C" int32_t atlas_hip_linear_group_mixed_v1(
    const void* input, uint64_t input_offset, const AtlasHipLinearSegmentV1* segments_a, uint32_t count_a,
    uint32_t dtype_a, const AtlasHipLinearSegmentV1* segments_b, uint32_t count_b, uint32_t dtype_b,
    uint64_t columns, uint32_t bf16_rounding, uint32_t parallel, const void* logits, uint64_t logits_offset,
    uint32_t candidates, uint32_t top_k, void* selection, uint64_t selection_offset) {
    const bool routed = logits != nullptr;
    if (dtype_a < 1u || dtype_a > 3u || dtype_b < 1u || dtype_b > 3u || bf16_rounding > 1u || parallel > 1u ||
        columns == 0u || segments_a == nullptr || segments_b == nullptr || count_a == 0u || count_a > kMaxSegments ||
        count_b == 0u || count_b > kMaxSegments || !atlas_q4_valid_span(input, input_offset, columns, 4u) ||
        (routed && (top_k == 0u || top_k > kExpertsMax || candidates < top_k || candidates > kCandidatesMax ||
                    !atlas_q4_valid_span(logits, logits_offset, candidates, 4u) ||
                    !atlas_q4_valid_span(selection, selection_offset, 2u * static_cast<uint64_t>(top_k), 4u)))) {
        return atlas_q4_invalid();
    }
    // The dtypes differ, so at least one part is not dtype 3 and needs the parallel order.
    if (dtype_a == dtype_b || parallel == 0u) return kNotApplicable;
    LinearGroupPlan plan_a;
    LinearGroupPlan plan_b;
    if (!plan_linear_group(segments_a, count_a, columns, dtype_a, 1u, plan_a) ||
        !plan_linear_group(segments_b, count_b, columns, dtype_b, 1u, plan_b)) {
        return atlas_q4_invalid();
    }
    const uint64_t route_blocks = routed ? 1u : 0u;
    if (!plan_a.vector || !plan_b.vector || plan_a.blocks + route_blocks + plan_b.blocks > atlas_max_grid) {
        return kNotApplicable;
    }
    const float* in = atlas_input_at(input, input_offset);
    const float* l = routed ? atlas_input_at(logits, logits_offset) : nullptr;
    uint32_t* ids = routed ? reinterpret_cast<uint32_t*>(atlas_output_at(selection, selection_offset)) : nullptr;
    float* weights = routed ? atlas_output_at(selection, selection_offset) + top_k : nullptr;
    const dim3 grid(static_cast<uint32_t>(plan_a.blocks + route_blocks + plan_b.blocks));
#define ATLAS_MIXED_GROUP(A, B)                                                                                    \
    if (dtype_a == A && dtype_b == B) {                                                                            \
        auto kernel = parallel_linear_group_mixed<A, B>;                                                           \
        return ATLAS_HIP_FLOW(kernel, grid, dim3(kParallelBlock), 0, nullptr, in,         \
                            plan_a.table, static_cast<uint32_t>(plan_a.blocks), plan_b.table,                      \
                            static_cast<uint32_t>(plan_b.blocks), columns, bf16_rounding, l, candidates, top_k,   \
                            ids, weights);                                                                          \
    }
    ATLAS_MIXED_GROUP(2u, 3u)
    ATLAS_MIXED_GROUP(3u, 2u)
    ATLAS_MIXED_GROUP(1u, 3u)
    ATLAS_MIXED_GROUP(3u, 1u)
    ATLAS_MIXED_GROUP(1u, 2u)
    ATLAS_MIXED_GROUP(2u, 1u)
#undef ATLAS_MIXED_GROUP
    return kNotApplicable;
}
