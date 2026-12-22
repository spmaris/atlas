#define ATLAS_Q4_NT_WEIGHTS 1
#include "atlas_qwen4_route.h"

#pragma clang fp contract(off)

// The routed experts of one token with the selection made on the device: the gate-up blocks each route
// the token's logits (`route_block`), then run `packed_experts_gate_up_wide` for their slot's expert read
// from a device table; the down launch reads the ids and weights block (0, 0) left in global memory.
// Arithmetic is the single-row wide kernels' of atlas_qwen4_experts.hip, bit for bit.
namespace {
static_assert(kRouteThreads == kWideThreads, "the gate-up blocks route with their own threads");

template <uint32_t Bpt>
__device__ __forceinline__ void packed_experts_gate_up_routed_body(
    const float* __restrict__ input, const uint32_t* __restrict__ ids, const ExpertPointers* __restrict__ experts,
    uint64_t hidden, uint64_t intermediate, uint32_t bf16, uint32_t scale_words, uint32_t vector_input,
    float* __restrict__ activation) {
    extern __shared__ __attribute__((aligned(16))) float shared[];
    const uint32_t slot = blockIdx.y;
    const ExpertPointers x = experts[ids[slot]];
    gate_up_any_body<Bpt>(shared, input, x.gate_up_codes, x.gate_up_scales, x.gate_up_tensor_scale, hidden,
                           intermediate, bf16, scale_words, vector_input,
                           activation + static_cast<uint64_t>(slot) * intermediate);
}

template <uint32_t Bpt>
__global__ __launch_bounds__(kWideThreads) void packed_experts_gate_up_routed(
    FlowGate gate, const float* __restrict__ input, const uint32_t* __restrict__ ids,
    const ExpertPointers* __restrict__ experts, uint64_t hidden, uint64_t intermediate, uint32_t bf16,
    uint32_t scale_words, uint32_t vector_input, float* __restrict__ activation) {
    atlas_flow_wait(gate);
    packed_experts_gate_up_routed_body<Bpt>(input, ids, experts, hidden, intermediate, bf16, scale_words,
                                            vector_input, activation);
    atlas_flow_done(gate);
}

template <uint32_t Bpt>
__device__ __forceinline__ void packed_experts_down_routed_body(
    const float* __restrict__ activation, const ExpertPointers* __restrict__ experts,
    const uint32_t* __restrict__ ids, const float* __restrict__ weights, uint32_t top_k, uint64_t hidden,
    uint64_t intermediate, uint32_t bf16, uint32_t scale_words, uint32_t vector_input, float* __restrict__ output) {
    extern __shared__ __attribute__((aligned(16))) float shared[];
    const uint32_t expert = __builtin_amdgcn_readfirstlane(threadIdx.x / 32u);
    const ExpertPointers x = experts[ids[expert]];
    down_wide_body<Bpt>(shared, activation, x.down_codes, x.down_scales, x.down_tensor_scale, weights[expert], top_k,
                        hidden, intermediate, bf16, scale_words, vector_input, output);
}

template <uint32_t Bpt>
__global__ __launch_bounds__(512) void packed_experts_down_routed(
    FlowGate gate, const float* __restrict__ activation, const ExpertPointers* __restrict__ experts,
    const uint32_t* __restrict__ ids, const float* __restrict__ weights, uint32_t top_k, uint64_t hidden,
    uint64_t intermediate, uint32_t bf16, uint32_t scale_words, uint32_t vector_input, float* __restrict__ output) {
    atlas_flow_wait(gate);
    packed_experts_down_routed_body<Bpt>(activation, experts, ids, weights, top_k, hidden, intermediate, bf16,
                                         scale_words, vector_input, output);
    atlas_flow_done(gate);
}

template <uint32_t Bpt>
int32_t launch_gate_up_routed(const float* input, const float* logits, uint32_t candidates, uint32_t top_k,
                              const ExpertPointers* experts, uint64_t hidden, uint64_t intermediate, uint32_t bf16,
                              uint32_t scale_words, float* activation, uint32_t* ids, float* weights,
                              bool selected) {
    const uint32_t vector_input = reinterpret_cast<uintptr_t>(input) % 16u == 0u ? 1u : 0u;
    if (!selected) {
        const int32_t routed = ATLAS_HIP_LAUNCH(route_one, dim3(1u), dim3(kRouteThreads), 0, nullptr, logits,
                                                candidates, top_k, ids, weights);
        if (routed != 0) return routed;
    }
    return ATLAS_HIP_FLOW(packed_experts_gate_up_routed<Bpt>,
                            dim3(static_cast<uint32_t>(atlas_ceil_div(intermediate, gate_up_pairs<Bpt, true>())), top_k),
                            dim3(kWideThreads), gate_up_shared<Bpt>(), nullptr, input, ids, experts, hidden,
                            intermediate, bf16, scale_words, vector_input, activation);
}

template <uint32_t Bpt>
int32_t launch_down_routed(const float* activation, const ExpertPointers* experts, const uint32_t* ids,
                           const float* weights, uint32_t top_k, uint64_t hidden, uint64_t intermediate,
                           uint32_t bf16, uint32_t scale_words, float* output) {
    const uint32_t vector_input = reinterpret_cast<uintptr_t>(activation) % 16u == 0u ? 1u : 0u;
    return ATLAS_HIP_FLOW(packed_experts_down_routed<Bpt>,
                            dim3(static_cast<uint32_t>(atlas_ceil_div(hidden, kDownRows))), dim3(32u * top_k),
                            down_shared<Bpt>(top_k), nullptr, activation, experts, ids, weights, top_k, hidden,
                            intermediate, bf16, scale_words, vector_input, output);
}
}  // namespace

// `flags` is the table's from `atlas_hip_qwen4_expert_table_v1`. `selected` 1 means `selection` already holds
// the token's ids and weights, so nothing is routed and `logits` is not read. Returns -1 without launching when
// the wide kernels cannot run: the table is not usable, a column count has no wide shape, or LDS is too small.
extern "C" int32_t atlas_hip_packed_routed_experts_device_v1(
    const void* input, uint64_t input_offset, const void* logits, uint64_t logits_offset, uint32_t candidates,
    uint32_t top_k, const void* table, uint64_t table_offset, uint32_t flags, uint64_t hidden, uint64_t intermediate,
    uint32_t bf16_rounding, void* activation, uint64_t activation_offset, void* selection,
    uint64_t selection_offset, void* output, uint64_t output_offset, uint32_t selected) {
    if (bf16_rounding > 1u || selected > 1u || top_k == 0u || top_k > kExpertsMax || candidates < top_k ||
        candidates > kCandidatesMax || !valid_rows_geometry(hidden, intermediate) ||
        !atlas_q4_valid_span(input, input_offset, hidden, 4u) ||
        (selected == 0u && !atlas_q4_valid_span(logits, logits_offset, candidates, 4u)) ||
        !atlas_q4_valid_span(table, table_offset, candidates, sizeof(ExpertPointers)) ||
        !atlas_q4_valid_span(activation, activation_offset, intermediate * top_k, 4u) ||
        !atlas_q4_valid_span(selection, selection_offset, 2u * static_cast<uint64_t>(top_k), 4u) ||
        !atlas_q4_valid_span(output, output_offset, hidden, 4u)) {
        return atlas_q4_invalid();
    }
    const size_t down_bytes = wide_shared(intermediate, true, top_k);
    const size_t up_bytes = wide_shared(hidden, false, top_k) + sizeof(RouteShared);
    if ((flags & 1u) == 0u || down_bytes == 0u || down_bytes > kSharedLimit || up_bytes <= sizeof(RouteShared) ||
        up_bytes > kSharedLimit) {
        return kNotApplicable;
    }
    const ExpertPointers* experts = reinterpret_cast<const ExpertPointers*>(atlas_bytes_at(table, table_offset));
    float* act = atlas_output_at(activation, activation_offset);
    uint32_t* ids = reinterpret_cast<uint32_t*>(atlas_output_at(selection, selection_offset));
    float* weights = atlas_output_at(selection, selection_offset) + top_k;
    const float* x = atlas_input_at(input, input_offset);
    const float* l = selected != 0u ? nullptr : atlas_input_at(logits, logits_offset);
    const uint32_t up_words = (flags >> 1) & 1u;
    const uint32_t down_words = (flags >> 2) & 1u;
    int32_t status = 0;
    switch (hidden / 128u) {
        case 4u:
            status = launch_gate_up_routed<4u>(x, l, candidates, top_k, experts, hidden, intermediate, bf16_rounding,
                                               up_words, act, ids, weights, selected != 0u);
            break;
        case 8u:
            status = launch_gate_up_routed<8u>(x, l, candidates, top_k, experts, hidden, intermediate, bf16_rounding,
                                               up_words, act, ids, weights, selected != 0u);
            break;
        case 16u:
            status = launch_gate_up_routed<16u>(x, l, candidates, top_k, experts, hidden, intermediate,
                                                bf16_rounding, up_words, act, ids, weights, selected != 0u);
            break;
        default:
            status = launch_gate_up_routed<32u>(x, l, candidates, top_k, experts, hidden, intermediate,
                                                bf16_rounding, up_words, act, ids, weights, selected != 0u);
            break;
    }
    if (status != 0) return status;
    float* out = atlas_output_at(output, output_offset);
    switch (intermediate / 128u) {
        case 4u:
            return launch_down_routed<4u>(act, experts, ids, weights, top_k, hidden, intermediate, bf16_rounding,
                                          down_words, out);
        case 8u:
            return launch_down_routed<8u>(act, experts, ids, weights, top_k, hidden, intermediate, bf16_rounding,
                                          down_words, out);
        case 16u:
            return launch_down_routed<16u>(act, experts, ids, weights, top_k, hidden, intermediate, bf16_rounding,
                                           down_words, out);
        default:
            return launch_down_routed<32u>(act, experts, ids, weights, top_k, hidden, intermediate, bf16_rounding,
                                           down_words, out);
    }
}
