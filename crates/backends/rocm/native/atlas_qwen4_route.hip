#define ATLAS_Q4_NT_WEIGHTS 1
#include "atlas_qwen4_route.h"

#include <vector>

#pragma clang fp contract(off)

// Routed experts whose selection never leaves the device: a routing kernel turns each token's router
// logits into its experts and weights exactly as the runtime's host selection does, and the rows kernels
// read every slot's expert from a per-layer device table of expert pointers indexed by those ids.
namespace {
// One token per block, written in ascending expert id order.
__global__ __launch_bounds__(kRouteThreads) void route_rows(FlowGate gate, const float* __restrict__ logits,
                                                            uint32_t candidates, uint32_t top_k,
                                                            uint32_t* __restrict__ ids, float* __restrict__ weights) {
    atlas_flow_wait(gate);
    __shared__ RouteShared route;
    route_block<kRouteThreads>(logits + static_cast<uint64_t>(blockIdx.x) * candidates, candidates, top_k, route);
    if (threadIdx.x < top_k) {
        const uint64_t at = static_cast<uint64_t>(blockIdx.x) * top_k + threadIdx.x;
        ids[at] = route.id[threadIdx.x];
        weights[at] = route.weight[threadIdx.x];
    }
    atlas_flow_done(gate);
}

bool aligned(const void* p, uintptr_t to) { return reinterpret_cast<uintptr_t>(p) % to == 0u; }
}  // namespace

extern "C" int32_t atlas_hip_qwen4_expert_table_v1(const AtlasHipPackedExpertV1* experts, uint32_t count,
                                                   uint64_t hidden, uint64_t intermediate, uint32_t top_k,
                                                   void* table, uint64_t table_offset, uint64_t table_bytes,
                                                   uint32_t* flags) {
    if (experts == nullptr || table == nullptr || flags == nullptr || count == 0u || top_k == 0u ||
        !valid_rows_geometry(hidden, intermediate)) {
        return atlas_q4_invalid();
    }
    *flags = 0u;
    std::vector<ExpertPointers> pointers;
    pointers.reserve(count);
    bool codes = true;
    bool gate_up_words = true;
    bool down_words = true;
    for (uint32_t e = 0; e < count; ++e) {
        if (!valid_expert(experts[e], hidden, intermediate)) return atlas_q4_invalid();
        const ExpertPointers p = expert_pointers(experts[e]);
        codes = codes && aligned(p.gate_up_codes, 16u) && aligned(p.down_codes, 16u);
        gate_up_words = gate_up_words && aligned(p.gate_up_scales, 4u);
        down_words = down_words && aligned(p.down_scales, 4u);
        pointers.push_back(p);
    }
    unsigned char* target = static_cast<unsigned char*>(table) + table_offset;
    const size_t up_shared = wide_shared(hidden, false, top_k);
    const size_t down_shared_bytes = wide_shared(intermediate, true, top_k);
    const bool usable = codes && top_k <= kExpertsMax && top_k <= count && count <= kCandidatesMax &&
                        up_shared != 0u && up_shared <= kSharedLimit && down_shared_bytes != 0u &&
                        down_shared_bytes <= kSharedLimit && table_bytes / sizeof(ExpertPointers) >= count &&
                        aligned(target, alignof(ExpertPointers));
    if (!usable) return 0;
    const int32_t status = static_cast<int32_t>(atlas_flow_plain(
        [&]() { return hipMemcpy(target, pointers.data(), count * sizeof(ExpertPointers), hipMemcpyHostToDevice); }));
    if (status != 0) return status;
    *flags = 1u | (gate_up_words ? 2u : 0u) | (down_words ? 4u : 0u);
    return 0;
}

extern "C" int32_t atlas_hip_qwen4_routed_experts_rows_v1(
    const void* logits, uint64_t logits_offset, uint32_t candidates, uint32_t top_k, const void* table,
    uint64_t table_offset, uint32_t flags, void* selection, uint64_t selection_offset, const void* const* inputs,
    const uint64_t* input_offsets, uint32_t rows, uint64_t hidden, uint64_t intermediate, uint32_t bf16_rounding,
    void* const* activations, const uint64_t* activation_offsets, void* const* outputs,
    const uint64_t* output_offsets) {
    if (inputs == nullptr || input_offsets == nullptr || activations == nullptr || activation_offsets == nullptr ||
        outputs == nullptr || output_offsets == nullptr || rows == 0u || bf16_rounding > 1u || (flags & 1u) == 0u ||
        top_k == 0u || top_k > kExpertsMax || candidates < top_k || candidates > kCandidatesMax ||
        !valid_rows_geometry(hidden, intermediate) ||
        !atlas_q4_valid_span(logits, logits_offset, static_cast<uint64_t>(rows) * candidates, 4u) ||
        !atlas_q4_valid_span(selection, selection_offset, 2u * static_cast<uint64_t>(rows) * top_k, 4u) ||
        !atlas_q4_valid_span(table, table_offset, candidates, sizeof(ExpertPointers))) {
        return atlas_q4_invalid();
    }
    const size_t up_shared = wide_shared(hidden, false, top_k);
    const size_t down_shared_bytes = wide_shared(intermediate, true, top_k);
    if (up_shared == 0u || up_shared > kSharedLimit || down_shared_bytes == 0u || down_shared_bytes > kSharedLimit) {
        return atlas_q4_invalid();
    }
    for (uint32_t r = 0; r < rows; ++r) {
        if (!atlas_q4_valid_span(inputs[r], input_offsets[r], hidden, 4u) ||
            !atlas_q4_valid_span(activations[r], activation_offsets[r], intermediate * top_k, 4u) ||
            !atlas_q4_valid_span(outputs[r], output_offsets[r], hidden, 4u)) {
            return atlas_q4_invalid();
        }
    }
    uint32_t* ids = reinterpret_cast<uint32_t*>(atlas_output_at(selection, selection_offset));
    float* weights = atlas_output_at(selection, selection_offset) + static_cast<uint64_t>(rows) * top_k;
    const int32_t routed = ATLAS_HIP_FLOW(route_rows, dim3(rows), dim3(kRouteThreads), 0, nullptr,
                                            atlas_input_at(logits, logits_offset), candidates, top_k, ids, weights);
    if (routed != 0) return routed;
    const ExpertPointers* experts = reinterpret_cast<const ExpertPointers*>(atlas_bytes_at(table, table_offset));
    const uint32_t per_chunk = kSlotsMax / top_k < kRowsMax ? kSlotsMax / top_k : kRowsMax;
    for (uint32_t row = 0; row < rows; row += per_chunk) {
        const uint32_t used = rows - row < per_chunk ? rows - row : per_chunk;
        SlotTable slots = {};
        slots.ids = ids + static_cast<uint64_t>(row) * top_k;
        slots.weights = weights + static_cast<uint64_t>(row) * top_k;
        slots.experts = experts;
        for (uint32_t u = 0; u < used; ++u) {
            const uint32_t q = row + u;
            slots.input[u] = atlas_input_at(inputs[q], input_offsets[q]);
            slots.output[u] = atlas_output_at(outputs[q], output_offsets[q]);
            slots.first[u] = u * top_k;
            slots.count[u] = top_k;
            float* act = atlas_output_at(activations[q], activation_offsets[q]);
            for (uint32_t e = 0; e < top_k; ++e) {
                slots.activation[u * top_k + e] = act + static_cast<uint64_t>(e) * intermediate;
                slots.row_of[u * top_k + e] = u;
            }
        }
        const int32_t status = launch_chunk<true>(slots, used * top_k, used, top_k, hidden, intermediate,
                                                  bf16_rounding, (flags >> 1) & 1u, (flags >> 2) & 1u);
        if (status != 0) return status;
    }
    return 0;
}
