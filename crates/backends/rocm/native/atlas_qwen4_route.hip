#define ATLAS_Q4_NT_WEIGHTS 1
#include "atlas_qwen4_experts_fast.h"

#include <atomic>
#include <mutex>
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

namespace {
bool valid_routed(const AtlasHipRoutedRowsV1& x) {
    if (x.inputs == nullptr || x.input_offsets == nullptr || x.activations == nullptr ||
        x.activation_offsets == nullptr || x.outputs == nullptr || x.output_offsets == nullptr || x.rows == 0u ||
        x.bf16_rounding > 1u || (x.flags & 1u) == 0u || x.top_k == 0u || x.top_k > kExpertsMax ||
        x.candidates < x.top_k || x.candidates > kCandidatesMax || !valid_rows_geometry(x.hidden, x.intermediate) ||
        !atlas_q4_valid_span(x.logits, x.logits_offset, static_cast<uint64_t>(x.rows) * x.candidates, 4u) ||
        !atlas_q4_valid_span(x.selection, x.selection_offset, 2u * static_cast<uint64_t>(x.rows) * x.top_k, 4u) ||
        !atlas_q4_valid_span(x.table, x.table_offset, x.candidates, sizeof(ExpertPointers))) {
        return false;
    }
    const size_t up_shared = wide_shared(x.hidden, false, x.top_k);
    const size_t down_shared_bytes = wide_shared(x.intermediate, true, x.top_k);
    if (up_shared == 0u || up_shared > kSharedLimit || down_shared_bytes == 0u || down_shared_bytes > kSharedLimit) {
        return false;
    }
    for (uint32_t r = 0; r < x.rows; ++r) {
        if (!atlas_q4_valid_span(x.inputs[r], x.input_offsets[r], x.hidden, 4u) ||
            !atlas_q4_valid_span(x.activations[r], x.activation_offsets[r], x.intermediate * x.top_k, 4u) ||
            !atlas_q4_valid_span(x.outputs[r], x.output_offsets[r], x.hidden, 4u)) {
            return false;
        }
    }
    return true;
}

uint32_t* selected_ids(const AtlasHipRoutedRowsV1& x) {
    return reinterpret_cast<uint32_t*>(atlas_output_at(x.selection, x.selection_offset));
}

float* selected_weights(const AtlasHipRoutedRowsV1& x) {
    return atlas_output_at(x.selection, x.selection_offset) + static_cast<uint64_t>(x.rows) * x.top_k;
}

int32_t launch_route(const AtlasHipRoutedRowsV1& x) {
    return ATLAS_HIP_FLOW(route_rows, dim3(x.rows), dim3(kRouteThreads), 0, nullptr,
                          atlas_input_at(x.logits, x.logits_offset), x.candidates, x.top_k, selected_ids(x),
                          selected_weights(x));
}

uint32_t rows_per_chunk(uint32_t top_k) { return kRoutedSlots / top_k < kRoutedRows ? kRoutedSlots / top_k : kRoutedRows; }

// The slots of rows [row, row + used).
RoutedSlotTable chunk_slots(const AtlasHipRoutedRowsV1& x, uint32_t row, uint32_t used) {
    RoutedSlotTable slots = {};
    slots.ids = selected_ids(x) + static_cast<uint64_t>(row) * x.top_k;
    slots.weights = selected_weights(x) + static_cast<uint64_t>(row) * x.top_k;
    slots.experts = reinterpret_cast<const ExpertPointers*>(atlas_bytes_at(x.table, x.table_offset));
    slots.candidates = x.candidates;
    for (uint32_t u = 0; u < used; ++u) {
        const uint32_t q = row + u;
        slots.input[u] = atlas_input_at(x.inputs[q], x.input_offsets[q]);
        slots.output[u] = atlas_output_at(x.outputs[q], x.output_offsets[q]);
        slots.first[u] = u * x.top_k;
        slots.count[u] = x.top_k;
        float* act = atlas_output_at(x.activations[q], x.activation_offsets[q]);
        for (uint32_t e = 0; e < x.top_k; ++e) {
            slots.activation[u * x.top_k + e] = act + static_cast<uint64_t>(e) * x.intermediate;
            slots.row_of[u * x.top_k + e] = u;
        }
    }
    return slots;
}

// Opens the calling thread's overlap region on construction and closes it on every way out.
class OverlapScope {
public:
    OverlapScope() : region_(atlas_flow_region()) {
        FlowState& s = atlas_flow_state();
        std::lock_guard<std::mutex> guard(s.lock);
        region_ = {true, kFlowMain, {s.total[kFlowMain], s.total[kFlowSide]}};
    }
    ~OverlapScope() { region_ = {}; }
    OverlapScope(const OverlapScope&) = delete;
    OverlapScope& operator=(const OverlapScope&) = delete;
    void lane(uint32_t lane) { region_.lane = lane; }

private:
    FlowRegion& region_;
};

std::atomic<uint64_t> moe_rows_engaged{0};
std::atomic<uint64_t> large_experts_engaged{0};
std::atomic<uint64_t> fast_experts_engaged{0};

bool moe_rows_supported(const AtlasHipRoutedRowsV1& x, const AtlasHipMoeLinearsV1& l) {
    return x.rows >= 2u && x.rows <= kSharedAddRows && x.rows <= rows_per_chunk(x.top_k) && l.shared_width == 512u &&
           l.scratch != nullptr && l.scratch_bytes / 4u >= x.rows * 512ull &&
           atlas_q4_vector_rows(atlas_bytes_at(l.down, l.down_offset), 512u, 1u);
}
}  // namespace

extern "C" int32_t atlas_hip_qwen4_routed_experts_rows_v1(
    const void* logits, uint64_t logits_offset, uint32_t candidates, uint32_t top_k, const void* table,
    uint64_t table_offset, uint32_t flags, void* selection, uint64_t selection_offset, const void* const* inputs,
    const uint64_t* input_offsets, uint32_t rows, uint64_t hidden, uint64_t intermediate, uint32_t bf16_rounding,
    void* const* activations, const uint64_t* activation_offsets, void* const* outputs,
    const uint64_t* output_offsets, void* scratch, uint64_t scratch_offset, uint64_t scratch_bytes,
    uint32_t fast) {
    const AtlasHipRoutedRowsV1 x = {logits, logits_offset, table, table_offset, selection, selection_offset, inputs,
                                    input_offsets, activations, activation_offsets, outputs, output_offsets, hidden,
                                    intermediate, candidates, top_k, flags, rows, bf16_rounding};
    if (!valid_routed(x)) return atlas_q4_invalid();
    // The exact grouped kernels take at most `kLargeRows` rows; the fast ones as many as the scratch holds. Rows that
    // neither takes run in small chunks below.
    const bool large = scratch != nullptr && large_applies(x);
    unsigned char* tables = static_cast<unsigned char*>(scratch) + scratch_offset;
    FastExpertArgs quick = {};
    const bool serves = large && fast != 0u && fast_layout(x, tables, scratch_bytes, quick);
    const int32_t routed = launch_route(x);
    if (routed != 0) return routed;
    if (serves || (large && x.rows <= kLargeRows)) {
        int32_t status = 0;
        if (serves) {
            quick.ids = selected_ids(x);
            quick.weights = selected_weights(x);
            status = launch_fast_experts(x, quick);
        } else {
            LargeArgs args = {};
            args.ids = selected_ids(x);
            args.weights = selected_weights(x);
            large_layout(x, tables, args);
            status = launch_large_pointers(x, reinterpret_cast<uint64_t*>(const_cast<float**>(args.inputs)));
            if (status == 0) status = launch_large(args, rows);
        }
        if (status == 0) large_experts_engaged.fetch_add(1u, std::memory_order_relaxed);
        if (status == 0 && serves) fast_experts_engaged.fetch_add(1u, std::memory_order_relaxed);
        return status;
    }
    const uint32_t per_chunk = rows_per_chunk(top_k);
    for (uint32_t row = 0; row < rows; row += per_chunk) {
        const uint32_t used = rows - row < per_chunk ? rows - row : per_chunk;
        const int32_t status = launch_chunk<true>(chunk_slots(x, row, used), used * top_k, used, top_k, hidden,
                                                  intermediate, bf16_rounding, (flags >> 1) & 1u, (flags >> 2) & 1u);
        if (status != 0) return status;
    }
    return 0;
}

// Main lane: router, routing, experts' gate-up. Side lane: shared gate and up, gate logit, GLU, rounded down products.
// The two share only read-only inputs. The experts' down launch, after the region, waits for both and adds the shared
// expert. The queue order is also a valid serial order, so launches that go out ordered stay correct.
extern "C" int32_t atlas_hip_qwen4_moe_rows_v1(const AtlasHipRoutedRowsV1* routed, const AtlasHipMoeLinearsV1* linears) {
    if (routed == nullptr || linears == nullptr || !valid_routed(*routed) || linears->router == nullptr ||
        linears->gate_up == nullptr || linears->logit == nullptr ||
        !atlas_q4_valid_span(linears->down, linears->down_offset, routed->hidden, linears->shared_width)) {
        return atlas_q4_invalid();
    }
    const AtlasHipRoutedRowsV1& x = *routed;
    const AtlasHipMoeLinearsV1& l = *linears;
    if (!moe_rows_supported(x, l)) return -1;
    const RoutedSlotTable slots = chunk_slots(x, 0u, x.rows);
    SharedAdd add = {};
    for (uint32_t n = 0; n < x.rows; ++n) {
        if (!atlas_q4_valid_span(l.logit[n].output, l.logit[n].output_offset, 1u, 4u)) return atlas_q4_invalid();
        add.output[n] = slots.output[n];
        add.logit[n] = atlas_input_at(l.logit[n].output, l.logit[n].output_offset);
    }
    const auto linear = [&](const AtlasHipLinearSegmentV1* segments, uint32_t count, uint32_t dtype) {
        return atlas_hip_sequential_linear_group_rows_v1(segments, count, x.inputs, x.input_offsets, x.rows, x.hidden,
                                                         dtype, x.bf16_rounding, l.parallel);
    };
    {
        OverlapScope scope;
        int32_t status = linear(l.router, 1u, l.router_dtype);
        if (status != 0) return status;
        status = launch_route(x);
        if (status != 0) return status;
        scope.lane(kFlowSide);
        status = linear(l.gate_up, 2u, l.gate_up_dtype);
        if (status != 0) return status;
        status = linear(l.logit, 1u, l.logit_dtype);
        if (status != 0) return status;
        status = atlas_hip_qwen4_shared_down_rows_v1(linears, x.rows, x.hidden, x.bf16_rounding, x.outputs,
                                                     x.output_offsets);
        if (status != 0) return status;
        scope.lane(kFlowMain);
        status = launch_chunk_gate_up<true>(slots, x.rows * x.top_k, x.hidden, x.intermediate, x.bf16_rounding,
                                            (x.flags >> 1) & 1u);
        if (status != 0) return status;
    }
    const int32_t status =
        launch_chunk_down_add<true>(slots, add, x.rows, x.top_k, x.hidden, x.intermediate, x.bf16_rounding);
    if (status == 0) moe_rows_engaged.fetch_add(1u, std::memory_order_relaxed);
    return status;
}

extern "C" uint64_t atlas_hip_qwen4_moe_rows_engaged_v1(void) {
    return moe_rows_engaged.load(std::memory_order_relaxed);
}

extern "C" uint64_t atlas_hip_qwen4_fast_experts_engaged_v1(void) {
    return fast_experts_engaged.load(std::memory_order_relaxed);
}

extern "C" uint64_t atlas_hip_qwen4_large_experts_engaged_v1(void) {
    return large_experts_engaged.load(std::memory_order_relaxed);
}
