#define ATLAS_Q4_NT_WEIGHTS 1
#include "atlas_qwen4_experts_rows.h"

#pragma clang fp contract(off)

namespace {
// Validates one expert's spans as atlas_hip_packed_routed_experts_v1 does and records it in slot `s`.
bool fill_slot(HostSlotTable& table, uint32_t s, const AtlasHipPackedExpertV1& x, float weight, uint64_t hidden,
               uint64_t intermediate) {
    if (!std::isfinite(weight) || !valid_expert(x, hidden, intermediate)) return false;
    const ExpertPointers p = expert_pointers(x);
    table.gate_up_codes[s] = p.gate_up_codes;
    table.gate_up_scales[s] = p.gate_up_scales;
    table.gate_up_tensor_scale[s] = p.gate_up_tensor_scale;
    table.down_codes[s] = p.down_codes;
    table.down_scales[s] = p.down_scales;
    table.down_tensor_scale[s] = p.down_tensor_scale;
    table.weight[s] = weight;
    return true;
}

bool all_aligned(const unsigned char* const* pointers, uint32_t count, uint32_t alignment) {
    for (uint32_t i = 0; i < count; ++i) {
        if (reinterpret_cast<uintptr_t>(pointers[i]) % alignment != 0u) return false;
    }
    return true;
}
}  // namespace

extern "C" int32_t atlas_hip_packed_routed_experts_rows_v1(
    const void* const* inputs, const uint64_t* input_offsets, const AtlasHipPackedExpertV1* experts,
    const float* weights, const uint32_t* counts, uint32_t rows, uint64_t hidden, uint64_t intermediate,
    uint32_t bf16_rounding, void* const* activations, const uint64_t* activation_offsets, void* const* outputs,
    const uint64_t* output_offsets) {
    if (inputs == nullptr || input_offsets == nullptr || experts == nullptr || weights == nullptr ||
        counts == nullptr || activations == nullptr || activation_offsets == nullptr || outputs == nullptr ||
        output_offsets == nullptr || rows == 0u || bf16_rounding > 1u || !valid_rows_geometry(hidden, intermediate)) {
        return atlas_q4_invalid();
    }
    uint32_t width = 0u;
    for (uint32_t r = 0; r < rows; ++r) {
        if (counts[r] == 0u || counts[r] > kExpertsMax) return atlas_q4_invalid();
        width = counts[r] > width ? counts[r] : width;
    }
    const size_t up_shared = wide_shared(hidden, false, width);
    const size_t down_shared_bytes = wide_shared(intermediate, true, width);
    const bool wide = up_shared != 0u && up_shared <= kSharedLimit && down_shared_bytes != 0u &&
                      down_shared_bytes <= kSharedLimit;
    uint64_t first = 0u;
    for (uint32_t r = 0; r < rows && !wide; ++r) {
        const int32_t status = atlas_hip_packed_routed_experts_v1(
            inputs[r], input_offsets[r], experts + first, weights + first, counts[r], hidden, intermediate,
            bf16_rounding, activations[r], activation_offsets[r], outputs[r], output_offsets[r]);
        if (status != 0) return status;
        first += counts[r];
    }
    if (!wide) return 0;
    uint32_t row = 0u;
    while (row < rows) {
        HostSlotTable table = {};
        uint32_t used = 0u;
        uint32_t slots = 0u;
        while (row < rows && used < kHostRows && slots + counts[row] <= kHostSlots) {
            if (!atlas_q4_valid_span(inputs[row], input_offsets[row], hidden, 4u) ||
                !atlas_q4_valid_span(activations[row], activation_offsets[row], intermediate * counts[row], 4u) ||
                !atlas_q4_valid_span(outputs[row], output_offsets[row], hidden, 4u)) {
                return atlas_q4_invalid();
            }
            table.input[used] = atlas_input_at(inputs[row], input_offsets[row]);
            table.output[used] = atlas_output_at(outputs[row], output_offsets[row]);
            table.first[used] = slots;
            table.count[used] = counts[row];
            float* act = atlas_output_at(activations[row], activation_offsets[row]);
            for (uint32_t e = 0; e < counts[row]; ++e) {
                if (!fill_slot(table, slots, experts[first + e], weights[first + e], hidden, intermediate)) {
                    return atlas_q4_invalid();
                }
                table.activation[slots] = act + static_cast<uint64_t>(e) * intermediate;
                table.row_of[slots] = used;
                ++slots;
            }
            first += counts[row];
            ++used;
            ++row;
        }
        if (!all_aligned(table.gate_up_codes, slots, 16u) || !all_aligned(table.down_codes, slots, 16u)) {
            // The wide reads need 16-byte code rows; this chunk's tokens go one at a time instead.
            uint64_t start = first;
            for (uint32_t u = used; u > 0u; --u) start -= counts[row - u];
            for (uint32_t u = used; u > 0u; --u) {
                const uint32_t q = row - u;
                const int32_t status = atlas_hip_packed_routed_experts_v1(
                    inputs[q], input_offsets[q], experts + start, weights + start, counts[q], hidden, intermediate,
                    bf16_rounding, activations[q], activation_offsets[q], outputs[q], output_offsets[q]);
                if (status != 0) return status;
                start += counts[q];
            }
            continue;
        }
        const uint32_t gate_up_words = all_aligned(table.gate_up_scales, slots, 4u) ? 1u : 0u;
        const uint32_t down_words = all_aligned(table.down_scales, slots, 4u) ? 1u : 0u;
        uint32_t chunk_width = 0u;
        for (uint32_t u = 0; u < used; ++u) chunk_width = table.count[u] > chunk_width ? table.count[u] : chunk_width;
        const int32_t status =
            launch_chunk<false>(table, slots, used, chunk_width, hidden, intermediate, bf16_rounding, gate_up_words, down_words);
        if (status != 0) return status;
    }
    return 0;
}
