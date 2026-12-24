#ifndef ATLAS_QWEN4_ATTENTION_ROWS_H
#define ATLAS_QWEN4_ATTENTION_ROWS_H

#include "atlas_qwen4_common.h"

// The row tables of the attention entries for several tokens, and their checks.

// One token for atlas_hip_grouped_attention_rows_v1 and _sequence_v1; pointers already offset.
struct AtlasAttentionRow {
    const void* gated_query;
    const void* key;
    const void* value;
    void* keys;
    void* values;
    void* output;
    uint64_t position;
};

// One row's group list for atlas_hip_grouped_attention_selected_sequence_v1; the pointer already offset.
struct AtlasAttentionSelection {
    const void* groups;
    uint64_t count;
    uint64_t tail_start;
};

namespace {
constexpr uint32_t kMaxHeadDim = 256u;

// Whether the shared arguments and every row of a rows call are valid.
bool attention_rows_valid(const AtlasAttentionRow* rows, uint32_t used, const void* norm_query,
                          uint64_t norm_query_offset, const void* norm_key, uint64_t norm_key_offset, uint64_t heads,
                          uint64_t kv_heads, uint64_t head_dim, uint64_t rotary_dim, float epsilon, float rope_base,
                          float scale, uint64_t max_context, uint32_t dtype, uint32_t bf16_rounding) {
    const uint64_t element = dtype == 2u ? 2u : 4u;
    if (rows == nullptr || used == 0u || (dtype != 1u && dtype != 2u) || bf16_rounding > 1u || heads == 0u ||
        kv_heads == 0u || heads % kv_heads != 0u || head_dim == 0u || head_dim > kMaxHeadDim || rotary_dim == 0u ||
        rotary_dim % 2u != 0u || rotary_dim > head_dim || !atlas_positive_finite(epsilon) ||
        !std::isfinite(rope_base) || rope_base <= 1.0f || !std::isfinite(scale) ||
        max_context > UINT64_MAX / (kv_heads * head_dim) ||
        !atlas_q4_valid_span(norm_query, norm_query_offset, head_dim, element) ||
        !atlas_q4_valid_span(norm_key, norm_key_offset, head_dim, element)) {
        return false;
    }
    for (uint32_t n = 0; n < used; ++n) {
        const AtlasAttentionRow& row = rows[n];
        if (row.gated_query == nullptr || row.key == nullptr || row.value == nullptr || row.keys == nullptr ||
            row.values == nullptr || row.output == nullptr || row.position >= max_context ||
            row.position >= (1ull << 24)) {
            return false;
        }
    }
    return true;
}

// Whether `rows` are tokens of one sequence at consecutive positions and, unless `selections` is null, token `n` has a
// list of finished groups that all lie at or before its own position.
bool attention_sequence_valid(const AtlasAttentionRow* rows, const AtlasAttentionSelection* selections, uint32_t used,
                              uint64_t ratio) {
    for (uint32_t n = 0; n < used; ++n) {
        if (rows[n].keys != rows[0].keys || rows[n].values != rows[0].values ||
            rows[n].position != rows[0].position + n) {
            return false;
        }
        if (selections == nullptr) continue;
        const AtlasAttentionSelection& s = selections[n];
        if (s.groups == nullptr || s.count == 0u || s.count > UINT64_MAX / ratio || s.tail_start % ratio != 0u ||
            s.count * ratio > s.tail_start || s.tail_start > rows[n].position + 1u) {
            return false;
        }
    }
    return true;
}
}  // namespace

#endif
