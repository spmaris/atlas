#include "atlas_hip_bridge.h"
#include "atlas_qwen4_common.h"
#include "atlas_qwen4_head.h"

#include <cstring>
#include <vector>

#pragma clang fp contract(off)

namespace {
constexpr uint32_t kMaxHeadDim = 256u;

// Score of cached position `t` for the query in LDS: r(r(dot) * scale), a plain sequential chain.
__device__ inline float score_at(const float* keys, uint64_t t, uint64_t kv_heads, uint64_t kh, uint64_t head_dim,
                                 const float* q, float scale, uint32_t bf16) {
    const float* row = keys + (t * kv_heads + kh) * head_dim;
    float dot = 0.0f;
    for (uint64_t i = 0; i < head_dim; ++i) dot = __fadd_rn(dot, __fmul_rn(row[i], q[i]));
    return atlas_q4_round(__fmul_rn(atlas_q4_round(dot, bf16), scale), bf16);
}

// `score_at` of a 16-byte aligned key row with 16-byte loads; the same products added in the same order.
__device__ inline float score_row4(const float* key_row, const float* q, uint64_t head_dim, float scale,
                                   uint32_t bf16) {
    const float4* row = reinterpret_cast<const float4*>(key_row);
    const float4* q4 = reinterpret_cast<const float4*>(q);
    float dot = 0.0f;
#pragma unroll 32
    for (uint64_t i = 0; i < head_dim / 4u; ++i) {
        const float4 k = row[i];
        const float4 x = q4[i];
        dot = __fadd_rn(dot, __fmul_rn(k.x, x.x));
        dot = __fadd_rn(dot, __fmul_rn(k.y, x.y));
        dot = __fadd_rn(dot, __fmul_rn(k.z, x.z));
        dot = __fadd_rn(dot, __fmul_rn(k.w, x.w));
    }
    return atlas_q4_round(__fmul_rn(atlas_q4_round(dot, bf16), scale), bf16);
}

// Key `i` row: `i`, or under the limit the first `selected` from the groups, then `tail_start` on.
struct KeyMap {
    const uint32_t* groups;
    uint64_t selected;
    uint64_t ratio;
    uint64_t tail_start;
};

template <bool kSelected>
__device__ inline uint64_t key_row(const KeyMap& map, uint64_t i) {
    if (!kSelected) return i;
    if (i < map.selected) {
        // Clamp keeps a bad host list inside the cache rows already written.
        const uint64_t row = static_cast<uint64_t>(map.groups[i / map.ratio]) * map.ratio + i % map.ratio;
        return row < map.tail_start ? row : map.tail_start - 1u;
    }
    return map.tail_start + (i - map.selected);
}

// Context lengths up to this keep every score in LDS, so each is computed once instead of three times.
constexpr uint64_t kAttendCached = 4096u;
// Cached value loads issued together; 8 and 16 measured slower, 128 no faster than 64.
constexpr uint32_t kValueBatch = 64u;

// `head_norm`'s inverse RMS of `x`: the plain index-order sum of squares.
__device__ inline float norm_inverse(const float* x, uint64_t head_dim, float epsilon) {
    float sum = 0.0f;
    for (uint64_t i = 0; i < head_dim; ++i) sum = __fadd_rn(sum, __fmul_rn(x[i], x[i]));
    return __fdiv_rn(1.0f, sqrtf(__fadd_rn(__fdiv_rn(sum, static_cast<float>(head_dim)), epsilon)));
}

// `rotate`'s value of element `i` of `x` from its cosine and sine.
__device__ inline float rope_value(const float* x, uint64_t i, uint64_t rotary, float cosine, float sine,
                                   uint32_t bf16) {
    const uint64_t half = rotary / 2u;
    const float rotated = i < half ? -x[i + half] : x[i - half];
    return atlas_q4_round(__fadd_rn(atlas_q4_round(__fmul_rn(x[i], cosine), bf16),
                                    atlas_q4_round(__fmul_rn(rotated, sine), bf16)),
                          bf16);
}

// `head_norm`'s normed element from the inverse RMS and the element's norm weight.
__device__ inline float normed_value(float x, float inverse, float weight, uint32_t bf16) {
    return atlas_q4_round(__fmul_rn(__fmul_rn(x, inverse), __fadd_rn(1.0f, weight)), bf16);
}

// The output element of a head: its value sum under the sigmoid gate.
__device__ inline float gated_value(float accumulator, float gate, uint32_t bf16) {
    return atlas_q4_round(__fmul_rn(atlas_q4_round(accumulator, bf16), atlas_q4_round(atlas_q4_sigmoid(gate), bf16)),
                          bf16);
}

// One workgroup per query head, with the key and value of `row` prepared in the same workgroup: the query and
// the key are normed (their sums by two different threads) and rotated by one shared set of angles, exactly as
// `head_norm` and `rotate` do, and the first head of each kv head writes the cache row. Position `row` is read
// from LDS and the `value` input, never from the cache row other workgroups are writing. Softmax and the value
// sum add in position order; short contexts keep the scores in LDS, longer ones recompute them per 256-position
// chunk in three passes (max, total, weighted sum). Without `kWrite` the cache row is left to an earlier launch.
template <bool kSelected, bool kWrite = true>
__device__ inline void attend_body(const float* gated_query, const float* key, const float* value,
                                   const unsigned char* norm_query, const unsigned char* norm_key, float* keys,
                                   float* values, uint64_t heads, uint64_t kv_heads, uint64_t head_dim,
                                   uint64_t rotary, float epsilon, float base, float position, uint64_t row,
                                   float scale, uint64_t length, uint32_t dtype, uint32_t bf16, KeyMap map,
                                   float* output, uint64_t head) {
    __shared__ alignas(16) float q[kMaxHeadDim];
    __shared__ alignas(16) float k[kMaxHeadDim];
    __shared__ float chunk[atlas_q4_threads];
    __shared__ float shared_max;
    __shared__ float shared_total;
    __shared__ float inverse_q;
    __shared__ float inverse_k;
    const uint32_t t = threadIdx.x;
    const uint64_t group = heads / kv_heads;
    const uint64_t kh = head / group;
    if (t < head_dim) {
        q[t] = gated_query[head * 2u * head_dim + t];
        k[t] = key[kh * head_dim + t];
    }
    __syncthreads();
    if (t == 0u) inverse_q = norm_inverse(q, head_dim, epsilon);
    if (t == atlas_q4_threads - 1u) inverse_k = norm_inverse(k, head_dim, epsilon);
    float cosine = 0.0f;
    float sine = 0.0f;
    if (t < rotary) rope_angle(t, rotary, base, position, bf16, cosine, sine);
    __syncthreads();
    float normed_q = 0.0f;
    float normed_k = 0.0f;
    if (t < head_dim) {
        normed_q = normed_value(q[t], inverse_q, atlas_q4_weight(norm_query, t, dtype), bf16);
        normed_k = normed_value(k[t], inverse_k, atlas_q4_weight(norm_key, t, dtype), bf16);
    }
    __syncthreads();
    if (t < head_dim) {
        q[t] = normed_q;
        k[t] = normed_k;
    }
    __syncthreads();
    float rotated_q = 0.0f;
    float rotated_k = 0.0f;
    if (t < rotary) {
        rotated_q = rope_value(q, t, rotary, cosine, sine, bf16);
        rotated_k = rope_value(k, t, rotary, cosine, sine, bf16);
    }
    __syncthreads();
    if (t < rotary) {
        q[t] = rotated_q;
        k[t] = rotated_k;
    }
    __syncthreads();
    const uint64_t stride = kv_heads * head_dim;
    if (kWrite && head % group == 0u && t < head_dim) {
        keys[row * stride + kh * head_dim + t] = k[t];
        values[row * stride + kh * head_dim + t] = value[kh * head_dim + t];
    }
    const bool wide = head_dim % 4u == 0u && (reinterpret_cast<uintptr_t>(keys) & 15u) == 0u;
    const auto score_row = [&](uint64_t r) {
        if (r == row) return wide ? score_row4(k, q, head_dim, scale, bf16) : score_at(k, 0u, 1u, 0u, head_dim, q, scale, bf16);
        return wide ? score_row4(keys + r * stride + kh * head_dim, q, head_dim, scale, bf16)
                    : score_at(keys, r, kv_heads, kh, head_dim, q, scale, bf16);
    };
    const auto score = [&](uint64_t i) { return score_row(key_row<kSelected>(map, i)); };
    const auto value_of = [&](uint64_t r) {
        return r == row ? value[kh * head_dim + t] : values[r * stride + kh * head_dim + t];
    };
    const auto value_at = [&](uint64_t i) { return value_of(key_row<kSelected>(map, i)); };
    float accumulator = 0.0f;
    if (length <= kAttendCached) {
        // The selected map costs a division and a load of `groups`, so each position's row is resolved once.
        __shared__ uint32_t resolved[kSelected ? kAttendCached : 1u];
        if constexpr (kSelected) {
            for (uint32_t i = t; i < length; i += atlas_q4_threads) {
                resolved[i] = static_cast<uint32_t>(key_row<kSelected>(map, i));
            }
            __syncthreads();
        }
        const auto cached_row = [&](uint64_t i) -> uint64_t {
            if constexpr (kSelected) return resolved[i];
            return i;
        };
        __shared__ alignas(16) float cached[kAttendCached];
        for (uint64_t i = t; i < length; i += atlas_q4_threads) cached[i] = score_row(cached_row(i));
        __syncthreads();
        // A maximum may be taken in any order: every thread reduces its own positions first.
        float largest = -INFINITY;
        for (uint64_t i = t; i < length; i += atlas_q4_threads) largest = fmaxf(largest, cached[i]);
        chunk[t] = largest;
        __syncthreads();
        if (t == 0u) {
            float m = -INFINITY;
            for (uint32_t j = 0; j < atlas_q4_threads; ++j) m = fmaxf(m, chunk[j]);
            shared_max = m;
        }
        __syncthreads();
        const float maximum = shared_max;
        for (uint64_t i = t; i < length; i += atlas_q4_threads) {
            cached[i] = atlas_exp_rounded(__fsub_rn(cached[i], maximum));
        }
        __syncthreads();
        if (t == 0u) {
            float sum = 0.0f;
            // Strictly index-order sum; vector loads keep many LDS reads in flight while the adds chain.
            const float4* quads = reinterpret_cast<const float4*>(cached);
#pragma unroll 8
            for (uint64_t c = 0; c < length / 4u; ++c) {
                const float4 v = quads[c];
                sum = __fadd_rn(sum, v.x);
                sum = __fadd_rn(sum, v.y);
                sum = __fadd_rn(sum, v.z);
                sum = __fadd_rn(sum, v.w);
            }
            for (uint64_t i = length / 4u * 4u; i < length; ++i) sum = __fadd_rn(sum, cached[i]);
            shared_total = sum;
        }
        __syncthreads();
        const float total = shared_total;
        for (uint64_t i = t; i < length; i += atlas_q4_threads) {
            cached[i] = atlas_q4_round(__fdiv_rn(cached[i], total), bf16);
        }
        __syncthreads();
        if (t < head_dim) {
            // Value loads go out in batches so that several are in flight; the adds stay in position order.
            // `attend_sequence` measured slower batched, so it keeps one load at a time.
            constexpr uint32_t batch = kWrite ? kValueBatch : 1u;
            uint64_t i = 0;
            for (; i + batch <= length; i += batch) {
                float loaded[batch];
#pragma unroll
                for (uint32_t j = 0; j < batch; ++j) loaded[j] = value_of(cached_row(i + j));
#pragma unroll
                for (uint32_t j = 0; j < batch; ++j) {
                    accumulator = __fadd_rn(accumulator, __fmul_rn(cached[i + j], loaded[j]));
                }
            }
            for (; i < length; ++i) {
                accumulator = __fadd_rn(accumulator, __fmul_rn(cached[i], value_of(cached_row(i))));
            }
        }
    } else {
        float maximum = -INFINITY;
        for (uint64_t first = 0; first < length; first += atlas_q4_threads) {
            const uint64_t i = first + t;
            chunk[t] = i < length ? score(i) : -INFINITY;
            __syncthreads();
            if (t == 0u) {
                for (uint32_t j = 0; j < atlas_q4_threads; ++j) maximum = fmaxf(maximum, chunk[j]);
            }
            __syncthreads();
        }
        if (t == 0u) shared_max = maximum;
        __syncthreads();
        maximum = shared_max;
        float total = 0.0f;
        for (uint64_t first = 0; first < length; first += atlas_q4_threads) {
            const uint64_t i = first + t;
            chunk[t] = i < length ? atlas_exp_rounded(__fsub_rn(score(i), maximum)) : 0.0f;
            __syncthreads();
            if (t == 0u) {
                const uint64_t count = length - first < atlas_q4_threads ? length - first : atlas_q4_threads;
                for (uint64_t j = 0; j < count; ++j) total = __fadd_rn(total, chunk[j]);
            }
            __syncthreads();
        }
        if (t == 0u) shared_total = total;
        __syncthreads();
        total = shared_total;
        for (uint64_t first = 0; first < length; first += atlas_q4_threads) {
            const uint64_t i = first + t;
            chunk[t] = i < length ? atlas_q4_round(__fdiv_rn(atlas_exp_rounded(__fsub_rn(score(i), maximum)), total), bf16)
                                  : 0.0f;
            __syncthreads();
            if (t < head_dim) {
                const uint64_t count = length - first < atlas_q4_threads ? length - first : atlas_q4_threads;
                for (uint64_t j = 0; j < count; ++j) {
                    accumulator = __fadd_rn(accumulator, __fmul_rn(chunk[j], value_at(first + j)));
                }
            }
            __syncthreads();
        }
    }
    if (t < head_dim) {
        const float gate = gated_query[head * 2u * head_dim + head_dim + t];
        output[head * head_dim + t] = gated_value(accumulator, gate, bf16);
    }
}

template <bool kSelected>
__global__ void attend(FlowGate gate, const float* gated_query, const float* key, const float* value,
                       const unsigned char* norm_query, const unsigned char* norm_key, float* keys, float* values,
                       uint64_t heads, uint64_t kv_heads, uint64_t head_dim, uint64_t rotary, float epsilon,
                       float base, float position, uint64_t row, float scale, uint64_t length, uint32_t dtype,
                       uint32_t bf16, KeyMap map, float* output) {
    atlas_flow_wait(gate);
    attend_body<kSelected>(gated_query, key, value, norm_query, norm_key, keys, values, heads, kv_heads, head_dim,
                           rotary, epsilon, base, position, row, scale, length, dtype, bf16, map, output, blockIdx.x);
    atlas_flow_done(gate);
}

constexpr uint32_t kAttentionRowsMax = 16u;

// Up to kAttentionRowsMax tokens of distinct sequences: block row y runs token y against its own caches.
struct AttentionRows {
    const float* gated_query[kAttentionRowsMax];
    const float* key[kAttentionRowsMax];
    const float* value[kAttentionRowsMax];
    float* keys[kAttentionRowsMax];
    float* values[kAttentionRowsMax];
    float* output[kAttentionRowsMax];
    uint64_t position[kAttentionRowsMax];
};

__global__ void attend_rows(FlowGate gate, AttentionRows rows, const unsigned char* norm_query,
                            const unsigned char* norm_key, uint64_t heads, uint64_t kv_heads, uint64_t head_dim,
                            uint64_t rotary, float epsilon, float base, float scale, uint32_t dtype, uint32_t bf16) {
    atlas_flow_wait(gate);
    const uint32_t r = blockIdx.y;
    attend_body<false>(rows.gated_query[r], rows.key[r], rows.value[r], norm_query, norm_key, rows.keys[r],
                       rows.values[r], heads, kv_heads, head_dim, rotary, epsilon, base,
                       static_cast<float>(rows.position[r]), rows.position[r], scale, rows.position[r] + 1u, dtype,
                       bf16, KeyMap{nullptr, 0u, 1u, 0u}, rows.output[r], blockIdx.x);
    atlas_flow_done(gate);
}

// The key maps of `AttentionRows` tokens under the indexer limit.
struct SelectedKeys {
    const uint32_t* groups[kAttentionRowsMax];
    uint64_t selected[kAttentionRowsMax];
    uint64_t tail_start[kAttentionRowsMax];
};

// The key half of `attend_body` for tokens of one sequence, and it must stay exactly that: block (kh, y) norms and
// rotates token y's key of kv head kh with the same arithmetic in the same order and writes it, with the value, to
// cache row `position[y]`. Each cache element is the float `attend_body` keeps in LDS, so later reads score alike.
__device__ inline void sequence_key(const AttentionRows& rows, uint32_t r, uint64_t kh, const unsigned char* norm_key,
                                    uint64_t kv_heads, uint64_t head_dim, uint64_t rotary, float epsilon, float base,
                                    uint32_t dtype, uint32_t bf16) {
    __shared__ alignas(16) float k[kMaxHeadDim];
    __shared__ float inverse_k;
    const uint32_t t = threadIdx.x;
    if (t < head_dim) k[t] = rows.key[r][kh * head_dim + t];
    __syncthreads();
    if (t == 0u) inverse_k = norm_inverse(k, head_dim, epsilon);
    float cosine = 0.0f;
    float sine = 0.0f;
    if (t < rotary) rope_angle(t, rotary, base, static_cast<float>(rows.position[r]), bf16, cosine, sine);
    __syncthreads();
    float normed = 0.0f;
    if (t < head_dim) {
        normed = normed_value(k[t], inverse_k, atlas_q4_weight(norm_key, t, dtype), bf16);
    }
    __syncthreads();
    if (t < head_dim) k[t] = normed;
    __syncthreads();
    float rotated = 0.0f;
    if (t < rotary) rotated = rope_value(k, t, rotary, cosine, sine, bf16);
    __syncthreads();
    if (t < rotary) k[t] = rotated;
    __syncthreads();
    if (t < head_dim) {
        const uint64_t at = rows.position[r] * kv_heads * head_dim + kh * head_dim + t;
        rows.keys[r][at] = k[t];
        rows.values[r][at] = rows.value[r][kh * head_dim + t];
    }
}

__global__ void write_sequence_keys(FlowGate gate, AttentionRows rows, const unsigned char* norm_key,
                                    uint64_t kv_heads, uint64_t head_dim, uint64_t rotary, float epsilon, float base,
                                    uint32_t dtype, uint32_t bf16) {
    atlas_flow_wait(gate);
    sequence_key(rows, blockIdx.y, blockIdx.x, norm_key, kv_heads, head_dim, rotary, epsilon, base, dtype, bf16);
    atlas_flow_done(gate);
}

// `attend_rows` for tokens of one sequence whose cache rows `write_sequence_keys` already wrote: every block only
// reads the cache, its own token's key still from LDS as the one-token kernel does.
__global__ void attend_sequence(FlowGate gate, AttentionRows rows, const unsigned char* norm_query,
                                const unsigned char* norm_key, uint64_t heads, uint64_t kv_heads, uint64_t head_dim,
                                uint64_t rotary, float epsilon, float base, float scale, uint32_t dtype,
                                uint32_t bf16) {
    atlas_flow_wait(gate);
    const uint32_t r = blockIdx.y;
    attend_body<false, false>(rows.gated_query[r], rows.key[r], rows.value[r], norm_query, norm_key, rows.keys[r],
                              rows.values[r], heads, kv_heads, head_dim, rotary, epsilon, base,
                              static_cast<float>(rows.position[r]), rows.position[r], scale, rows.position[r] + 1u,
                              dtype, bf16, KeyMap{nullptr, 0u, 1u, 0u}, rows.output[r], blockIdx.x);
    atlas_flow_done(gate);
}

#include "atlas_qwen4_attention_heads.inc"
#include "atlas_qwen4_attention_split.inc"

int32_t grouped_attention(const void* gated_query, uint64_t gated_query_offset, const void* key,
                          uint64_t key_offset, const void* value, uint64_t value_offset, const void* norm_query,
                          uint64_t norm_query_offset, const void* norm_key, uint64_t norm_key_offset, uint64_t heads,
                          uint64_t kv_heads, uint64_t head_dim, uint64_t rotary_dim, float epsilon, float rope_base,
                          float scale, uint64_t position, uint64_t max_context, uint32_t dtype,
                          uint32_t bf16_rounding, void* keys, uint64_t keys_offset, void* values,
                          uint64_t values_offset, void* output, uint64_t output_offset, KeyMap map) {
    const uint64_t element = dtype == 2u ? 2u : 4u;
    if ((dtype != 1u && dtype != 2u) || bf16_rounding > 1u || heads == 0u || kv_heads == 0u || heads % kv_heads != 0u ||
        head_dim == 0u || head_dim > kMaxHeadDim || rotary_dim == 0u || rotary_dim % 2u != 0u || rotary_dim > head_dim ||
        !atlas_positive_finite(epsilon) || !std::isfinite(rope_base) || rope_base <= 1.0f || !std::isfinite(scale) ||
        position >= max_context || position >= (1ull << 24) || max_context > UINT64_MAX / (kv_heads * head_dim)) {
        return atlas_q4_invalid();
    }
    const uint64_t cache = max_context * kv_heads * head_dim;
    if (!atlas_q4_valid_span(gated_query, gated_query_offset, heads * 2u * head_dim, 4u) ||
        !atlas_q4_valid_span(key, key_offset, kv_heads * head_dim, 4u) ||
        !atlas_q4_valid_span(value, value_offset, kv_heads * head_dim, 4u) ||
        !atlas_q4_valid_span(norm_query, norm_query_offset, head_dim, element) ||
        !atlas_q4_valid_span(norm_key, norm_key_offset, head_dim, element) ||
        !atlas_q4_valid_span(keys, keys_offset, cache, 4u) || !atlas_q4_valid_span(values, values_offset, cache, 4u) ||
        !atlas_q4_valid_span(output, output_offset, heads * head_dim, 4u)) {
        return atlas_q4_invalid();
    }
    float* key_cache = atlas_output_at(keys, keys_offset);
    float* value_cache = atlas_output_at(values, values_offset);
    const float where = static_cast<float>(position);
    if (map.groups == nullptr) {
        return ATLAS_HIP_FLOW(
            attend<false>, dim3(static_cast<uint32_t>(heads)), dim3(atlas_q4_threads), 0, nullptr,
            atlas_input_at(gated_query, gated_query_offset), atlas_input_at(key, key_offset),
            atlas_input_at(value, value_offset), atlas_bytes_at(norm_query, norm_query_offset),
            atlas_bytes_at(norm_key, norm_key_offset), key_cache, value_cache, heads, kv_heads, head_dim, rotary_dim,
            epsilon, rope_base, where, position, scale, position + 1u, dtype, bf16_rounding, map,
            atlas_output_at(output, output_offset));
    }
    const uint64_t length = map.selected + (position + 1u - map.tail_start);
    return ATLAS_HIP_FLOW(
        attend<true>, dim3(static_cast<uint32_t>(heads)), dim3(atlas_q4_threads), 0, nullptr,
        atlas_input_at(gated_query, gated_query_offset), atlas_input_at(key, key_offset),
        atlas_input_at(value, value_offset), atlas_bytes_at(norm_query, norm_query_offset),
        atlas_bytes_at(norm_key, norm_key_offset), key_cache, value_cache, heads, kv_heads, head_dim, rotary_dim,
        epsilon, rope_base, where, position, scale, length, dtype, bf16_rounding, map,
        atlas_output_at(output, output_offset));
}
}  // namespace


extern "C" int32_t atlas_hip_grouped_attention_v1(
    const void* gated_query, uint64_t gated_query_offset, const void* key, uint64_t key_offset, const void* value,
    uint64_t value_offset, const void* norm_query, uint64_t norm_query_offset, const void* norm_key,
    uint64_t norm_key_offset, uint64_t heads, uint64_t kv_heads, uint64_t head_dim, uint64_t rotary_dim,
    float epsilon, float rope_base, float scale, uint64_t position, uint64_t max_context, uint32_t dtype,
    uint32_t bf16_rounding, void* keys, uint64_t keys_offset, void* values, uint64_t values_offset, void* output,
    uint64_t output_offset) {
    return grouped_attention(gated_query, gated_query_offset, key, key_offset, value, value_offset, norm_query,
                             norm_query_offset, norm_key, norm_key_offset, heads, kv_heads, head_dim, rotary_dim,
                             epsilon, rope_base, scale, position, max_context, dtype, bf16_rounding, keys,
                             keys_offset, values, values_offset, output, output_offset, KeyMap{nullptr, 0u, 1u, 0u});
}

extern "C" int32_t atlas_hip_grouped_attention_selected_v1(
    const void* gated_query, uint64_t gated_query_offset, const void* key, uint64_t key_offset, const void* value,
    uint64_t value_offset, const void* norm_query, uint64_t norm_query_offset, const void* norm_key,
    uint64_t norm_key_offset, uint64_t heads, uint64_t kv_heads, uint64_t head_dim, uint64_t rotary_dim,
    float epsilon, float rope_base, float scale, uint64_t position, uint64_t max_context, uint32_t dtype,
    uint32_t bf16_rounding, const void* groups, uint64_t groups_offset, uint64_t count, uint64_t ratio,
    uint64_t tail_start, void* keys, uint64_t keys_offset, void* values, uint64_t values_offset, void* output,
    uint64_t output_offset) {
    if (ratio == 0u || count == 0u || count > UINT64_MAX / ratio || tail_start % ratio != 0u ||
        count * ratio > tail_start || tail_start > position + 1u ||
        !atlas_q4_valid_span(groups, groups_offset, count, 4u)) {
        return atlas_q4_invalid();
    }
    const KeyMap map{reinterpret_cast<const uint32_t*>(atlas_bytes_at(groups, groups_offset)), count * ratio, ratio,
                     tail_start};
    return grouped_attention(gated_query, gated_query_offset, key, key_offset, value, value_offset, norm_query,
                             norm_query_offset, norm_key, norm_key_offset, heads, kv_heads, head_dim, rotary_dim,
                             epsilon, rope_base, scale, position, max_context, dtype, bf16_rounding, keys,
                             keys_offset, values, values_offset, output, output_offset, map);
}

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

namespace {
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

// Rows `start..start + count` (at most kAttentionRowsMax) as a kernel table.
AttentionRows attention_table(const AtlasAttentionRow* rows, uint32_t start, uint32_t count) {
    AttentionRows table = {};
    for (uint32_t r = 0; r < count; ++r) {
        const AtlasAttentionRow& row = rows[start + r];
        table.gated_query[r] = static_cast<const float*>(row.gated_query);
        table.key[r] = static_cast<const float*>(row.key);
        table.value[r] = static_cast<const float*>(row.value);
        table.keys[r] = static_cast<float*>(row.keys);
        table.values[r] = static_cast<float*>(row.values);
        table.output[r] = static_cast<float*>(row.output);
        table.position[r] = row.position;
    }
    return table;
}
}  // namespace

extern "C" int32_t atlas_hip_grouped_attention_rows_v1(
    const AtlasAttentionRow* rows, uint32_t used, const void* norm_query, uint64_t norm_query_offset,
    const void* norm_key, uint64_t norm_key_offset, uint64_t heads, uint64_t kv_heads, uint64_t head_dim,
    uint64_t rotary_dim, float epsilon, float rope_base, float scale, uint64_t max_context, uint32_t dtype,
    uint32_t bf16_rounding) {
    if (!attention_rows_valid(rows, used, norm_query, norm_query_offset, norm_key, norm_key_offset, heads, kv_heads,
                              head_dim, rotary_dim, epsilon, rope_base, scale, max_context, dtype, bf16_rounding)) {
        return atlas_q4_invalid();
    }
    const unsigned char* nq = atlas_bytes_at(norm_query, norm_query_offset);
    const unsigned char* nk = atlas_bytes_at(norm_key, norm_key_offset);
    for (uint32_t start = 0; start < used; start += kAttentionRowsMax) {
        const uint32_t count = used - start < kAttentionRowsMax ? used - start : kAttentionRowsMax;
        const AttentionRows table = attention_table(rows, start, count);
        // The indexer append writes only the indexer's state and reads keys the caller keeps until this launch.
        const int32_t attended =
            ATLAS_HIP_FLOW_BESIDE("append_keys", attend_rows, dim3(static_cast<uint32_t>(heads), count),
                                  dim3(atlas_q4_threads), 0, nullptr, table, nq, nk, heads, kv_heads, head_dim,
                                  rotary_dim, epsilon, rope_base, scale, dtype, bf16_rounding);
        if (attended != 0) return attended;
    }
    return 0;
}

// Tokens of one sequence at consecutive positions against its one cache: per chunk of rows, one launch writes every
// token's cache row, the next attends each token over rows `0..=position`. Equal to one-token calls in row order.
extern "C" int32_t atlas_hip_grouped_attention_sequence_v1(
    const AtlasAttentionRow* rows, uint32_t used, const void* norm_query, uint64_t norm_query_offset,
    const void* norm_key, uint64_t norm_key_offset, uint64_t heads, uint64_t kv_heads, uint64_t head_dim,
    uint64_t rotary_dim, float epsilon, float rope_base, float scale, uint64_t max_context, uint32_t dtype,
    uint32_t bf16_rounding) {
    if (!attention_rows_valid(rows, used, norm_query, norm_query_offset, norm_key, norm_key_offset, heads, kv_heads,
                              head_dim, rotary_dim, epsilon, rope_base, scale, max_context, dtype, bf16_rounding)) {
        return atlas_q4_invalid();
    }
    for (uint32_t n = 1; n < used; ++n) {
        if (rows[n].keys != rows[0].keys || rows[n].values != rows[0].values ||
            rows[n].position != rows[0].position + n) {
            return atlas_q4_invalid();
        }
    }
    const unsigned char* nq = atlas_bytes_at(norm_query, norm_query_offset);
    const unsigned char* nk = atlas_bytes_at(norm_key, norm_key_offset);
    for (uint32_t start = 0; start < used; start += kAttentionRowsMax) {
        const uint32_t count = used - start < kAttentionRowsMax ? used - start : kAttentionRowsMax;
        const AttentionRows table = attention_table(rows, start, count);
        // Beside the indexer append for the same reason as `attend_rows`.
        const int32_t written =
            ATLAS_HIP_FLOW_BESIDE("append_sequence", write_sequence_keys, dim3(static_cast<uint32_t>(kv_heads), count),
                                  dim3(atlas_q4_threads), 0, nullptr, table, nk, kv_heads, head_dim, rotary_dim,
                                  epsilon, rope_base, dtype, bf16_rounding);
        if (written != 0) return written;
        const int32_t attended =
            shares_heads(table.keys[0], heads, kv_heads, head_dim, rows[start + count - 1u].position + 1u)
                ? ATLAS_HIP_FLOW((attend_sequence_heads<kHeadsPerBlock>),
                                 dim3(static_cast<uint32_t>(heads / kHeadsPerBlock), count), dim3(atlas_q4_threads), 0,
                                 nullptr, table, nq, nk, heads, kv_heads, head_dim, rotary_dim, epsilon, rope_base,
                                 scale, dtype, bf16_rounding)
                : ATLAS_HIP_FLOW(attend_sequence, dim3(static_cast<uint32_t>(heads), count), dim3(atlas_q4_threads), 0,
                                 nullptr, table, nq, nk, heads, kv_heads, head_dim, rotary_dim, epsilon, rope_base,
                                 scale, dtype, bf16_rounding);
        if (attended != 0) return attended;
    }
    return 0;
}

// One row's group list for atlas_hip_grouped_attention_selected_sequence_v1; the pointer already offset.
struct AtlasAttentionSelection {
    const void* groups;
    uint64_t count;
    uint64_t tail_start;
};

namespace {
// `attend_sequence` with each token attending its own selected groups and tail, as `attend<true>` does.
__global__ void attend_sequence_selected(FlowGate gate, AttentionRows rows, SelectedKeys keys, uint64_t ratio,
                                         const unsigned char* norm_query, const unsigned char* norm_key,
                                         uint64_t heads, uint64_t kv_heads, uint64_t head_dim, uint64_t rotary,
                                         float epsilon, float base, float scale, uint32_t dtype, uint32_t bf16) {
    atlas_flow_wait(gate);
    const uint32_t r = blockIdx.y;
    const KeyMap map{keys.groups[r], keys.selected[r], ratio, keys.tail_start[r]};
    const uint64_t length = map.selected + (rows.position[r] + 1u - map.tail_start);
    attend_body<true, false>(rows.gated_query[r], rows.key[r], rows.value[r], norm_query, norm_key, rows.keys[r],
                             rows.values[r], heads, kv_heads, head_dim, rotary, epsilon, base,
                             static_cast<float>(rows.position[r]), rows.position[r], scale, length, dtype, bf16, map,
                             rows.output[r], blockIdx.x);
    atlas_flow_done(gate);
}
}  // namespace

// `atlas_hip_grouped_attention_sequence_v1` under the indexer limit: token `n` attends `selections[n]`, whose groups
// all lie at or before its own position, so the cache rows of later tokens written first are never read.
extern "C" int32_t atlas_hip_grouped_attention_selected_sequence_v1(
    const AtlasAttentionRow* rows, const AtlasAttentionSelection* selections, uint32_t used, uint64_t ratio,
    const void* norm_query, uint64_t norm_query_offset, const void* norm_key, uint64_t norm_key_offset,
    uint64_t heads, uint64_t kv_heads, uint64_t head_dim, uint64_t rotary_dim, float epsilon, float rope_base,
    float scale, uint64_t max_context, uint32_t dtype, uint32_t bf16_rounding) {
    if (!attention_rows_valid(rows, used, norm_query, norm_query_offset, norm_key, norm_key_offset, heads, kv_heads,
                              head_dim, rotary_dim, epsilon, rope_base, scale, max_context, dtype, bf16_rounding) ||
        selections == nullptr || ratio == 0u) {
        return atlas_q4_invalid();
    }
    for (uint32_t n = 0; n < used; ++n) {
        const AtlasAttentionSelection& s = selections[n];
        if (rows[n].keys != rows[0].keys || rows[n].values != rows[0].values ||
            rows[n].position != rows[0].position + n || s.groups == nullptr || s.count == 0u ||
            s.count > UINT64_MAX / ratio || s.tail_start % ratio != 0u || s.count * ratio > s.tail_start ||
            s.tail_start > rows[n].position + 1u) {
            return atlas_q4_invalid();
        }
    }
    const unsigned char* nq = atlas_bytes_at(norm_query, norm_query_offset);
    const unsigned char* nk = atlas_bytes_at(norm_key, norm_key_offset);
    for (uint32_t start = 0; start < used; start += kAttentionRowsMax) {
        const uint32_t count = used - start < kAttentionRowsMax ? used - start : kAttentionRowsMax;
        const AttentionRows table = attention_table(rows, start, count);
        SelectedKeys lists = {};
        uint64_t longest = 0;
        for (uint32_t r = 0; r < count; ++r) {
            const AtlasAttentionSelection& s = selections[start + r];
            lists.groups[r] = static_cast<const uint32_t*>(s.groups);
            lists.selected[r] = s.count * ratio;
            lists.tail_start[r] = s.tail_start;
            const uint64_t length = lists.selected[r] + (rows[start + r].position + 1u - s.tail_start);
            longest = length > longest ? length : longest;
        }
        const int32_t written =
            ATLAS_HIP_FLOW(write_sequence_keys, dim3(static_cast<uint32_t>(kv_heads), count), dim3(atlas_q4_threads),
                           0, nullptr, table, nk, kv_heads, head_dim, rotary_dim, epsilon, rope_base, dtype,
                           bf16_rounding);
        if (written != 0) return written;
        const int32_t attended =
            shares_heads(table.keys[0], heads, kv_heads, head_dim, longest)
                ? ATLAS_HIP_FLOW((attend_sequence_selected_heads<kHeadsPerBlock>),
                                 dim3(static_cast<uint32_t>(heads / kHeadsPerBlock), count), dim3(atlas_q4_threads), 0,
                                 nullptr, table, lists, ratio, nq, nk, heads, kv_heads, head_dim, rotary_dim, epsilon,
                                 rope_base, scale, dtype, bf16_rounding)
                : ATLAS_HIP_FLOW(attend_sequence_selected, dim3(static_cast<uint32_t>(heads), count),
                                 dim3(atlas_q4_threads), 0, nullptr, table, lists, ratio, nq, nk, heads, kv_heads,
                                 head_dim, rotary_dim, epsilon, rope_base, scale, dtype, bf16_rounding);
        if (attended != 0) return attended;
    }
    return 0;
}

// Whether the split kernels serve a token attending `length` keys: a property of the token and the model's shape only.
extern "C" uint32_t atlas_hip_split_attention_serves_v1(uint64_t length, uint64_t heads, uint64_t kv_heads,
                                                        uint64_t head_dim, uint64_t rotary_dim, uint32_t bf16_rounding,
                                                        const void* keys) {
    return split_serves(length, heads, kv_heads, head_dim, rotary_dim, bf16_rounding, keys) ? 1u : 0u;
}

// Tokens that `atlas_hip_split_attention_serves_v1` accepts, in fast arithmetic. `sequence` says they are consecutive
// tokens of one cache, whose rows are then all written first; otherwise each row has caches of its own. `selections`
// is null without the indexer limit. `scratch` is device memory only these launches use; each waits for all earlier
// ones, so every pass may reuse it.
extern "C" int32_t atlas_hip_split_attention_v1(
    const AtlasAttentionRow* rows, const AtlasAttentionSelection* selections, uint32_t used, uint32_t sequence,
    uint64_t ratio, const void* norm_query, uint64_t norm_query_offset, const void* norm_key,
    uint64_t norm_key_offset, uint64_t heads, uint64_t kv_heads, uint64_t head_dim, uint64_t rotary_dim,
    float epsilon, float rope_base, float scale, uint64_t max_context, uint32_t dtype, uint32_t bf16_rounding,
    void* scratch, uint64_t scratch_bytes) {
    if (!attention_rows_valid(rows, used, norm_query, norm_query_offset, norm_key, norm_key_offset, heads, kv_heads,
                              head_dim, rotary_dim, epsilon, rope_base, scale, max_context, dtype, bf16_rounding) ||
        scratch == nullptr || scratch_bytes < kSplitScratchBytes || sequence > 1u ||
        (selections != nullptr && ratio == 0u)) {
        return atlas_q4_invalid();
    }
    const auto length_of = [&](uint32_t n) {
        const uint64_t end = rows[n].position + 1u;
        return selections == nullptr ? end : selections[n].count * ratio + (end - selections[n].tail_start);
    };
    for (uint32_t n = 0; n < used; ++n) {
        if (selections != nullptr) {
            const AtlasAttentionSelection& s = selections[n];
            if (s.groups == nullptr || s.count == 0u || s.count > UINT64_MAX / ratio || s.tail_start % ratio != 0u ||
                s.count * ratio > s.tail_start || s.tail_start > rows[n].position + 1u) {
                return atlas_q4_invalid();
            }
        }
        if (!split_serves(length_of(n), heads, kv_heads, head_dim, rotary_dim, bf16_rounding, rows[n].keys) ||
            (sequence != 0u && (rows[n].keys != rows[0].keys || rows[n].values != rows[0].values ||
                                rows[n].position != rows[0].position + n))) {
            return atlas_q4_invalid();
        }
    }
    const unsigned char* nq = static_cast<const unsigned char*>(norm_query) + norm_query_offset;
    const unsigned char* nk = static_cast<const unsigned char*>(norm_key) + norm_key_offset;
    const uint32_t kv = static_cast<uint32_t>(kv_heads);
    float* records = static_cast<float*>(scratch);
    for (uint32_t start = 0; start < used; start += kAttentionRowsMax) {
        const uint32_t count = used - start < kAttentionRowsMax ? used - start : kAttentionRowsMax;
        SplitRows a = {};
        a.rows = attention_table(rows, start, count);
        uint32_t columns = 0;
        for (uint32_t r = 0; r < count; ++r) {
            const uint64_t length = length_of(start + r);
            a.length[r] = static_cast<uint32_t>(length);
            a.parts[r] = split_parts(length);
            columns = a.parts[r] > columns ? a.parts[r] : columns;
            if (selections != nullptr) {
                const AtlasAttentionSelection& s = selections[start + r];
                a.lists.groups[r] = static_cast<const uint32_t*>(s.groups);
                a.lists.selected[r] = s.count * ratio;
                a.lists.tail_start[r] = s.tail_start;
            }
            const SplitAngles& angles = split_angles(rows[start + r].position, rope_base);
            std::memcpy(a.cosine[r], angles.cosine, sizeof angles.cosine);
            std::memcpy(a.sine[r], angles.sine, sizeof angles.sine);
        }
        if (sequence != 0u) {
            const int32_t written =
                ATLAS_HIP_FLOW(write_sequence_keys, dim3(kv, count), dim3(atlas_q4_threads), 0, nullptr, a.rows, nk,
                               kv_heads, head_dim, rotary_dim, epsilon, rope_base, dtype, bf16_rounding);
            if (written != 0) return written;
        }
        const uint32_t writes = 1u - sequence;
        const dim3 grid(kv, columns + writes, count);
        const int32_t summed =
            selections != nullptr
                ? ATLAS_HIP_FLOW(split_attention<true>, grid, dim3(atlas_q4_threads), 0, nullptr, a, columns, writes,
                                 nq, nk, kv_heads, ratio, epsilon, rope_base, scale, dtype, records)
                : ATLAS_HIP_FLOW(split_attention<false>, grid, dim3(atlas_q4_threads), 0, nullptr, a, columns, writes,
                                 nq, nk, kv_heads, ratio, epsilon, rope_base, scale, dtype, records);
        if (summed != 0) return summed;
        const int32_t joined = ATLAS_HIP_FLOW(split_attention_join, dim3(static_cast<uint32_t>(heads), count),
                                              dim3(atlas_q4_threads), 0, nullptr, a, records);
        if (joined != 0) return joined;
    }
    return 0;
}
