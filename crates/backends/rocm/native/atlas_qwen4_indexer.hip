#include "atlas_hip_bridge.h"
#include "atlas_qwen4_common.h"
#include "atlas_qwen4_head.h"
#include "atlas_qwen4_stored.h"

#pragma clang fp contract(off)

// Same arithmetic as the oracle: plain sequential F32 chains, no fused multiply-add.

namespace {
constexpr uint64_t kMaxIndexerDim = 256u;
constexpr uint64_t kMaxIndexerQuery = 1024u;

template <class T>
__device__ inline void append_body(const float* key, const unsigned char* norm, uint64_t head_dim, uint64_t ratio,
                                   uint64_t slot, uint32_t complete, uint64_t rotary, float epsilon, float base,
                                   float start, uint32_t dtype, uint32_t bf16, float* tail, T* pooled_row) {
    __shared__ float x[kMaxIndexerDim];
    __shared__ float inverse;
    const uint64_t j = threadIdx.x;
    if (j < head_dim) tail[slot * head_dim + j] = key[j];
    if (complete == 0u) return;
    if (j < head_dim) {
        float sum = 0.0f;
        for (uint64_t s = 0; s < ratio; ++s) sum = __fadd_rn(sum, tail[s * head_dim + j]);
        x[j] = atlas_q4_round(__fdiv_rn(sum, static_cast<float>(ratio)), bf16);
    }
    head_norm(x, &inverse, norm, head_dim, epsilon, dtype, bf16);
    rotate(x, rotary, base, start, bf16);
    // The pooled key is rounded by `head_norm` and `rotate`, so it is exact in either element type.
    if (j < head_dim) atlas_q4_store(pooled_row + j, x[j]);
}

template <class T>
__global__ void append_key(FlowGate gate, const float* key, const unsigned char* norm, uint64_t head_dim,
                           uint64_t ratio, uint64_t slot, uint32_t complete, uint64_t rotary, float epsilon,
                           float base, float start, uint32_t dtype, uint32_t bf16, float* tail, T* pooled_row) {
    atlas_flow_wait(gate);
    append_body(key, norm, head_dim, ratio, slot, complete, rotary, epsilon, base, start, dtype, bf16, tail,
                pooled_row);
    atlas_flow_done(gate);
}

constexpr uint32_t kAppendRowsMax = 16u;

// Up to kAppendRowsMax keys of distinct sequences: block x runs key x into its own tail and pooled rows.
struct AppendRows {
    const float* key[kAppendRowsMax];
    float* tail[kAppendRowsMax];
    void* pooled[kAppendRowsMax];  // stored rows: each kernel casts them to its element type
    uint64_t position[kAppendRowsMax];
};

template <class T>
__global__ void append_keys(FlowGate gate, AppendRows rows, const unsigned char* norm, uint64_t head_dim,
                            uint64_t ratio, uint64_t rotary, float epsilon, float base, uint32_t dtype,
                            uint32_t bf16) {
    atlas_flow_wait(gate);
    const uint32_t r = blockIdx.x;
    const uint64_t slot = rows.position[r] % ratio;
    const uint64_t group = rows.position[r] / ratio;
    append_body(rows.key[r], norm, head_dim, ratio, slot, static_cast<uint32_t>(slot + 1u == ratio), rotary, epsilon,
                base, static_cast<float>(group * ratio), dtype, bf16, rows.tail[r],
                static_cast<T*>(rows.pooled[r]) + group * head_dim);
    atlas_flow_done(gate);
}

// Keys of one sequence at consecutive positions, which share its tail and pooled rows: one block appends rows
// `0..count` in order exactly as `append_keys` appends each.
template <class T>
__global__ void append_sequence(FlowGate gate, AppendRows rows, uint32_t count, const unsigned char* norm,
                                uint64_t head_dim, uint64_t ratio, uint64_t rotary, float epsilon, float base,
                                uint32_t dtype, uint32_t bf16) {
    atlas_flow_wait(gate);
    for (uint32_t r = 0; r < count; ++r) {
        const uint64_t slot = rows.position[r] % ratio;
        const uint64_t group = rows.position[r] / ratio;
        append_body(rows.key[r], norm, head_dim, ratio, slot, static_cast<uint32_t>(slot + 1u == ratio), rotary,
                    epsilon, base, static_cast<float>(group * ratio), dtype, bf16, rows.tail[r],
                    static_cast<T*>(rows.pooled[r]) + group * head_dim);
        __syncthreads();
    }
    atlas_flow_done(gate);
}

// Every query head is normed and rotated exactly as `head_norm` and `rotate` do one, side by side: one thread sums
// each head and one set of angles serves them all. Threads then take one group each; a dot product adds in element
// order, with loads of four key elements that all start before their adds.
template <class T>
__device__ inline void score_body(const float* query, const unsigned char* norm, uint64_t heads, uint64_t head_dim,
                                  uint64_t rotary, float epsilon, float base, float position, uint32_t dtype,
                                  uint32_t bf16, float scale, const T* pooled, uint64_t groups, float* scores) {
    __shared__ float x[kMaxIndexerQuery];
    __shared__ alignas(16) float q[kMaxIndexerQuery];
    __shared__ float inverse[kMaxIndexerQuery];
    __shared__ float cosine[kMaxIndexerDim];
    __shared__ float sine[kMaxIndexerDim];
    const uint32_t t = threadIdx.x;
    const uint64_t length = heads * head_dim;
    for (uint64_t e = t; e < length; e += atlas_q4_threads) x[e] = query[e];
    __syncthreads();
    for (uint64_t h = t; h < heads; h += atlas_q4_threads) {
        float sum = 0.0f;
        for (uint64_t i = 0; i < head_dim; ++i) {
            const float v = x[h * head_dim + i];
            sum = __fadd_rn(sum, __fmul_rn(v, v));
        }
        inverse[h] = __fdiv_rn(1.0f, sqrtf(__fadd_rn(__fdiv_rn(sum, static_cast<float>(head_dim)), epsilon)));
    }
    if (t < rotary) rope_angle(t, rotary, base, position, bf16, cosine[t], sine[t]);
    __syncthreads();
    for (uint64_t e = t; e < length; e += atlas_q4_threads) {
        x[e] = atlas_q4_round(__fmul_rn(__fmul_rn(x[e], inverse[e / head_dim]),
                                        __fadd_rn(1.0f, atlas_q4_weight(norm, e % head_dim, dtype))),
                              bf16);
    }
    __syncthreads();
    const uint64_t half = rotary / 2u;
    for (uint64_t e = t; e < length; e += atlas_q4_threads) {
        const uint64_t i = e % head_dim;
        float value = x[e];
        if (i < rotary) {
            const float rotated = i < half ? -x[e + half] : x[e - half];
            value = atlas_q4_round(__fadd_rn(atlas_q4_round(__fmul_rn(value, cosine[i]), bf16),
                                             atlas_q4_round(__fmul_rn(rotated, sine[i]), bf16)),
                                   bf16);
        }
        q[e] = value;
    }
    __syncthreads();
    const uint64_t g = static_cast<uint64_t>(blockIdx.x) * blockDim.x + t;
    if (g >= groups) return;
    const T* key = pooled + g * head_dim;
    const bool wide = head_dim % 4u == 0u && (reinterpret_cast<uintptr_t>(pooled) & (4u * sizeof(T) - 1u)) == 0u;
    float total = 0.0f;
    for (uint64_t h = 0; h < heads; ++h) {
        float dot = 0.0f;
        if (wide) {
            const float4* q4 = reinterpret_cast<const float4*>(q + h * head_dim);
#pragma unroll 32
            for (uint64_t j = 0; j < head_dim / 4u; ++j) {
                const float4 a = q4[j];
                const float4 b = atlas_q4_load4(key + 4u * j);
                dot = __fadd_rn(dot, __fmul_rn(a.x, b.x));
                dot = __fadd_rn(dot, __fmul_rn(a.y, b.y));
                dot = __fadd_rn(dot, __fmul_rn(a.z, b.z));
                dot = __fadd_rn(dot, __fmul_rn(a.w, b.w));
            }
        } else {
            for (uint64_t j = 0; j < head_dim; ++j) {
                dot = __fadd_rn(dot, __fmul_rn(q[h * head_dim + j], atlas_q4_load(key + j)));
            }
        }
        total = __fadd_rn(total, dot > 0.0f ? dot : 0.0f);
    }
    scores[g] = __fdiv_rn(total, scale);
}

template <class T>
__global__ void score_groups(FlowGate gate, const float* query, const unsigned char* norm, uint64_t heads, uint64_t head_dim,
                             uint64_t rotary, float epsilon, float base, float position, uint32_t dtype, uint32_t bf16,
                             float scale, const T* pooled, uint64_t groups, float* scores) {
    atlas_flow_wait(gate);
    score_body(query, norm, heads, head_dim, rotary, epsilon, base, position, dtype, bf16, scale, pooled, groups,
               scores);
    atlas_flow_done(gate);
}

constexpr uint32_t kScoreRowsMax = 64u;

struct ScoreRows {
    const float* query[kScoreRowsMax];
};

// `score_groups` of up to kScoreRowsMax queries of one sequence at positions `first + y`: block row y scores the
// groups complete at its own position, into row y of `scores`, `stride` floats apart.
template <class T>
__global__ void score_group_rows(FlowGate gate, ScoreRows rows, const unsigned char* norm, uint64_t heads,
                                 uint64_t head_dim, uint64_t rotary, float epsilon, float base, uint64_t first, uint64_t ratio,
                                 uint32_t dtype, uint32_t bf16, float scale, const T* pooled, uint64_t stride,
                                 float* scores) {
    atlas_flow_wait(gate);
    const uint32_t r = blockIdx.y;
    const uint64_t position = first + r;
    score_body(rows.query[r], norm, heads, head_dim, rotary, epsilon, base, static_cast<float>(position), dtype, bf16,
               scale, pooled, (position + 1u) / ratio, scores + r * stride);
    atlas_flow_done(gate);
}

// Larger for a higher score; -0.0 and 0.0 alike, matched by bits so that no compiler folds it away.
__device__ inline uint32_t score_order(float score) {
    uint32_t bits = __builtin_bit_cast(uint32_t, score);
    if (bits == 0x80000000u) bits = 0u;
    return (bits & 0x80000000u) != 0u ? ~bits : bits | 0x80000000u;
}

constexpr uint32_t kSelectFaultNan = 5u;

// Replaces each thread's entry of `tally` with the sum of the entries up to and including it; every thread calls it.
__device__ inline void scan(uint32_t* tally) {
    const uint32_t t = threadIdx.x;
    __syncthreads();
    for (uint32_t step = 1u; step < atlas_q4_threads; step *= 2u) {
        const uint32_t add = t >= step ? tally[t - step] : 0u;
        __syncthreads();
        tally[t] += add;
        __syncthreads();
    }
}

// The indices of the `count` highest of `groups` scores, ties to the lower index, ascending, from one workgroup: a
// radix search over `score_order` for the count-th highest, then each thread writes the chosen of its own slice.
// A NaN score has no rank and raises the fault word; the list still holds `count` indices in range.
__device__ inline void select_body(const FlowGate& gate, const float* scores, uint32_t groups, uint32_t count,
                                   uint32_t* chosen) {
    __shared__ uint32_t tally[atlas_q4_threads];
    __shared__ uint32_t threshold;
    __shared__ uint32_t ties;  // how many scores at the threshold are chosen
    const uint32_t t = threadIdx.x;
    if (t == 0u) {
        threshold = 0u;
        ties = count;
    }
    for (int shift = 24; shift >= 0; shift -= 8) {
        tally[t] = 0u;
        __syncthreads();
        for (uint32_t i = t; i < groups; i += atlas_q4_threads) {
            const uint32_t order = score_order(scores[i]);
            // Only the scores whose bytes above `shift` are the threshold's.
            if ((static_cast<uint64_t>(order ^ threshold) >> (shift + 8)) == 0u) {
                atomicAdd(&tally[(order >> shift) & 255u], 1u);
            }
        }
        // Scanned from the top byte down, entry `255 - b` holds the scores at byte `b` or above.
        __syncthreads();
        const uint32_t own = tally[255u - t];
        __syncthreads();
        tally[t] = own;
        scan(tally);
        if (t == 0u) {
            // The first entry holding `ties` scores, the last one (byte 0) if none does.
            uint32_t low = 0u;
            uint32_t high = 255u;
            while (low < high) {
                const uint32_t middle = (low + high) / 2u;
                if (tally[middle] >= ties) high = middle; else low = middle + 1u;
            }
            if (low != 0u) ties -= tally[low - 1u];
            threshold |= (255u - low) << shift;
        }
        __syncthreads();
    }
    const uint32_t width = (groups + atlas_q4_threads - 1u) / atlas_q4_threads;
    const uint32_t begin = t * width < groups ? t * width : groups;
    const uint32_t end = begin + width < groups ? begin + width : groups;
    uint32_t equal = 0u;
    uint32_t above = 0u;
    for (uint32_t i = begin; i < end; ++i) {
        if (isnan(scores[i])) atlas_flow_raise(gate.fault, kSelectFaultNan);
        const uint32_t order = score_order(scores[i]);
        equal += order == threshold ? 1u : 0u;
        above += order > threshold ? 1u : 0u;
    }
    tally[t] = equal;
    scan(tally);
    const uint32_t before = tally[t] - equal;
    uint32_t take = before < ties ? (ties - before < equal ? ties - before : equal) : 0u;
    __syncthreads();
    tally[t] = above + take;
    const uint32_t chosen_here = above + take;
    scan(tally);
    uint32_t at = tally[t] - chosen_here;
    for (uint32_t i = begin; i < end; ++i) {
        const uint32_t order = score_order(scores[i]);
        if (order > threshold) {
            chosen[at++] = i;
        } else if (order == threshold && take != 0u) {
            chosen[at++] = i;
            --take;
        }
    }
}

__global__ void select_groups(FlowGate gate, const float* scores, uint32_t groups, uint32_t count, uint32_t* chosen) {
    atlas_flow_wait(gate);
    select_body(gate, scores, groups, count, chosen);
    atlas_flow_done(gate);
}

// `select_groups` of the tokens of one sequence at positions `first + x`: block x selects among the groups complete
// at its own position, all of them when they are at most `count`.
__global__ void select_group_rows(FlowGate gate, const float* scores, uint64_t stride, uint64_t first, uint64_t ratio,
                                  uint32_t count, uint32_t* chosen) {
    atlas_flow_wait(gate);
    const uint64_t r = blockIdx.x;
    const uint32_t groups = static_cast<uint32_t>((first + r + 1u) / ratio);
    select_body(gate, scores + r * stride, groups, groups < count ? groups : count, chosen + r * count);
    atlas_flow_done(gate);
}

bool indexer_shape(uint64_t heads, uint64_t head_dim, uint64_t ratio, uint64_t rotary, float epsilon,
                   float base, uint64_t groups, uint64_t position, uint32_t dtype) {
    return heads != 0u && head_dim != 0u && head_dim <= kMaxIndexerDim && heads <= kMaxIndexerQuery / head_dim &&
           ratio != 0u && rotary != 0u && rotary % 2u == 0u && rotary <= head_dim && (dtype == 1u || dtype == 2u) &&
           atlas_positive_finite(epsilon) && std::isfinite(base) && base > 1.0f && position < (1ull << 24) &&
           position / ratio < groups && groups <= UINT64_MAX / head_dim && ratio <= UINT64_MAX / head_dim;
}
}  // namespace

extern "C" int32_t atlas_hip_qwen4_indexer_append_v1(const void* key, uint64_t key_offset, const void* norm,
                                                     uint64_t norm_offset, uint64_t head_dim, uint64_t ratio,
                                                     uint64_t rotary_dim, float epsilon, float rope_base,
                                                     uint64_t groups, uint64_t position, uint32_t dtype,
                                                     uint32_t bf16_rounding, void* tail, uint64_t tail_offset,
                                                     void* pooled, uint64_t pooled_offset) {
    if (!indexer_shape(1u, head_dim, ratio, rotary_dim, epsilon, rope_base, groups, position, dtype)) {
        return atlas_q4_invalid();
    }
    const uint64_t element = dtype == 1u ? 4u : 2u;
    if (!atlas_q4_valid_span(key, key_offset, head_dim, 4u) ||
        !atlas_q4_valid_span(norm, norm_offset, head_dim, element) ||
        !atlas_q4_valid_span(tail, tail_offset, ratio * head_dim, 4u) ||
        !atlas_q4_valid_span(pooled, pooled_offset, groups * head_dim, atlas_q4_stored_bytes(bf16_rounding))) {
        return atlas_q4_invalid();
    }
    const uint64_t slot = position % ratio;
    const uint64_t group = position / ratio;
    return atlas_q4_with_stored(bf16_rounding, [&](auto zero) -> int32_t {
        using T = decltype(zero);
        return ATLAS_HIP_FLOW(append_key<T>, dim3(1u), dim3(atlas_q4_threads), 0, nullptr,
                              atlas_input_at(key, key_offset), atlas_bytes_at(norm, norm_offset), head_dim, ratio,
                              slot, static_cast<uint32_t>(slot + 1u == ratio), rotary_dim, epsilon, rope_base,
                              static_cast<float>(group * ratio), dtype, bf16_rounding,
                              atlas_output_at(tail, tail_offset),
                              reinterpret_cast<T*>(atlas_output_at(pooled, pooled_offset)) + group * head_dim);
    });
}

extern "C" int32_t atlas_hip_qwen4_indexer_score_v1(const void* query, uint64_t query_offset, const void* norm,
                                                    uint64_t norm_offset, uint64_t heads, uint64_t head_dim,
                                                    uint64_t ratio, uint64_t rotary_dim, float epsilon,
                                                    float rope_base, uint64_t groups, uint64_t position,
                                                    uint32_t dtype, uint32_t bf16_rounding, const void* pooled,
                                                    uint64_t pooled_offset, void* scores, uint64_t scores_offset) {
    if (!indexer_shape(heads, head_dim, ratio, rotary_dim, epsilon, rope_base, groups, position, dtype)) {
        return atlas_q4_invalid();
    }
    const uint64_t complete = (position + 1u) / ratio;
    const uint64_t element = dtype == 1u ? 4u : 2u;
    if (complete == 0u || !atlas_q4_valid_span(query, query_offset, heads * head_dim, 4u) ||
        !atlas_q4_valid_span(norm, norm_offset, head_dim, element) ||
        !atlas_q4_valid_span(pooled, pooled_offset, groups * head_dim, atlas_q4_stored_bytes(bf16_rounding)) ||
        !atlas_q4_valid_span(scores, scores_offset, groups, 4u)) {
        return atlas_q4_invalid();
    }
    const float scale = static_cast<float>(sqrt(static_cast<double>(head_dim)));
    const uint64_t blocks = (complete + atlas_q4_threads - 1u) / atlas_q4_threads;
    return atlas_q4_with_stored(bf16_rounding, [&](auto zero) -> int32_t {
        using T = decltype(zero);
        return ATLAS_HIP_FLOW(score_groups<T>, dim3(static_cast<uint32_t>(blocks)), dim3(atlas_q4_threads), 0, nullptr,
                              atlas_input_at(query, query_offset), atlas_bytes_at(norm, norm_offset), heads, head_dim,
                              rotary_dim, epsilon, rope_base, static_cast<float>(position), dtype, bf16_rounding, scale,
                              reinterpret_cast<const T*>(atlas_input_at(pooled, pooled_offset)), complete,
                              atlas_output_at(scores, scores_offset));
    });
}

extern "C" int32_t atlas_hip_qwen4_indexer_select_v1(const void* scores, uint64_t scores_offset, uint64_t groups,
                                                     uint64_t count, void* chosen, uint64_t chosen_offset) {
    if (count == 0u || count > groups || groups >= (1ull << 24) ||
        !atlas_q4_valid_span(scores, scores_offset, groups, 4u) ||
        !atlas_q4_valid_span(chosen, chosen_offset, count, 4u)) {
        return atlas_q4_invalid();
    }
    return ATLAS_HIP_FLOW(select_groups, dim3(1u), dim3(atlas_q4_threads), 0, nullptr,
                          atlas_input_at(scores, scores_offset), static_cast<uint32_t>(groups),
                          static_cast<uint32_t>(count),
                          reinterpret_cast<uint32_t*>(atlas_output_at(chosen, chosen_offset)));
}

// `atlas_hip_qwen4_indexer_score_v1` of the queries (pointers already offset) of one sequence at positions
// `first, first + 1, ...`, row `r` into `scores + r * groups`.
extern "C" int32_t atlas_hip_qwen4_indexer_score_sequence_v1(
    const void* const* queries, uint32_t used, const void* norm, uint64_t norm_offset, uint64_t heads,
    uint64_t head_dim, uint64_t ratio, uint64_t rotary_dim, float epsilon, float rope_base, uint64_t groups,
    uint64_t first, uint32_t dtype, uint32_t bf16_rounding, const void* pooled, uint64_t pooled_offset, void* scores,
    uint64_t scores_offset) {
    const uint64_t element = dtype == 1u ? 4u : 2u;
    if (queries == nullptr || used == 0u || first >= (1ull << 24) || ratio == 0u || (first + 1u) / ratio == 0u ||
        !indexer_shape(heads, head_dim, ratio, rotary_dim, epsilon, rope_base, groups, first + used - 1u, dtype) ||
        !atlas_q4_valid_span(norm, norm_offset, head_dim, element) ||
        !atlas_q4_valid_span(pooled, pooled_offset, groups * head_dim, atlas_q4_stored_bytes(bf16_rounding)) ||
        !atlas_q4_valid_span(scores, scores_offset, used * groups, 4u)) {
        return atlas_q4_invalid();
    }
    for (uint32_t n = 0; n < used; ++n) {
        if (queries[n] == nullptr) return atlas_q4_invalid();
    }
    const float scale = static_cast<float>(sqrt(static_cast<double>(head_dim)));
    for (uint32_t start = 0; start < used; start += kScoreRowsMax) {
        const uint32_t count = used - start < kScoreRowsMax ? used - start : kScoreRowsMax;
        ScoreRows table = {};
        for (uint32_t r = 0; r < count; ++r) table.query[r] = static_cast<const float*>(queries[start + r]);
        const uint64_t most = (first + start + count) / ratio;
        const uint64_t blocks = (most + atlas_q4_threads - 1u) / atlas_q4_threads;
        const int32_t status = atlas_q4_with_stored(bf16_rounding, [&](auto zero) -> int32_t {
            using T = decltype(zero);
            return ATLAS_HIP_FLOW(score_group_rows<T>, dim3(static_cast<uint32_t>(blocks), count),
                                  dim3(atlas_q4_threads), 0, nullptr, table, atlas_bytes_at(norm, norm_offset), heads,
                                  head_dim, rotary_dim, epsilon, rope_base, first + start, ratio, dtype, bf16_rounding,
                                  scale, reinterpret_cast<const T*>(atlas_input_at(pooled, pooled_offset)), groups,
                                  atlas_output_at(scores, scores_offset) + start * groups);
        });
        if (status != 0) return status;
    }
    return 0;
}

// `atlas_hip_qwen4_indexer_select_v1` of `rows` tokens of one sequence at positions `first, first + 1, ...`: row `r`
// takes the best `count` of the `(first + r + 1) / ratio` scores at `scores + r * groups`, or all of them when there
// are fewer, into `chosen + r * count`.
extern "C" int32_t atlas_hip_qwen4_indexer_select_sequence_v1(const void* scores, uint64_t scores_offset,
                                                              uint64_t groups, uint64_t ratio, uint64_t first,
                                                              uint32_t rows, uint64_t count, void* chosen,
                                                              uint64_t chosen_offset) {
    if (rows == 0u || ratio == 0u || first >= (1ull << 24) || (first + 1u) / ratio == 0u ||
        (first + rows) / ratio > groups || groups >= (1ull << 24) || count == 0u || count > groups ||
        !atlas_q4_valid_span(scores, scores_offset, rows * groups, 4u) ||
        !atlas_q4_valid_span(chosen, chosen_offset, rows * count, 4u)) {
        return atlas_q4_invalid();
    }
    return ATLAS_HIP_FLOW(select_group_rows, dim3(rows), dim3(atlas_q4_threads), 0, nullptr,
                          atlas_input_at(scores, scores_offset), groups, first, ratio, static_cast<uint32_t>(count),
                          reinterpret_cast<uint32_t*>(atlas_output_at(chosen, chosen_offset)));
}

// One key for atlas_hip_qwen4_indexer_append_rows_v1 and _sequence_v1; pointers already offset.
struct AtlasIndexerAppendRow {
    const void* key;
    void* tail;
    void* pooled;
    uint64_t position;
};

namespace {
// Whether the shared arguments and every row of an append rows call are valid.
bool append_rows_valid(const AtlasIndexerAppendRow* rows, uint32_t used, const void* norm, uint64_t norm_offset,
                       uint64_t head_dim, uint64_t ratio, uint64_t rotary_dim, float epsilon, float rope_base,
                       uint64_t groups, uint32_t dtype) {
    const uint64_t element = dtype == 1u ? 4u : 2u;
    if (rows == nullptr || used == 0u || !atlas_q4_valid_span(norm, norm_offset, head_dim, element)) {
        return false;
    }
    for (uint32_t n = 0; n < used; ++n) {
        const AtlasIndexerAppendRow& row = rows[n];
        if (!indexer_shape(1u, head_dim, ratio, rotary_dim, epsilon, rope_base, groups, row.position, dtype) ||
            row.key == nullptr || row.tail == nullptr || row.pooled == nullptr) {
            return false;
        }
    }
    return true;
}

// Rows `start..start + count` (at most kAppendRowsMax) as a kernel table.
AppendRows append_table(const AtlasIndexerAppendRow* rows, uint32_t start, uint32_t count) {
    AppendRows table = {};
    for (uint32_t r = 0; r < count; ++r) {
        const AtlasIndexerAppendRow& row = rows[start + r];
        table.key[r] = static_cast<const float*>(row.key);
        table.tail[r] = static_cast<float*>(row.tail);
        table.pooled[r] = row.pooled;
        table.position[r] = row.position;
    }
    return table;
}
}  // namespace

extern "C" int32_t atlas_hip_qwen4_indexer_append_rows_v1(const AtlasIndexerAppendRow* rows, uint32_t used,
                                                          const void* norm, uint64_t norm_offset, uint64_t head_dim,
                                                          uint64_t ratio, uint64_t rotary_dim, float epsilon,
                                                          float rope_base, uint64_t groups, uint32_t dtype,
                                                          uint32_t bf16_rounding) {
    if (!append_rows_valid(rows, used, norm, norm_offset, head_dim, ratio, rotary_dim, epsilon, rope_base, groups,
                           dtype)) {
        return atlas_q4_invalid();
    }
    for (uint32_t start = 0; start < used; start += kAppendRowsMax) {
        const uint32_t count = used - start < kAppendRowsMax ? used - start : kAppendRowsMax;
        const AppendRows table = append_table(rows, start, count);
        const int32_t status = atlas_q4_with_stored(bf16_rounding, [&](auto zero) -> int32_t {
            using T = decltype(zero);
            return ATLAS_HIP_FLOW(append_keys<T>, dim3(count), dim3(atlas_q4_threads), 0, nullptr, table,
                                  atlas_bytes_at(norm, norm_offset), head_dim, ratio, rotary_dim, epsilon, rope_base,
                                  dtype, bf16_rounding);
        });
        if (status != 0) return status;
    }
    return 0;
}

// Keys of one sequence at consecutive positions into its one tail and pooled keys, in row order; equal to
// one-key calls in row order.
extern "C" int32_t atlas_hip_qwen4_indexer_append_sequence_v1(const AtlasIndexerAppendRow* rows, uint32_t used,
                                                              const void* norm, uint64_t norm_offset,
                                                              uint64_t head_dim, uint64_t ratio, uint64_t rotary_dim,
                                                              float epsilon, float rope_base, uint64_t groups,
                                                              uint32_t dtype, uint32_t bf16_rounding) {
    if (!append_rows_valid(rows, used, norm, norm_offset, head_dim, ratio, rotary_dim, epsilon, rope_base, groups,
                           dtype)) {
        return atlas_q4_invalid();
    }
    for (uint32_t n = 1; n < used; ++n) {
        if (rows[n].tail != rows[0].tail || rows[n].pooled != rows[0].pooled ||
            rows[n].position != rows[0].position + n) {
            return atlas_q4_invalid();
        }
    }
    for (uint32_t start = 0; start < used; start += kAppendRowsMax) {
        const uint32_t count = used - start < kAppendRowsMax ? used - start : kAppendRowsMax;
        const AppendRows table = append_table(rows, start, count);
        const int32_t status = atlas_q4_with_stored(bf16_rounding, [&](auto zero) -> int32_t {
            using T = decltype(zero);
            return ATLAS_HIP_FLOW(append_sequence<T>, dim3(1u), dim3(atlas_q4_threads), 0, nullptr, table, count,
                                  atlas_bytes_at(norm, norm_offset), head_dim, ratio, rotary_dim, epsilon, rope_base,
                                  dtype, bf16_rounding);
        });
        if (status != 0) return status;
    }
    return 0;
}
