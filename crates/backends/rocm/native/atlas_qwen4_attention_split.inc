// Attention with its sums split over parts of the context, for fast arithmetic only. One block per (kv head, part)
// scores its keys against the kv head's eight queries and sums their values; a second launch adds the parts.
//
// The parts follow from the token's own key count alone, and every entry (one token, rows of streams, a sequence,
// with or without the indexer limit) runs this one kernel. A token's bits therefore depend neither on the tokens it
// shares a launch with nor on how its prompt was cut. Intermediate values are not rounded to BF16, only the output
// is. The cache row is written by the exact arithmetic (`sequence_key`), so later reads see the same floats. Only
// BF16 rounding is served, so the cached rows are 2-byte.

constexpr uint32_t kSplitDim = 256u;     // head dimension served, one thread per element
constexpr uint32_t kSplitRotary = 64u;   // rotary dimension served
constexpr uint32_t kSplitPairs = kSplitRotary / 2u;
constexpr uint32_t kSplitQueries = 8u;   // query heads per kv head
constexpr uint32_t kSplitKvHeads = 2u;   // most kv heads served
constexpr uint32_t kSplitLanes = 2u;     // threads sharing one key row
constexpr uint32_t kSplitQuads = 16u;    // key quads loaded together; 64 spilled registers and lost the whole gain
constexpr uint32_t kSplitValues = 32u;   // value loads issued together
constexpr uint32_t kSplitTail = 8u;      // likewise for what is left of a part
constexpr uint32_t kSplitPartsMax = 64u;
constexpr uint32_t kSplitPartKeys = 256u;
constexpr uint64_t kSplitFirst = 192u;   // shorter contexts are faster on the exact kernel
constexpr uint64_t kSplitLast = static_cast<uint64_t>(kSplitPartsMax) * kSplitPartKeys;
// A part's record: its maximum, its weight total, two unused, then one value sum per element.
constexpr uint32_t kSplitRecord = kSplitDim + 4u;
constexpr uint64_t kSplitScratchBytes = static_cast<uint64_t>(kAttentionRowsMax) * kSplitKvHeads * kSplitQueries *
                                        kSplitPartsMax * kSplitRecord * sizeof(float);
static_assert(kSplitScratchBytes == 17039360u, "SPLIT_ATTENTION_SCRATCH_BYTES in split.rs");

// The parts of a context of `length` keys. Changing this changes fast-mode bits.
constexpr uint32_t split_parts(uint64_t length) {
    return length < 512u ? 8u : length < 1024u ? 16u : length <= 2052u ? 32u : kSplitPartsMax;
}

// The rows of one launch, with what the host knows about each.
struct SplitRows {
    AttentionRows rows;
    SelectedKeys lists;  // null groups = every earlier position
    uint32_t length[kAttentionRowsMax];
    uint32_t parts[kAttentionRowsMax];
    // BF16 bits of each row's rotation, which would otherwise cost every block double-precision functions.
    uint16_t cosine[kAttentionRowsMax][kSplitPairs];
    uint16_t sine[kAttentionRowsMax][kSplitPairs];
};

__device__ __forceinline__ float split_add(float a, float b) { return __fadd_rn(a, b); }
__device__ __forceinline__ float split_max(float a, float b) { return fmaxf(a, b); }

// Reduces each v[j] over the block in a fixed tree; every thread gets the result.
template <uint32_t N, class F>
__device__ __forceinline__ void split_reduce(float (&v)[N], float (*waves)[8], F f) {
#pragma unroll
    for (uint32_t j = 0; j < N; ++j) {
#pragma unroll
        for (int s = 1; s < 32; s <<= 1) v[j] = f(v[j], lane_xor(v[j], static_cast<uint32_t>(s)));
        if (threadIdx.x % 32u == 0u) waves[j][threadIdx.x / 32u] = v[j];
    }
    __syncthreads();
#pragma unroll
    for (uint32_t j = 0; j < N; ++j) {
        float a = waves[j][0];
#pragma unroll
        for (uint32_t i = 1; i < 8u; ++i) a = f(a, waves[j][i]);
        v[j] = a;
    }
    __syncthreads();
}

// Part `part` of kv head `kh` for row `r`.
template <bool kSelected>
__device__ __forceinline__ void split_part(const SplitRows& a, uint32_t r, uint32_t kh, uint32_t part,
                                           const unsigned char* norm_query, const unsigned char* norm_key,
                                           uint64_t kv_heads, uint64_t ratio, float epsilon, float scale,
                                           uint32_t dtype, float* records) {
    __shared__ alignas(16) float q[kSplitQueries + 1u][kSplitDim];  // the queries, then the token's own key
    __shared__ float waves[kSplitQueries + 1u][8];
    __shared__ alignas(16) float weight[kSplitPartKeys + 1u][kSplitQueries];
    __shared__ uint32_t resolved[kSplitPartKeys + 1u];
    constexpr uint32_t Q = kSplitQueries;
    const uint32_t t = threadIdx.x;
    const float* gated_query = a.rows.gated_query[r];
    const float* own_value = a.rows.value[r] + kh * kSplitDim;
    const uint16_t* keys = static_cast<const uint16_t*>(a.rows.keys[r]) + kh * kSplitDim;
    const uint16_t* values = static_cast<const uint16_t*>(a.rows.values[r]) + kh * kSplitDim;
    const uint64_t stride = kv_heads * kSplitDim;
    float x[Q + 1u];
    float square[Q + 1u];
#pragma unroll
    for (uint32_t h = 0; h < Q; ++h) x[h] = gated_query[(kh * Q + h) * 2u * kSplitDim + t];
    x[Q] = a.rows.key[r][kh * kSplitDim + t];
#pragma unroll
    for (uint32_t h = 0; h <= Q; ++h) square[h] = __fmul_rn(x[h], x[h]);
    split_reduce(square, waves, split_add);
    const float query_weight = 1.0f + atlas_q4_weight(norm_query, t, dtype);
    const float key_weight = 1.0f + atlas_q4_weight(norm_key, t, dtype);
#pragma unroll
    for (uint32_t h = 0; h <= Q; ++h) {
        x[h] = x[h] / sqrtf(square[h] / static_cast<float>(kSplitDim) + epsilon) * (h < Q ? query_weight : key_weight);
        q[h][t] = x[h];
    }
    __syncthreads();
    if (t < kSplitRotary) {
        const float c = __uint_as_float(static_cast<uint32_t>(a.cosine[r][t % kSplitPairs]) << 16);
        const float s = __uint_as_float(static_cast<uint32_t>(a.sine[r][t % kSplitPairs]) << 16);
#pragma unroll
        for (uint32_t h = 0; h <= Q; ++h) x[h] = rope_value(q[h], t, kSplitRotary, c, s, 0u);
    }
    __syncthreads();
    if (t < kSplitRotary) {
#pragma unroll
        for (uint32_t h = 0; h <= Q; ++h) q[h][t] = x[h];
    }
    const uint32_t length = a.length[r];
    const uint32_t parts = a.parts[r];
    const uint32_t from = length * part / parts;
    const uint32_t n = length * (part + 1u) / parts - from;
    // The token's own key can only be the last one: groups are ascending and the tail follows them. Under the limit
    // it is missing when the token completes a group that was not selected. Its cache row may be written while this
    // runs, so it is never read.
    const KeyMap map{a.lists.groups[r], a.lists.selected[r], ratio, a.lists.tail_start[r]};
    const bool own = part + 1u == parts && key_row<kSelected>(map, length - 1u) == a.rows.position[r];
    const uint32_t cached = own ? n - 1u : n;
    float m[Q];
#pragma unroll
    for (uint32_t h = 0; h < Q; ++h) m[h] = own ? __fmul_rn(x[h], x[Q]) : 0.0f;
    if (own) {
        split_reduce(m, waves, split_add);
        if (t == 0u) {
#pragma unroll
            for (uint32_t h = 0; h < Q; ++h) weight[cached][h] = __fmul_rn(m[h], scale);
        }
    } else {
        __syncthreads();
    }
#pragma unroll
    for (uint32_t h = 0; h < Q; ++h) m[h] = -INFINITY;
    for (uint32_t item = t; item < cached * kSplitLanes; item += atlas_q4_threads) {
        const uint32_t i = item / kSplitLanes;
        const uint32_t lane = item % kSplitLanes;
        const uint32_t first = lane * (kSplitDim / 4u / kSplitLanes);
        const uint32_t row = static_cast<uint32_t>(key_row<kSelected>(map, from + i));
        if (lane == 0u) resolved[i] = row;
        const uint16_t* quads = keys + row * stride + first * 4u;
        float s[Q];
#pragma unroll
        for (uint32_t h = 0; h < Q; ++h) s[h] = 0.0f;
#pragma nounroll
        for (uint32_t c = 0; c < kSplitDim / 4u / kSplitLanes; c += kSplitQuads) {
            float4 v[kSplitQuads];
#pragma unroll
            for (uint32_t j = 0; j < kSplitQuads; ++j) v[j] = atlas_q4_load4(quads + (c + j) * 4u);
#pragma unroll
            for (uint32_t j = 0; j < kSplitQuads; ++j) {
#pragma unroll
                for (uint32_t h = 0; h < Q; ++h) {
                    const float4 z = reinterpret_cast<const float4*>(q[h])[first + c + j];
                    s[h] = fmaf(v[j].x, z.x, fmaf(v[j].y, z.y, fmaf(v[j].z, z.z, fmaf(v[j].w, z.w, s[h]))));
                }
            }
        }
#pragma unroll
        for (uint32_t h = 0; h < Q; ++h) {
#pragma unroll
            for (uint32_t d = 1; d < kSplitLanes; d <<= 1) s[h] = __fadd_rn(s[h], lane_xor(s[h], d));
            s[h] = __fmul_rn(s[h], scale);
            if (lane == 0u) weight[i][h] = s[h];
            m[h] = fmaxf(m[h], s[h]);
        }
    }
    __syncthreads();
    if (own && t == 0u) {
#pragma unroll
        for (uint32_t h = 0; h < Q; ++h) m[h] = fmaxf(m[h], weight[cached][h]);
    }
    split_reduce(m, waves, split_max);
    float total[Q];
    float sum[Q];
    float base[Q];
#pragma unroll
    for (uint32_t h = 0; h < Q; ++h) {
        total[h] = sum[h] = 0.0f;
        // A part whose scores are all minus infinity weighs nothing beside the others; it must not turn into a NaN.
        base[h] = m[h] == -INFINITY ? 0.0f : m[h];
    }
    for (uint32_t i = t; i < n; i += atlas_q4_threads) {
#pragma unroll
        for (uint32_t h = 0; h < Q; ++h) {
            const float e = __expf(weight[i][h] - base[h]);
            weight[i][h] = e;
            total[h] = __fadd_rn(total[h], e);
        }
    }
    __syncthreads();
    split_reduce(total, waves, split_add);
    const auto take = [&](uint32_t i, float v) {
        const float4 low = reinterpret_cast<const float4*>(weight[i])[0];
        const float4 high = reinterpret_cast<const float4*>(weight[i])[1];
        sum[0] = fmaf(low.x, v, sum[0]);
        sum[1] = fmaf(low.y, v, sum[1]);
        sum[2] = fmaf(low.z, v, sum[2]);
        sum[3] = fmaf(low.w, v, sum[3]);
        sum[4] = fmaf(high.x, v, sum[4]);
        sum[5] = fmaf(high.y, v, sum[5]);
        sum[6] = fmaf(high.z, v, sum[6]);
        sum[7] = fmaf(high.w, v, sum[7]);
    };
    uint32_t i = 0;
    for (; i + kSplitValues <= cached; i += kSplitValues) {
        float v[kSplitValues];
#pragma unroll
        for (uint32_t j = 0; j < kSplitValues; ++j) v[j] = atlas_q4_load(values + resolved[i + j] * stride + t);
#pragma unroll
        for (uint32_t j = 0; j < kSplitValues; ++j) take(i + j, v[j]);
    }
#pragma nounroll
    for (; i + kSplitTail <= cached; i += kSplitTail) {
        float v[kSplitTail];
#pragma unroll
        for (uint32_t j = 0; j < kSplitTail; ++j) v[j] = atlas_q4_load(values + resolved[i + j] * stride + t);
#pragma unroll
        for (uint32_t j = 0; j < kSplitTail; ++j) take(i + j, v[j]);
    }
#pragma nounroll
    for (; i < cached; ++i) take(i, atlas_q4_load(values + resolved[i] * stride + t));
    if (own) take(cached, own_value[t]);
#pragma unroll
    for (uint32_t h = 0; h < Q; ++h) {
        const uint64_t at = (static_cast<uint64_t>(r) * kSplitKvHeads * Q + kh * Q + h) * kSplitPartsMax + part;
        float* record = records + at * kSplitRecord;
        if (t == 0u) {
            record[0] = m[h];
            record[1] = total[h];
        }
        record[4u + t] = sum[h];
    }
}

// Block (kh, part, r). With `writes`, one more column after the parts writes each row's cache row.
template <bool kSelected>
__global__ __launch_bounds__(256) void split_attention(FlowGate gate, SplitRows a, uint32_t columns, uint32_t writes,
                                                       const unsigned char* norm_query,
                                                       const unsigned char* norm_key, uint64_t kv_heads,
                                                       uint64_t ratio, float epsilon, float base, float scale,
                                                       uint32_t dtype, float* records) {
    atlas_flow_wait(gate);
    const uint32_t r = blockIdx.z;
    if (writes != 0u && blockIdx.y == columns) {
        sequence_key<uint16_t>(a.rows, r, blockIdx.x, norm_key, kv_heads, kSplitDim, kSplitRotary, epsilon, base, dtype,
                               1u, gate.fault);
    } else if (blockIdx.y < a.parts[r]) {
        split_part<kSelected>(a, r, blockIdx.x, blockIdx.y, norm_query, norm_key, kv_heads, ratio, epsilon, scale,
                              dtype, records);
    }
    atlas_flow_done(gate);
}

// Block (head, r) scales the head's parts to their common maximum, adds them in part order and gates the result.
__global__ __launch_bounds__(256) void split_attention_join(FlowGate gate, SplitRows a, const float* records) {
    __shared__ float scales[kSplitPartsMax];
    __shared__ float waves[1][8];
    atlas_flow_wait(gate);
    const uint32_t t = threadIdx.x;
    const uint32_t head = blockIdx.x;
    const uint32_t r = blockIdx.y;
    const uint32_t parts = a.parts[r];
    const float* record =
        records + (static_cast<uint64_t>(r) * kSplitKvHeads * kSplitQueries + head) * kSplitPartsMax * kSplitRecord;
    const float mine = t < parts ? record[t * kSplitRecord] : -INFINITY;
    float m[1] = {mine};
    split_reduce(m, waves, split_max);
    float total[1] = {0.0f};
    if (t < parts) {
        scales[t] = __expf(mine - m[0]);
        total[0] = __fmul_rn(scales[t], record[t * kSplitRecord + 1u]);
    }
    split_reduce(total, waves, split_add);
    float sum = 0.0f;
#pragma unroll 8
    for (uint32_t p = 0; p < parts; ++p) sum = fmaf(scales[p], record[p * kSplitRecord + 4u + t], sum);
    const float gate_logit = a.rows.gated_query[r][head * 2u * kSplitDim + kSplitDim + t];
    a.rows.output[r][head * kSplitDim + t] = gated_value(sum / total[0], gate_logit, 1u);
    atlas_flow_done(gate);
}

uint16_t split_bf16(double x) {
    const float value = static_cast<float>(x);
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof bits);
    return static_cast<uint16_t>((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
}

// The rotation `rope_angle` gives position `position`, as BF16 bits. Every layer asks for the same few positions, so
// they are kept: one entry per position modulo the table, tagged with what it holds.
struct SplitAngles {
    uint64_t position = UINT64_MAX;
    float base = 0.0f;
    uint16_t cosine[kSplitPairs];
    uint16_t sine[kSplitPairs];
};

const SplitAngles& split_angles(uint64_t position, float base) {
    constexpr uint64_t kept = 1024u;
    static thread_local std::vector<SplitAngles> table(kept);
    SplitAngles& entry = table[position % kept];
    if (entry.position == position && entry.base == base) return entry;
    for (uint32_t i = 0; i < kSplitPairs; ++i) {
        const float exponent = static_cast<float>(2u * i) / static_cast<float>(kSplitRotary);
        const float frequency = 1.0f / static_cast<float>(std::pow(static_cast<double>(base), static_cast<double>(exponent)));
        const double angle = static_cast<double>(static_cast<float>(position) * frequency);
        entry.cosine[i] = split_bf16(std::cos(angle));
        entry.sine[i] = split_bf16(std::sin(angle));
    }
    entry.position = position;
    entry.base = base;
    return entry;
}

bool split_serves(uint64_t length, uint64_t heads, uint64_t kv_heads, uint64_t head_dim, uint64_t rotary_dim,
                  uint32_t bf16_rounding, const void* keys) {
    return length >= kSplitFirst && length <= kSplitLast && kv_heads <= kSplitKvHeads &&
           heads == kv_heads * kSplitQueries && head_dim == kSplitDim && rotary_dim == kSplitRotary &&
           bf16_rounding == 1u && reinterpret_cast<uintptr_t>(keys) % (4u * sizeof(uint16_t)) == 0u;
}
