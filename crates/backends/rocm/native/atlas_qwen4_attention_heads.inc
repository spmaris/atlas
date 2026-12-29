// `attend_body<kSelected, false>` for N query heads of one kv head and one token in one workgroup: the heads share the
// key and value rows, so each row is read once per block instead of once per head. Every head's float operations and
// their order are those of `attend_body`.

// Query heads per block; 2 measured no faster than one head per block and 8 slower.
constexpr uint32_t kHeadsPerBlock = 4u;
// Positions whose scores a block keeps in LDS. Four heads of them, with the queries and the resolved rows, fit the
// 64 KB a workgroup may use; longer contexts take one head per block.
constexpr uint32_t kHeadsCapacity = 2304u;
// Value loads issued together; 8 measured about the same, 1, 4 and 32 slower.
constexpr uint32_t kHeadsBatch = 16u;

// `score_row4` against N queries, each key element loaded once.
template <uint32_t N, class T>
__device__ inline void score_heads(const T* key_row, const float (*q)[kMaxHeadDim], uint64_t head_dim,
                                   float scale, uint32_t bf16, float (&score)[N]) {
    float dot[N];
#pragma unroll
    for (uint32_t n = 0; n < N; ++n) dot[n] = 0.0f;
#pragma unroll 4
    for (uint64_t i = 0; i < head_dim / 4u; ++i) {
        const float4 k = atlas_q4_load4(key_row + 4u * i);
#pragma unroll
        for (uint32_t n = 0; n < N; ++n) {
            const float4 x = reinterpret_cast<const float4*>(q[n])[i];
            dot[n] = __fadd_rn(dot[n], __fmul_rn(k.x, x.x));
            dot[n] = __fadd_rn(dot[n], __fmul_rn(k.y, x.y));
            dot[n] = __fadd_rn(dot[n], __fmul_rn(k.z, x.z));
            dot[n] = __fadd_rn(dot[n], __fmul_rn(k.w, x.w));
        }
    }
#pragma unroll
    for (uint32_t n = 0; n < N; ++n) {
        score[n] = atlas_q4_round(__fmul_rn(atlas_q4_round(dot[n], bf16), scale), bf16);
    }
}

// Heads `first..first + N`, all of one kv head, for the token at cache row `row`. `head_dim` must be a multiple of
// four, `keys` aligned to four elements and `length` at most `kHeadsCapacity`.
template <class T, uint32_t N, bool kSelected>
__device__ inline void attend_heads_body(const float* gated_query, const float* key, const float* value,
                                         const unsigned char* norm_query, const unsigned char* norm_key,
                                         const T* keys, const T* values, uint64_t heads, uint64_t kv_heads,
                                         uint64_t head_dim, uint64_t rotary, float epsilon, float base, float position,
                                         uint64_t row, float scale, uint64_t length, uint32_t dtype, uint32_t bf16,
                                         KeyMap map, float* output, uint64_t first) {
    static_assert(N * 32u <= atlas_q4_threads, "one wave per head sums its softmax");
    __shared__ alignas(16) float q[N][kMaxHeadDim];
    __shared__ alignas(16) float k[kMaxHeadDim];
    __shared__ alignas(16) float cached[N][kHeadsCapacity];
    __shared__ uint32_t resolved[kSelected ? kHeadsCapacity : 1u];
    __shared__ float chunk[atlas_q4_threads];
    __shared__ float shared_max[N];
    __shared__ float shared_total[N];
    __shared__ float inverse_q[N];
    __shared__ float inverse_k;
    const uint32_t t = threadIdx.x;
    const uint32_t lane = t % 32u;
    const uint32_t wave = t / 32u;
    const uint64_t kh = first / (heads / kv_heads);
    if (t < head_dim) {
#pragma unroll
        for (uint32_t n = 0; n < N; ++n) q[n][t] = gated_query[(first + n) * 2u * head_dim + t];
        k[t] = key[kh * head_dim + t];
    }
    __syncthreads();
    // The serial norm sums run side by side, each query's on its own wave.
    if (lane == 0u && wave < N) inverse_q[wave] = norm_inverse(q[wave], head_dim, epsilon);
    if (t == atlas_q4_threads - 1u) inverse_k = norm_inverse(k, head_dim, epsilon);
    float cosine = 0.0f;
    float sine = 0.0f;
    if (t < rotary) rope_angle(t, rotary, base, position, bf16, cosine, sine);
    __syncthreads();
    float normed_q[N];
    float normed_k = 0.0f;
    if (t < head_dim) {
        const float weight = atlas_q4_weight(norm_query, t, dtype);
#pragma unroll
        for (uint32_t n = 0; n < N; ++n) normed_q[n] = normed_value(q[n][t], inverse_q[n], weight, bf16);
        normed_k = normed_value(k[t], inverse_k, atlas_q4_weight(norm_key, t, dtype), bf16);
    }
    __syncthreads();
    if (t < head_dim) {
#pragma unroll
        for (uint32_t n = 0; n < N; ++n) q[n][t] = normed_q[n];
        k[t] = normed_k;
    }
    __syncthreads();
    float rotated_q[N];
    float rotated_k = 0.0f;
    if (t < rotary) {
#pragma unroll
        for (uint32_t n = 0; n < N; ++n) rotated_q[n] = rope_value(q[n], t, rotary, cosine, sine, bf16);
        rotated_k = rope_value(k, t, rotary, cosine, sine, bf16);
    }
    __syncthreads();
    if (t < rotary) {
#pragma unroll
        for (uint32_t n = 0; n < N; ++n) q[n][t] = rotated_q[n];
        k[t] = rotated_k;
    }
    __syncthreads();
    const uint64_t stride = kv_heads * head_dim;
    if constexpr (kSelected) {
        // Where each position's cache row starts. The token's own row is read from the cache too, which
        // `write_sequence_keys` has filled: testing for it at every load made this kernel a third slower.
        for (uint32_t i = t; i < length; i += atlas_q4_threads) {
            resolved[i] = static_cast<uint32_t>(key_row<kSelected>(map, i) * stride);
        }
        __syncthreads();
    }
    for (uint64_t i = t; i < length; i += atlas_q4_threads) {
        float score[N];
        if constexpr (kSelected) {
            score_heads<N>(keys + resolved[i] + kh * head_dim, q, head_dim, scale, bf16, score);
        } else if (i == row) {
            score_heads<N>(k, q, head_dim, scale, bf16, score);
        } else {
            score_heads<N>(keys + i * stride + kh * head_dim, q, head_dim, scale, bf16, score);
        }
#pragma unroll
        for (uint32_t n = 0; n < N; ++n) cached[n][i] = score[n];
    }
    __syncthreads();
#pragma unroll
    for (uint32_t n = 0; n < N; ++n) {
        float largest = -INFINITY;
        for (uint64_t i = t; i < length; i += atlas_q4_threads) largest = fmaxf(largest, cached[n][i]);
        chunk[t] = largest;
        __syncthreads();
        if (t == 0u) {
            float m = -INFINITY;
            for (uint32_t j = 0; j < atlas_q4_threads; ++j) m = fmaxf(m, chunk[j]);
            shared_max[n] = m;
        }
        __syncthreads();
    }
#pragma unroll
    for (uint32_t n = 0; n < N; ++n) {
        const float maximum = shared_max[n];
        for (uint64_t i = t; i < length; i += atlas_q4_threads) {
            cached[n][i] = atlas_exp_rounded(__fsub_rn(cached[n][i], maximum));
        }
    }
    __syncthreads();
    // Strictly index-order sums, one per wave.
    if (lane == 0u && wave < N) {
        float sum = 0.0f;
        const float4* quads = reinterpret_cast<const float4*>(cached[wave]);
#pragma unroll 8
        for (uint64_t c = 0; c < length / 4u; ++c) {
            const float4 v = quads[c];
            sum = __fadd_rn(sum, v.x);
            sum = __fadd_rn(sum, v.y);
            sum = __fadd_rn(sum, v.z);
            sum = __fadd_rn(sum, v.w);
        }
        for (uint64_t i = length / 4u * 4u; i < length; ++i) sum = __fadd_rn(sum, cached[wave][i]);
        shared_total[wave] = sum;
    }
    __syncthreads();
#pragma unroll
    for (uint32_t n = 0; n < N; ++n) {
        const float total = shared_total[n];
        for (uint64_t i = t; i < length; i += atlas_q4_threads) {
            cached[n][i] = atlas_q4_round(__fdiv_rn(cached[n][i], total), bf16);
        }
    }
    __syncthreads();
    if (t >= head_dim) return;
    const auto value_of = [&](uint64_t i) {
        if constexpr (kSelected) {
            return atlas_q4_load(values + static_cast<uint64_t>(resolved[i]) + kh * head_dim + t);
        } else {
            return i == row ? value[kh * head_dim + t] : atlas_q4_load(values + i * stride + kh * head_dim + t);
        }
    };
    float accumulator[N];
#pragma unroll
    for (uint32_t n = 0; n < N; ++n) accumulator[n] = 0.0f;
    uint64_t i = 0;
    for (; i + kHeadsBatch <= length; i += kHeadsBatch) {
        float loaded[kHeadsBatch];
#pragma unroll
        for (uint32_t j = 0; j < kHeadsBatch; ++j) loaded[j] = value_of(i + j);
#pragma unroll
        for (uint32_t j = 0; j < kHeadsBatch; ++j) {
#pragma unroll
            for (uint32_t n = 0; n < N; ++n) {
                accumulator[n] = __fadd_rn(accumulator[n], __fmul_rn(cached[n][i + j], loaded[j]));
            }
        }
    }
    for (; i < length; ++i) {
        const float loaded = value_of(i);
#pragma unroll
        for (uint32_t n = 0; n < N; ++n) {
            accumulator[n] = __fadd_rn(accumulator[n], __fmul_rn(cached[n][i], loaded));
        }
    }
#pragma unroll
    for (uint32_t n = 0; n < N; ++n) {
        const float gate = gated_query[(first + n) * 2u * head_dim + head_dim + t];
        output[(first + n) * head_dim + t] = gated_value(accumulator[n], gate, bf16);
    }
}

// `attend_sequence` with block column b serving query heads `b N .. (b + 1) N`.
template <class T, uint32_t N>
__global__ void attend_sequence_heads(FlowGate gate, AttentionRows rows, const unsigned char* norm_query,
                                      const unsigned char* norm_key, uint64_t heads, uint64_t kv_heads,
                                      uint64_t head_dim, uint64_t rotary, float epsilon, float base, float scale,
                                      uint32_t dtype, uint32_t bf16) {
    atlas_flow_wait(gate);
    const uint32_t r = blockIdx.y;
    attend_heads_body<T, N, false>(rows.gated_query[r], rows.key[r], rows.value[r], norm_query, norm_key,
                                   static_cast<const T*>(rows.keys[r]), static_cast<const T*>(rows.values[r]), heads,
                                   kv_heads, head_dim, rotary, epsilon, base, static_cast<float>(rows.position[r]),
                                   rows.position[r], scale, rows.position[r] + 1u, dtype, bf16,
                                   KeyMap{nullptr, 0u, 1u, 0u}, rows.output[r],
                                   static_cast<uint64_t>(blockIdx.x) * N);
    atlas_flow_done(gate);
}

// `attend_sequence_selected` with block column b serving query heads `b N .. (b + 1) N`.
template <class T, uint32_t N>
__global__ void attend_sequence_selected_heads(FlowGate gate, AttentionRows rows, SelectedKeys keys, uint64_t ratio,
                                               const unsigned char* norm_query, const unsigned char* norm_key,
                                               uint64_t heads, uint64_t kv_heads, uint64_t head_dim, uint64_t rotary,
                                               float epsilon, float base, float scale, uint32_t dtype, uint32_t bf16) {
    atlas_flow_wait(gate);
    const uint32_t r = blockIdx.y;
    const KeyMap map{keys.groups[r], keys.selected[r], ratio, keys.tail_start[r]};
    const uint64_t length = map.selected + (rows.position[r] + 1u - map.tail_start);
    attend_heads_body<T, N, true>(rows.gated_query[r], rows.key[r], rows.value[r], norm_query, norm_key,
                                  static_cast<const T*>(rows.keys[r]), static_cast<const T*>(rows.values[r]), heads,
                                  kv_heads, head_dim, rotary, epsilon, base, static_cast<float>(rows.position[r]),
                                  rows.position[r], scale, length, dtype, bf16, map, rows.output[r],
                                  static_cast<uint64_t>(blockIdx.x) * N);
    atlas_flow_done(gate);
}

// Whether a launch over contexts of up to `longest` positions can take kHeadsPerBlock heads per block.
template <class T>
bool shares_heads(const void* keys, uint64_t heads, uint64_t kv_heads, uint64_t head_dim, uint64_t longest) {
    return (heads / kv_heads) % kHeadsPerBlock == 0u && head_dim % 4u == 0u &&
           reinterpret_cast<uintptr_t>(keys) % (4u * sizeof(T)) == 0u && longest <= kHeadsCapacity;
}
