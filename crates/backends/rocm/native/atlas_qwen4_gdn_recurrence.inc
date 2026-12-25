// The recurrence of the chunk stages. One workgroup per kGdnColumns columns of a value head's state keeps them in
// registers over all tokens and walks the state once per token: the update of token t and the products of token
// t + 1 share a pass. A lane holds the 8 values k[8 * n .. 8 * n + 8] (and q) of its place n in its row of 16
// lanes, which every lane of the row reads through a DPP row share, so k and q take 8 registers each.
constexpr uint32_t kGdnColumns = 64u;
constexpr uint32_t kGdnShare = 16u;     // lanes of a DPP row
constexpr uint32_t kGdnParts = kCachedDim / kGdnShare;

// Calls `f` with the constants 0..N-1: the row index of a DPP operand is an immediate, and a register array
// stays in registers only if its index is one.
template <uint32_t N, uint32_t I = 0u, class F> __device__ __forceinline__ void gdn_each(F&& f) {
    if constexpr (I < N) {
        f(std::integral_constant<uint32_t, I>{});
        gdn_each<N, I + 1u>(f);
    }
}

// `x` of lane N of the caller's row.
template <uint32_t N> __device__ __forceinline__ float gdn_share(float x) {
#if defined(__GFX11__)
    constexpr int row_share = 0x150 + static_cast<int>(N);
    return __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, x), row_share, 0xf, 0xf, true));
#else
    return __shfl(x, static_cast<int>((threadIdx.x & ~(kGdnShare - 1u)) + N));
#endif
}

// sum + gdn_share<N>(x) * y, rounded once. The compiler does not fold the share into a fused operation.
template <uint32_t N> __device__ __forceinline__ float gdn_share_fma(float sum, float x, float y) {
#if defined(__GFX11__)
    asm("v_fmac_f32_dpp %0, %1, %2 row_share:%3 row_mask:0xf bank_mask:0xf bound_ctrl:1" : "+v"(sum) : "v"(x), "v"(y), "i"(N));
    return sum;
#else
    return __fmaf_rn(gdn_share<N>(x), y, sum);
#endif
}

struct GdnSpread {
    float at[kGdnParts];
};

__device__ __forceinline__ GdnSpread gdn_spread(const float* row) {
    const float4* own = reinterpret_cast<const float4*>(row + (threadIdx.x % kGdnShare) * kGdnParts);
    const float4 a = own[0], b = own[1];
    return {{a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w}};
}

// Keeps the scheduler from moving the shares of the following rows ahead, which would not fit the registers.
__device__ __forceinline__ void gdn_pin(GdnSpread& s) {
    asm volatile("" : "+v"(s.at[0]), "+v"(s.at[1]), "+v"(s.at[2]), "+v"(s.at[3]), "+v"(s.at[4]), "+v"(s.at[5]),
                 "+v"(s.at[6]), "+v"(s.at[7]));
}

// One state column between memory and registers. The address is formed anew every 8 rows, so that no table of
// 128 addresses stays live.
template <bool Store> __device__ __forceinline__ void gdn_move_column(float* row, float* column) {
    gdn_each<kCachedDim>([&](auto index) {
        constexpr uint32_t i = decltype(index)::value;
        if constexpr (i != 0u && i % 8u == 0u) {
            row += 8u * kCachedDim;
            asm volatile("" : "+v"(row));
        }
        float& cell = row[(i % 8u) * kCachedDim];
        if constexpr (Store) {
            cell = column[i];
        } else {
            column[i] = cell;
        }
    });
}

struct GdnToken {
    GdnSpread k, q;
    float v, beta, decay;
};

// The prepared tokens as one column of one head reads them. The kernels load a token one pass before its first use.
struct GdnTokens {
    const float *k, *q, *v, *beta, *decay;
    uint64_t key_width, value_width, value_heads;
    __device__ __forceinline__ GdnTokens(const GdnShape& shape, const GdnScratch& s, uint32_t head, uint32_t column)
        : v(s.v + head * kCachedDim + column), beta(s.beta + head), decay(s.decay + head), key_width(shape.key_width),
          value_width(shape.value_width), value_heads(shape.value_heads) {
        const uint32_t kh = head / static_cast<uint32_t>(shape.value_heads / shape.key_heads);
        k = s.k + kh * kCachedDim;
        q = s.q + kh * kCachedDim;
    }
    __device__ __forceinline__ GdnToken operator[](uint32_t t) const {
        return {gdn_spread(k + t * key_width), gdn_spread(q + t * key_width), v[t * value_width],
                beta[t * value_heads], decay[t * value_heads]};
    }
};

// The operations of the single launch in its order, each rounded on its own.
__global__ __launch_bounds__(kGdnColumns) void gdn_chunk_recurrence(FlowGate gate, const GdnShape shape,
                                                                   const GdnScratch s, uint32_t count, uint32_t bf16,
                                                                   float* recurrent) {
    atlas_flow_wait(gate);
    const uint32_t head = blockIdx.x, j = blockIdx.y * kGdnColumns + threadIdx.x;
    float* state = recurrent + static_cast<uint64_t>(head) * kCachedDim * kCachedDim + j;
    float* raw = s.raw + head * kCachedDim + j;
    float column[kCachedDim];
    gdn_move_column<false>(state, column);
    const GdnTokens tokens(shape, s, head, j);
    GdnToken now = tokens[0u], next = tokens[count > 1u ? 1u : 0u];
    float kv = 0.0f;
    gdn_each<kCachedDim>([&](auto index) {
        constexpr uint32_t i = decltype(index)::value, lane = i / kGdnParts, part = i % kGdnParts;
        column[i] = __fmul_rn(column[i], now.decay);
        kv = __fadd_rn(kv, __fmul_rn(gdn_share<lane>(now.k.at[part]), column[i]));
        if constexpr (part + 1u == kGdnParts) {
            asm volatile("" : "+v"(kv));
            gdn_pin(now.k);
        }
    });
    for (uint32_t t = 0; t < count; ++t) {
        const GdnToken after = tokens[t + 2u < count ? t + 2u : t];
        const float delta = __fmul_rn(__fsub_rn(now.v, kv), now.beta);
        // After the last token the state stays undecayed.
        const float decay = t + 1u < count ? next.decay : 1.0f;
        float result = 0.0f;
        kv = 0.0f;
        gdn_each<kCachedDim>([&](auto index) {
            constexpr uint32_t i = decltype(index)::value, lane = i / kGdnParts, part = i % kGdnParts;
            const float updated = __fadd_rn(column[i], __fmul_rn(gdn_share<lane>(now.k.at[part]), delta));
            result = __fadd_rn(result, __fmul_rn(gdn_share<lane>(now.q.at[part]), updated));
            column[i] = __fmul_rn(updated, decay);
            kv = __fadd_rn(kv, __fmul_rn(gdn_share<lane>(next.k.at[part]), column[i]));
            if constexpr (part + 1u == kGdnParts) {
                asm volatile("" : "+v"(result), "+v"(kv));
                gdn_pin(now.k), gdn_pin(now.q), gdn_pin(next.k);
            }
        });
        raw[t * shape.value_width] = atlas_q4_round(result, bf16);
        now = next;
        next = after;
    }
    gdn_move_column<true>(state, column);
    atlas_flow_done(gate);
}

__device__ __forceinline__ float gdn_sum8(const float* x) {
    return ((x[0] + x[1]) + (x[2] + x[3])) + ((x[4] + x[5]) + (x[6] + x[7]));
}

// The same recurrence for `LinearArithmetic::Fast`, with S the state after token t - 1:
//   kv = decay * (k S),  delta = (v - kv) * beta,  out = decay * (q S) + delta * (k q),  S = decay * S + k delta
// in fused operations and sums over 8 registers. Every token takes the same operations wherever a chunk starts.
__global__ __launch_bounds__(kGdnColumns) void gdn_chunk_recurrence_fused(FlowGate gate, const GdnShape shape,
                                                                         const GdnScratch s, uint32_t count,
                                                                         uint32_t bf16, float* recurrent) {
    atlas_flow_wait(gate);
    const uint32_t head = blockIdx.x, j = blockIdx.y * kGdnColumns + threadIdx.x;
    float* state = recurrent + static_cast<uint64_t>(head) * kCachedDim * kCachedDim + j;
    float* raw = s.raw + head * kCachedDim + j;
    float column[kCachedDim];
    gdn_move_column<false>(state, column);
    const GdnTokens tokens(shape, s, head, j);
    GdnToken now = tokens[0u], next = tokens[count > 1u ? 1u : 0u];
    float ks[kGdnParts] = {}, qs[kGdnParts] = {};
    gdn_each<kCachedDim>([&](auto index) {
        constexpr uint32_t i = decltype(index)::value, lane = i / kGdnParts, part = i % kGdnParts;
        ks[part] = gdn_share_fma<lane>(ks[part], now.k.at[part], column[i]);
        qs[part] = gdn_share_fma<lane>(qs[part], now.q.at[part], column[i]);
    });
    for (uint32_t t = 0; t < count; ++t) {
        const GdnToken after = tokens[t + 2u < count ? t + 2u : t];
        const float delta = __fmul_rn(__fmaf_rn(-now.decay, gdn_sum8(ks), now.v), now.beta);
        float kq = 0.0f;
        gdn_each<kGdnParts>([&](auto part) { kq = __fmaf_rn(now.k.at[part], now.q.at[part], kq); });
        float shared[kGdnShare];
        gdn_each<kGdnShare>([&](auto lane) { shared[lane] = gdn_share<decltype(lane)::value>(kq); });
        kq = gdn_sum8(shared) + gdn_sum8(shared + 8);
        raw[t * shape.value_width] = atlas_q4_round(__fmaf_rn(now.decay, gdn_sum8(qs), __fmul_rn(delta, kq)), bf16);
        gdn_each<kGdnParts>([&](auto part) { ks[part] = 0.0f, qs[part] = 0.0f; });
        // Eight rows at a time keep an operation 8 instructions behind the one it needs.
        gdn_each<kGdnShare>([&](auto index) {
            constexpr uint32_t lane = decltype(index)::value;
            float* rows = column + lane * kGdnParts;
            gdn_each<kGdnParts>([&](auto part) { rows[part] = __fmul_rn(rows[part], now.decay); });
            gdn_each<kGdnParts>([&](auto part) { rows[part] = gdn_share_fma<lane>(rows[part], now.k.at[part], delta); });
            gdn_each<kGdnParts>([&](auto part) { ks[part] = gdn_share_fma<lane>(ks[part], next.k.at[part], rows[part]); });
            gdn_each<kGdnParts>([&](auto part) { qs[part] = gdn_share_fma<lane>(qs[part], next.q.at[part], rows[part]); });
        });
        now = next;
        next = after;
    }
    gdn_move_column<true>(state, column);
    atlas_flow_done(gate);
}

// One token of `gdn_chunk_recurrence_fused`, operation for operation, for the launches that hold q and k in LDS.
// Returns the token's unrounded output of this column.
__device__ __forceinline__ float gdn_fused_step(float* column, const GdnSpread& k, const GdnSpread& q, float v,
                                                float beta, float decay) {
    float ks[kGdnParts] = {}, qs[kGdnParts] = {};
    gdn_each<kCachedDim>([&](auto index) {
        constexpr uint32_t i = decltype(index)::value, lane = i / kGdnParts, part = i % kGdnParts;
        ks[part] = gdn_share_fma<lane>(ks[part], k.at[part], column[i]);
        qs[part] = gdn_share_fma<lane>(qs[part], q.at[part], column[i]);
    });
    const float delta = __fmul_rn(__fmaf_rn(-decay, gdn_sum8(ks), v), beta);
    float kq = 0.0f;
    gdn_each<kGdnParts>([&](auto part) { kq = __fmaf_rn(k.at[part], q.at[part], kq); });
    float shared[kGdnShare];
    gdn_each<kGdnShare>([&](auto lane) { shared[lane] = gdn_share<decltype(lane)::value>(kq); });
    kq = gdn_sum8(shared) + gdn_sum8(shared + 8);
    gdn_each<kGdnShare>([&](auto index) {
        constexpr uint32_t lane = decltype(index)::value;
        float* rows = column + lane * kGdnParts;
        gdn_each<kGdnParts>([&](auto part) { rows[part] = __fmul_rn(rows[part], decay); });
        gdn_each<kGdnParts>([&](auto part) { rows[part] = gdn_share_fma<lane>(rows[part], k.at[part], delta); });
    });
    return __fmaf_rn(decay, gdn_sum8(qs), __fmul_rn(delta, kq));
}
