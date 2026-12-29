#include "atlas_hip_bridge.h"
#include "atlas_qwen4_attention_rows.h"
#include "atlas_qwen4_common.h"
#include "atlas_qwen4_fast_int8.h"
#include "atlas_qwen4_head.h"
#include "atlas_qwen4_stored.h"

#include <atomic>

#pragma clang fp contract(off)

// The fast (inexact) attention of tokens of one sequence: one wave computes one query head of up to 16 tokens with the
// matrix instructions, on F16 copies of the queries, keys and values. The keys and values written to the cache are the
// exact kernels' elements. A BF16 value is exact in F16 between about 6.1e-5 and 65504 in magnitude.
//
// Keys are read in spans of 64 at absolute cache positions, and a key a token does not attend gets weight zero, so with
// finite values a token's bits depend neither on how a prompt is cut into calls nor on the tokens it shares a wave with.
namespace {
constexpr uint32_t kDim = 256u;            // head dimension served
constexpr uint32_t kPieces = kDim / 16u;   // 16-element pieces of a head
constexpr uint32_t kTile = 16u;            // tokens per wave
constexpr uint32_t kSpan = 64u;            // keys per softmax step
constexpr uint32_t kSpanBlocks = kSpan / 16u;
constexpr uint32_t kRatio = 4u;            // keys per selected group
constexpr uint32_t kMaxVectors = 18u;      // query and key heads of one token
constexpr uint32_t kFastRows = 512u;       // tokens per pass over the scratch
constexpr uint32_t kSlice = 64u;           // tokens per prepare launch: their pointers go by value
constexpr uint32_t kSelectSlice = 128u;    // tokens per mask launch, likewise

typedef _Float16 Piece __attribute__((ext_vector_type(16)));
typedef float Sums __attribute__((ext_vector_type(8)));

// A token's operands, kept in the scratch for the attention launch.
struct TokenRow {
    const float* gated_query;
    float* output;
};

struct FastArgs {
    Piece* keys;       // [kv head][span][piece][block][key]: 16 dimensions of a key
    Piece* values;     // [kv head][span][piece][block][dimension]: 16 keys of a dimension
    Piece* queries;    // [tile][head][piece][token]
    TokenRow* tokens;  // [token]
    uint32_t* masks;   // [tile][span][token], 16 bits each: the selected groups; null = every group
    void* key_cache;  // stored rows: each kernel casts them to its element type
    void* value_cache;
    uint32_t heads, kv_heads, first, count, spans, bf16;
};

struct SliceRows {
    const float* gated_query[kSlice];
    const float* key[kSlice];
    const float* value[kSlice];
    float* output[kSlice];
};

// Norms and rotates one token's queries and keys as `attend_body` does, writes its cache row and its F16 queries.
template <class T>
__global__ void fast_attention_prepare(FlowGate gate, FastArgs a, SliceRows rows, uint32_t start,
                                       const unsigned char* norm_query, const unsigned char* norm_key, uint32_t rotary,
                                       float epsilon, float base, uint32_t dtype) {
    __shared__ alignas(16) float x[kMaxVectors][kDim];
    __shared__ alignas(16) float y[kMaxVectors][kDim];
    __shared__ float inverse[kMaxVectors];
    __shared__ float cosine[kDim];
    __shared__ float sine[kDim];
    atlas_flow_wait(gate);
    const uint32_t t = threadIdx.x;
    const uint32_t r = blockIdx.x;
    const uint32_t token = start + r;
    const uint32_t vectors = a.heads + a.kv_heads;
    const uint64_t position = static_cast<uint64_t>(a.first) + token;
    for (uint32_t v = 0; v < vectors; ++v) {
        x[v][t] = v < a.heads ? rows.gated_query[r][v * 2u * kDim + t] : rows.key[r][(v - a.heads) * kDim + t];
    }
    if (t < rotary) rope_angle(t, rotary, base, static_cast<float>(position), a.bf16, cosine[t], sine[t]);
    __syncthreads();
    if (t < vectors) {
        // The plain index-order sum of squares; vector loads keep several reads in flight.
        const float4* quads = reinterpret_cast<const float4*>(x[t]);
        float sum = 0.0f;
#pragma unroll 8
        for (uint32_t i = 0; i < kDim / 4u; ++i) {
            const float4 v = quads[i];
            sum = __fadd_rn(sum, __fmul_rn(v.x, v.x));
            sum = __fadd_rn(sum, __fmul_rn(v.y, v.y));
            sum = __fadd_rn(sum, __fmul_rn(v.z, v.z));
            sum = __fadd_rn(sum, __fmul_rn(v.w, v.w));
        }
        inverse[t] = __fdiv_rn(1.0f, sqrtf(__fadd_rn(__fdiv_rn(sum, static_cast<float>(kDim)), epsilon)));
    }
    __syncthreads();
    const float query_weight = __fadd_rn(1.0f, atlas_q4_weight(norm_query, t, dtype));
    const float key_weight = __fadd_rn(1.0f, atlas_q4_weight(norm_key, t, dtype));
    for (uint32_t v = 0; v < vectors; ++v) {
        y[v][t] = atlas_q4_round(
            __fmul_rn(__fmul_rn(x[v][t], inverse[v]), v < a.heads ? query_weight : key_weight), a.bf16);
    }
    __syncthreads();
    const uint32_t half = rotary / 2u;
    for (uint32_t v = 0; v < vectors; ++v) {
        float value = y[v][t];
        if (t < rotary) {
            const float rotated = t < half ? -y[v][t + half] : y[v][t - half];
            value = atlas_q4_round(__fadd_rn(atlas_q4_round(__fmul_rn(value, cosine[t]), a.bf16),
                                             atlas_q4_round(__fmul_rn(rotated, sine[t]), a.bf16)),
                                   a.bf16);
        }
        x[v][t] = value;
    }
    __syncthreads();
    for (uint32_t k = 0; k < a.kv_heads; ++k) {
        const uint64_t at = (position * a.kv_heads + k) * kDim + t;
        // The key is rounded above, so it is exact in either element type.
        atlas_q4_store(static_cast<T*>(a.key_cache) + at, x[a.heads + k][t]);
        atlas_q4_store_exact(static_cast<T*>(a.value_cache) + at, rows.value[r][k * kDim + t], gate.fault);
    }
    for (uint32_t i = t; i < a.heads * kPieces; i += blockDim.x) {
        const uint32_t head = i / kPieces, piece = i % kPieces;
        Piece out;
#pragma unroll
        for (uint32_t e = 0; e < 16u; ++e) out[e] = static_cast<_Float16>(x[head][piece * 16u + e]);
        const uint64_t tile = token / kTile;
        a.queries[((tile * a.heads + head) * kPieces + piece) * 16u + token % kTile] = out;
    }
    if (t == 0u) a.tokens[token] = {rows.gated_query[r], rows.output[r]};
    atlas_flow_done(gate);
}

// F16 copies of the cached keys and values of span blockIdx.x of kv head blockIdx.y; zero past the last token.
template <class T>
__global__ void fast_attention_pack(FlowGate gate, FastArgs a) {
    __shared__ _Float16 v[kSpan][kDim];
    atlas_flow_wait(gate);
    const uint32_t t = threadIdx.x;
    const uint32_t end = a.first + a.count;
    const uint64_t base = (static_cast<uint64_t>(blockIdx.y) * a.spans + blockIdx.x) * (kSpan * kPieces);
    const auto quarter = [&](const void* cache, uint32_t i, uint32_t q) {
        const uint64_t row = static_cast<uint64_t>(blockIdx.x) * kSpan + i / kPieces;
        if (row >= end) return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        const T* p = static_cast<const T*>(cache) + (row * a.kv_heads + blockIdx.y) * kDim + (i % kPieces) * 16u;
        return atlas_q4_load4(p + 4u * q);
    };
#pragma unroll
    for (uint32_t i = t; i < kSpan * kPieces; i += 256u) {
        const uint32_t key = i / kPieces, piece = i % kPieces;
        Piece out;
#pragma unroll
        for (uint32_t q = 0; q < 4u; ++q) {
            const float4 k = quarter(a.key_cache, i, q);
            out[4u * q] = static_cast<_Float16>(k.x), out[4u * q + 1u] = static_cast<_Float16>(k.y);
            out[4u * q + 2u] = static_cast<_Float16>(k.z), out[4u * q + 3u] = static_cast<_Float16>(k.w);
            const float4 w = quarter(a.value_cache, i, q);
            _Float16* to = v[key] + piece * 16u + 4u * q;
            to[0] = static_cast<_Float16>(w.x), to[1] = static_cast<_Float16>(w.y);
            to[2] = static_cast<_Float16>(w.z), to[3] = static_cast<_Float16>(w.w);
        }
        a.keys[base + (piece * kSpanBlocks + key / 16u) * 16u + key % 16u] = out;
    }
    __syncthreads();
#pragma unroll
    for (uint32_t i = t; i < kDim * kSpanBlocks; i += 256u) {
        const uint32_t dim = i % kDim, block = i / kDim;
        Piece out;
#pragma unroll
        for (uint32_t e = 0; e < 16u; ++e) out[e] = v[block * 16u + e][dim];
        a.values[base + (dim / 16u * kSpanBlocks + block) * 16u + dim % 16u] = out;
    }
    atlas_flow_done(gate);
}

struct SelectRows {
    const uint32_t* groups[kSelectSlice];
    uint32_t selected[kSelectSlice];  // groups in the list
    uint32_t tail[kSelectSlice];      // the group after the complete ones
};

// The mask bits of one tile's tokens: their selected groups and the unfinished group they are in.
__global__ void fast_attention_mask(FlowGate gate, FastArgs a, SelectRows rows, uint32_t start, uint32_t count) {
    atlas_flow_wait(gate);
    const uint32_t t = threadIdx.x;
    const uint32_t words = a.spans * (kTile / 2u);
    uint32_t* mask = a.masks + static_cast<uint64_t>(start / kTile + blockIdx.x) * words;
    for (uint32_t i = t; i < words; i += blockDim.x) mask[i] = 0u;
    __threadfence();
    __syncthreads();
    const uint32_t r = blockIdx.x * kTile + t % kTile;
    if (r < count) {
        const auto mark = [&](uint32_t group) {
            const uint32_t half = group / 16u * kTile + t % kTile;
            atomicOr(mask + half / 2u, 1u << (group % 16u + 16u * (half % 2u)));
        };
        for (uint32_t i = t / kTile; i < rows.selected[r]; i += blockDim.x / kTile) {
            const uint32_t group = rows.groups[r][i];
            // Clamped into the finished groups, whatever the list holds.
            mark(group < rows.tail[r] ? group : rows.tail[r] - 1u);
        }
        if (t < kTile && rows.tail[r] * kRatio <= a.first + start + r) mark(rows.tail[r]);
    }
    atlas_flow_done(gate);
}

__device__ __forceinline__ Sums multiply(const Piece& x, const Piece& y, Sums sum) {
#if defined(__GFX11__)
    // C[m][n] += sum over e of x[m][e] y[n][e]; lane (n, half) holds m = 2 c + half.
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(x, y, sum);
#else
    return sum;
#endif
}

// The value of the lane 16 away in the wave.
__device__ __forceinline__ uint32_t other_half(uint32_t v) {
#if defined(__GFX11__)
    return __builtin_amdgcn_permlanex16(v, v, 0x76543210u, 0xFEDCBA98u, false, false);
#else
    return v;
#endif
}
__device__ __forceinline__ float other_half(float v) { return __uint_as_float(other_half(__float_as_uint(v))); }

// One query head of one tile per wave. The softmax runs along the spans: weights are taken against the largest score so
// far, and the sums are scaled down when a larger one comes. Scaling by one changes nothing, so it may be skipped.
template <class T>
__global__ __launch_bounds__(64) void fast_attention(FlowGate gate, FastArgs a, float scale) {
    atlas_flow_wait(gate);
    const uint32_t lane = threadIdx.x % 32u, l16 = lane % 16u, half = lane / 16u;
    const uint32_t item = blockIdx.x * 2u + threadIdx.x / 32u;
    const uint32_t tile = item / a.heads, head = item % a.heads;
    if (tile * kTile < a.count) {
        const uint32_t token = tile * kTile + l16;
        const bool used = token < a.count;
        const uint32_t position = a.first + token;
        const uint32_t last = a.first + (tile * kTile + kTile < a.count ? tile * kTile + kTile : a.count) - 1u;
        const uint64_t kv = head / (a.heads / a.kv_heads);
        const Piece* q = a.queries + ((static_cast<uint64_t>(tile) * a.heads + head) * kPieces) * 16u + l16;
        const Piece* k = a.keys + kv * a.spans * (kSpan * kPieces) + l16;
        const Piece* v = a.values + kv * a.spans * (kSpan * kPieces) + l16;
        const uint16_t* masks = a.masks == nullptr ? nullptr
                                                   : reinterpret_cast<const uint16_t*>(a.masks) +
                                                         static_cast<uint64_t>(tile) * a.spans * kTile + l16;
        Sums out[kPieces];
#pragma unroll
        for (uint32_t p = 0; p < kPieces; ++p) out[p] = 0.0f;
        float largest = -FLT_MAX;
        float total = 0.0f;
        float own_weight = 0.0f;  // of the token's own key
        for (uint32_t s = 0; s <= last / kSpan; ++s, k += kSpan * kPieces, v += kSpan * kPieces) {
            uint32_t groups = masks == nullptr ? 0xFFFFu : masks[s * kTile];
            if (!used) groups = 0u;
            if (masks != nullptr && __builtin_amdgcn_ballot_w32(groups != 0u) == 0u) continue;
            Sums score[kSpanBlocks];
#pragma unroll
            for (uint32_t b = 0; b < kSpanBlocks; ++b) score[b] = 0.0f;
// Rolled, and with the fence below: otherwise the compiler hoists the loads and spills registers.
#pragma clang loop unroll(disable)
            for (uint32_t p = 0; p < kPieces; ++p) {
                const Piece query = used ? q[p * 16u] : Piece(0);
#pragma unroll
                for (uint32_t b = 0; b < kSpanBlocks; ++b) {
                    score[b] = multiply(k[(p * kSpanBlocks + b) * 16u], query, score[b]);
                }
            }
            float top = -FLT_MAX;
#pragma unroll
            for (uint32_t b = 0; b < kSpanBlocks; ++b) {
#pragma unroll
                for (uint32_t c = 0; c < 8u; ++c) {
                    const uint32_t key = b * 16u + 2u * c + half;
                    const bool seen = ((groups >> (key / kRatio)) & 1u) != 0u && s * kSpan + key <= position;
                    const float rounded =
                        atlas_q4_round(__fmul_rn(atlas_q4_round(score[b][c], a.bf16), scale), a.bf16);
                    score[b][c] = seen ? rounded : -INFINITY;
                    top = fmaxf(top, score[b][c]);
                }
            }
            top = fmaxf(top, other_half(top));
            if (__builtin_amdgcn_ballot_w32(top > largest) != 0u) {
                const float next = fmaxf(top, largest);
                const float shrink = __builtin_exp2f((largest - next) * 1.44269504f);
#pragma unroll
                for (uint32_t p = 0; p < kPieces; ++p) out[p] *= shrink;
                total *= shrink;
                largest = next;
            }
            Piece weight[kSpanBlocks];
            float sum = 0.0f;
#pragma unroll
            for (uint32_t b = 0; b < kSpanBlocks; ++b) {
#pragma unroll
                for (uint32_t c = 0; c < 8u; c += 2u) {
                    typedef _Float16 Two __attribute__((ext_vector_type(2)));
                    Two own = {static_cast<_Float16>(__builtin_exp2f((score[b][c] - largest) * 1.44269504f)),
                               static_cast<_Float16>(__builtin_exp2f((score[b][c + 1u] - largest) * 1.44269504f))};
                    sum += static_cast<float>(own.x) + static_cast<float>(own.y);
                    // The matrix instruction adds the products of two neighbouring keys in one step, and a value of
                    // weight zero still shows in the last bit of its neighbour's product. Only the token's own key
                    // can have a neighbour that is not in the cache yet, so it is added apart.
                    const uint32_t key = s * kSpan + b * 16u + 2u * c + half;
                    if (key == position) own_weight = own.x, own.x = 0.0f;
                    if (key + 2u == position) own_weight = own.y, own.y = 0.0f;
                    const Two far = __builtin_bit_cast(Two, other_half(__builtin_bit_cast(uint32_t, own)));
                    weight[b][2u * c] = half == 0u ? own.x : far.x;
                    weight[b][2u * c + 1u] = half == 0u ? far.x : own.x;
                    weight[b][2u * c + 2u] = half == 0u ? own.y : far.y;
                    weight[b][2u * c + 3u] = half == 0u ? far.y : own.y;
                }
            }
            total += sum + other_half(sum);
#pragma unroll
            for (uint32_t p = 0; p < kPieces; ++p) {
#pragma unroll
                for (uint32_t b = 0; b < kSpanBlocks; ++b) {
                    out[p] = multiply(v[(p * kSpanBlocks + b) * 16u], weight[b], out[p]);
                }
                __asm__ volatile("" ::: "memory");
            }
        }
        if (used) {
            const TokenRow row = a.tokens[token];
            own_weight += other_half(own_weight);
            const T* own_value =
                static_cast<const T*>(a.value_cache) + (static_cast<uint64_t>(position) * a.kv_heads + kv) * kDim;
            const float* gates = row.gated_query + (head * 2u + 1u) * kDim;
            float* to = row.output + head * kDim;
#pragma unroll
            for (uint32_t p = 0; p < kPieces; ++p) {
#pragma unroll
                for (uint32_t c = 0; c < 8u; ++c) {
                    const uint32_t at = p * 16u + 2u * c + half;
                    to[at] = atlas_q4_round(
                        __fmul_rn(atlas_q4_round(
                                      __fdiv_rn(out[p][c] + own_weight * atlas_q4_load(own_value + at), total), a.bf16),
                                  atlas_q4_round(1.0f / (1.0f + __builtin_exp2f(gates[at] * -1.44269504f)), a.bf16)),
                        a.bf16);
                }
            }
        }
    }
    atlas_flow_done(gate);
}

std::atomic<uint64_t> fast_attention_engaged{0};

uint64_t aligned(uint64_t bytes) { return (bytes + 63u) / 64u * 64u; }

// Scratch bytes for `rows` tokens ending at cache row `end`, and with `base` the parts laid out in it.
uint64_t fast_layout(uint64_t rows, uint64_t end, uint64_t heads, uint64_t kv_heads, unsigned char* base, FastArgs* a) {
    const uint64_t spans = atlas_ceil_div(end, kSpan);
    const uint64_t tiles = atlas_ceil_div(rows, kTile);
    const uint64_t cache = spans * kSpan * kPieces * kv_heads * sizeof(Piece);
    const uint64_t queries = tiles * kTile * heads * kPieces * sizeof(Piece);
    const uint64_t tokens = aligned(rows * sizeof(TokenRow));
    if (a != nullptr) {
        a->keys = reinterpret_cast<Piece*>(base);
        a->values = reinterpret_cast<Piece*>(base + cache);
        a->queries = reinterpret_cast<Piece*>(base + 2u * cache);
        a->tokens = reinterpret_cast<TokenRow*>(base + 2u * cache + queries);
        a->masks = reinterpret_cast<uint32_t*>(base + 2u * cache + queries + tokens);
        a->spans = static_cast<uint32_t>(spans);
    }
    return 2u * cache + queries + tokens + tiles * spans * kTile * 2u;
}

bool fast_shape(uint64_t heads, uint64_t kv_heads, uint64_t head_dim) {
    return head_dim == kDim && kv_heads != 0u && heads % kv_heads == 0u && heads + kv_heads <= kMaxVectors &&
           atlas_fast_wmma_device();
}
}  // namespace

// Calls so far that ran the fast kernels.
extern "C" uint64_t atlas_hip_fast_attention_engaged_v1(void) {
    return fast_attention_engaged.load(std::memory_order_relaxed);
}

// Scratch bytes the fast attention needs for a sequence call of `rows` tokens whose last is at cache row `end - 1`;
// 0 when it does not serve the shape.
extern "C" uint64_t atlas_hip_fast_attention_scratch_v1(uint64_t rows, uint64_t end, uint64_t heads, uint64_t kv_heads,
                                                        uint64_t head_dim, uint64_t ratio) {
    if (rows == 0u || end < rows || end >= (1ull << 24) || ratio != kRatio || !fast_shape(heads, kv_heads, head_dim)) {
        return 0u;
    }
    return fast_layout(rows < kFastRows ? rows : kFastRows, end, heads, kv_heads, nullptr, nullptr);
}

// `atlas_hip_grouped_attention_sequence_v1`, or with `selections` its `_selected_` form, in fast arithmetic. The caller
// has validated the call as those entries do and passes at least the scratch bytes stated above.
extern "C" int32_t atlas_hip_fast_attention_sequence_v1(
    const AtlasAttentionRow* rows, const AtlasAttentionSelection* selections, uint32_t used, uint64_t ratio,
    const void* norm_query, uint64_t norm_query_offset, const void* norm_key, uint64_t norm_key_offset,
    uint64_t heads, uint64_t kv_heads, uint64_t head_dim, uint64_t rotary_dim, float epsilon, float rope_base,
    float scale, uint64_t max_context, uint32_t dtype, uint32_t bf16_rounding, void* scratch, uint64_t scratch_bytes) {
    if (!attention_rows_valid(rows, used, norm_query, norm_query_offset, norm_key, norm_key_offset, heads, kv_heads,
                              head_dim, rotary_dim, epsilon, rope_base, scale, max_context, dtype, bf16_rounding) ||
        !attention_sequence_valid(rows, selections, used, ratio) || scratch == nullptr || ratio != kRatio ||
        !fast_shape(heads, kv_heads, head_dim) ||
        scratch_bytes < atlas_hip_fast_attention_scratch_v1(used, rows[used - 1u].position + 1u, heads, kv_heads,
                                                            head_dim, ratio)) {
        return atlas_q4_invalid();
    }
    const unsigned char* nq = atlas_bytes_at(norm_query, norm_query_offset);
    const unsigned char* nk = atlas_bytes_at(norm_key, norm_key_offset);
    // Every launch waits for all earlier ones, so each pass may reuse the scratch.
    for (uint32_t start = 0; start < used; start += kFastRows) {
        FastArgs a = {};
        a.heads = static_cast<uint32_t>(heads);
        a.kv_heads = static_cast<uint32_t>(kv_heads);
        a.first = static_cast<uint32_t>(rows[start].position);
        a.count = used - start < kFastRows ? used - start : kFastRows;
        a.bf16 = bf16_rounding;
        a.key_cache = rows[0].keys;
        a.value_cache = rows[0].values;
        fast_layout(a.count, a.first + a.count, heads, kv_heads, static_cast<unsigned char*>(scratch), &a);
        for (uint32_t at = 0; at < a.count; at += kSlice) {
            const uint32_t count = a.count - at < kSlice ? a.count - at : kSlice;
            SliceRows slice = {};
            for (uint32_t r = 0; r < count; ++r) {
                const AtlasAttentionRow& row = rows[start + at + r];
                slice.gated_query[r] = static_cast<const float*>(row.gated_query);
                slice.key[r] = static_cast<const float*>(row.key);
                slice.value[r] = static_cast<const float*>(row.value);
                slice.output[r] = static_cast<float*>(row.output);
            }
            const int32_t status = atlas_q4_with_stored(bf16_rounding, [&](auto zero) -> int32_t {
                using T = decltype(zero);
                return ATLAS_HIP_FLOW(fast_attention_prepare<T>, dim3(count), dim3(kDim), 0, nullptr, a, slice, at, nq,
                                      nk, static_cast<uint32_t>(rotary_dim), epsilon, rope_base, dtype);
            });
            if (status != 0) return status;
        }
        int32_t status = atlas_q4_with_stored(bf16_rounding, [&](auto zero) -> int32_t {
            using T = decltype(zero);
            return ATLAS_HIP_FLOW(fast_attention_pack<T>, dim3(a.spans, a.kv_heads), dim3(256), 0, nullptr, a);
        });
        if (status != 0) return status;
        if (selections == nullptr) {
            a.masks = nullptr;
        } else {
            for (uint32_t at = 0; at < a.count; at += kSelectSlice) {
                const uint32_t count = a.count - at < kSelectSlice ? a.count - at : kSelectSlice;
                SelectRows lists = {};
                for (uint32_t r = 0; r < count; ++r) {
                    const AtlasAttentionSelection& s = selections[start + at + r];
                    lists.groups[r] = static_cast<const uint32_t*>(s.groups);
                    lists.selected[r] = static_cast<uint32_t>(s.count);
                    lists.tail[r] = static_cast<uint32_t>(s.tail_start / kRatio);
                }
                status = ATLAS_HIP_FLOW(fast_attention_mask, dim3(static_cast<uint32_t>(atlas_ceil_div(count, kTile))),
                                        dim3(256), 0, nullptr, a, lists, at, count);
                if (status != 0) return status;
            }
        }
        const uint32_t waves = static_cast<uint32_t>(atlas_ceil_div(a.count, kTile)) * a.heads;
        status = atlas_q4_with_stored(bf16_rounding, [&](auto zero) -> int32_t {
            using T = decltype(zero);
            return ATLAS_HIP_FLOW(fast_attention<T>, dim3((waves + 1u) / 2u), dim3(64), 0, nullptr, a, scale);
        });
        if (status != 0) return status;
    }
    fast_attention_engaged.fetch_add(1u, std::memory_order_relaxed);
    return 0;
}
