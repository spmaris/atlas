#ifndef ATLAS_QWEN4_EXPERTS_FAST_H
#define ATLAS_QWEN4_EXPERTS_FAST_H

#include "atlas_qwen4_experts_large.h"
#include "atlas_qwen4_fast_int8.h"

#pragma clang fp contract(off)

// The fast form of the large routed experts. Slots are grouped by expert and an item is up to 128 slots of one expert:
// one block unpacks 128 of the expert's weight rows into shared memory once and multiplies them with all of the item's
// slots by the matrix instructions. Every token's input is converted to F16 once. An E2M1 weight times its E4M3 block
// scale has at most 6 significant bits, so the F16 weights are exact. A BF16 activation is exact between about 6.1e-5
// and 65504 in magnitude; smaller ones can lose bits and larger ones become infinite. The largest activation measured
// on real prompts was 352.
//
// A slot's output is computed from its own activations and its expert's weights alone, at any position of any item, so
// its bits do not depend on which other slots are read with it. Bits differ from the exact kernels in the order of the
// sums: one accumulator over the blocks from a start column that depends on the expert and the weight rows only, the
// order inside a block is the hardware's, and the tensor scale is applied to the finished sum.
namespace {
constexpr uint32_t kFastCandidates = 256u;  // most experts, one thread each
constexpr uint32_t kFastTopK = 8u;
constexpr uint32_t kFastSortSlots = 512u;   // slots one block sorts
constexpr uint32_t kFastItemSlots = 128u;
constexpr uint32_t kFastPitch = 72u;        // F16 values between two rows in shared memory
constexpr uint32_t kFastPad = 128u;         // F16 values after each row in device memory, so rows start on other channels

typedef _Float16 FastPiece16 __attribute__((ext_vector_type(16)));
typedef _Float16 FastHalf2 __attribute__((ext_vector_type(2)));
typedef float FastSum __attribute__((ext_vector_type(8)));
typedef uint32_t FastWords __attribute__((ext_vector_type(8)));
typedef uint32_t FastScales __attribute__((ext_vector_type(4), aligned(4)));

struct FastExpertArgs {
    const uint32_t* ids;         // [slot] expert, in ascending id within a token
    const float* weights;        // [slot] router weight
    uint32_t* count;             // items made by `fast_plan`
    uint32_t* first;             // [sort block][expert] slots, then the position in `order` of the first
    uint32_t* order;             // slots sorted by expert, stably
    uint2* items;                // (expert | slots << 16, first position in `order`)
    const float* const* inputs;  // the pointer tables of `large_pointers`
    float* const* outputs;
    _Float16* x;                 // [token][hidden + pad], blocks of 16 in the order of `fast_weights`
    _Float16* act;               // [position][intermediate + pad], likewise
    uint16_t* contributions;     // [slot][hidden + pad] BF16
    const ExpertPointers* experts;
    uint32_t hidden;
    uint32_t intermediate;
    uint32_t slots;
    uint32_t top_k;
    uint32_t candidates;
};

// An id outside the table (ids not written after a timed-out flow wait) runs as expert 0.
__device__ __forceinline__ uint32_t fast_expert_of(const FastExpertArgs& a, uint32_t slot) {
    const uint32_t e = a.ids[slot];
    return e < a.candidates ? e : 0u;
}

// Grid (sort blocks): slots of every expert in this block's part.
__global__ __launch_bounds__(256) void fast_count(FlowGate gate, FastExpertArgs a) {
    atlas_flow_wait(gate);
    __shared__ uint32_t n[kFastCandidates];
    const uint32_t t = threadIdx.x;
    n[t] = 0u;
    __syncthreads();
    for (uint32_t i = t; i < kFastSortSlots; i += 256u) {
        const uint32_t s = blockIdx.x * kFastSortSlots + i;
        if (s < a.slots) atomicAdd(&n[fast_expert_of(a, s)], 1u);
    }
    __syncthreads();
    a.first[blockIdx.x * kFastCandidates + t] = n[t];
    atlas_flow_done(gate);
}

// One block, thread e owns expert e: where each sort block's slots of e go, and e's items.
__global__ __launch_bounds__(256) void fast_plan(FlowGate gate, FastExpertArgs a) {
    atlas_flow_wait(gate);
    __shared__ uint2 sums[2][kFastCandidates];  // (slots, items)
    const uint32_t e = threadIdx.x;
    const uint32_t blocks = (a.slots + kFastSortSlots - 1u) / kFastSortSlots;
    uint32_t n = 0u;
    for (uint32_t b = 0; b < blocks; ++b) n += a.first[b * kFastCandidates + e];
    const uint32_t items = (n + kFastItemSlots - 1u) / kFastItemSlots;
    sums[0][e] = make_uint2(n, items);
    __syncthreads();
    uint32_t from = 0u;
    for (uint32_t d = 1u; d < kFastCandidates; d *= 2u, from ^= 1u) {  // inclusive prefix sums
        uint2 v = sums[from][e];
        if (e >= d) {
            const uint2 lower = sums[from][e - d];
            v = make_uint2(v.x + lower.x, v.y + lower.y);
        }
        sums[from ^ 1u][e] = v;
        __syncthreads();
    }
    const uint2 end = sums[from][e];
    if (e == 0u) a.count[0] = sums[from][kFastCandidates - 1u].y;
    const uint32_t start = end.x - n;
    uint32_t at = start;
    for (uint32_t b = 0; b < blocks; ++b) {
        const uint32_t here = a.first[b * kFastCandidates + e];
        a.first[b * kFastCandidates + e] = at;
        at += here;
    }
    for (uint32_t i = 0; i < items; ++i) {
        const uint32_t left = n - kFastItemSlots * i;
        a.items[end.y - items + i] =
            make_uint2(e | ((left < kFastItemSlots ? left : kFastItemSlots) << 16), start + kFastItemSlots * i);
    }
    atlas_flow_done(gate);
}

// Grid (sort blocks): every slot to its place, after the block's earlier slots of the same expert.
__global__ __launch_bounds__(256) void fast_place(FlowGate gate, FastExpertArgs a) {
    atlas_flow_wait(gate);
    __shared__ __attribute__((aligned(16))) uint32_t key[kFastSortSlots];
    const uint32_t base = blockIdx.x * kFastSortSlots;
    for (uint32_t i = threadIdx.x; i < kFastSortSlots; i += 256u) {
        key[i] = base + i < a.slots ? fast_expert_of(a, base + i) : 0xFFFFFFFFu;
    }
    __syncthreads();
    const uint4* wide = reinterpret_cast<const uint4*>(key);
    for (uint32_t i = threadIdx.x; i < kFastSortSlots && base + i < a.slots; i += 256u) {
        const uint32_t e = key[i];
        uint32_t before = 0u;
        for (uint32_t q = 0; q < i / 4u; ++q) {
            const uint4 v = wide[q];
            before += (v.x == e ? 1u : 0u) + (v.y == e ? 1u : 0u) + (v.z == e ? 1u : 0u) + (v.w == e ? 1u : 0u);
        }
        for (uint32_t j = i & ~3u; j < i; ++j) before += key[j] == e ? 1u : 0u;
        a.order[a.first[blockIdx.x * kFastCandidates + e] + before] = base + i;
    }
    atlas_flow_done(gate);
}

// Grid (tokens, ceil(hidden / 2048)): the token's input as F16, one block of 16 columns a thread.
__global__ __launch_bounds__(128) void fast_inputs(FlowGate gate, FastExpertArgs a) {
    atlas_flow_wait(gate);
    const uint32_t b = blockIdx.y * 128u + threadIdx.x;
    if (b < a.hidden / 16u) {
        const float4* p = reinterpret_cast<const float4*>(scalar_load(a.inputs + blockIdx.x) + b * 16u);
        const float4 f[4] = {p[0], p[1], p[2], p[3]};
        FastPiece16 o;
#pragma unroll
        for (uint32_t q = 0; q < 4u; ++q) {
            o[2u * q] = static_cast<_Float16>(f[q].x), o[2u * q + 1u] = static_cast<_Float16>(f[q].z);
            o[8u + 2u * q] = static_cast<_Float16>(f[q].y), o[8u + 2u * q + 1u] = static_cast<_Float16>(f[q].w);
        }
        reinterpret_cast<FastPiece16*>(a.x + static_cast<uint64_t>(blockIdx.x) * (a.hidden + kFastPad))[b] = o;
    }
    atlas_flow_done(gate);
}

// The E2M1 values of four codes, one nibble per byte, times `scale`, as F16 in two dwords.
__device__ __forceinline__ void fast_codes(uint32_t nibbles, FastHalf2 scale, uint32_t& low, uint32_t& high) {
    const uint32_t top = __builtin_amdgcn_perm(0x46444240u, 0x3E3C3800u, nibbles & 0x07070707u) |
                         ((nibbles << 4) & 0x80808080u);
    const FastHalf2 l = __builtin_bit_cast(FastHalf2, __builtin_amdgcn_perm(top, 0u, 0x05000400u));
    const FastHalf2 h = __builtin_bit_cast(FastHalf2, __builtin_amdgcn_perm(top, 0u, 0x07000600u));
    low = __builtin_bit_cast(uint32_t, static_cast<FastHalf2>(l * scale));
    high = __builtin_bit_cast(uint32_t, static_cast<FastHalf2>(h * scale));
}

// The 16 scaled weights of one row and block from its two code words and its E4M3 scale byte, columns in the order
// 0,2,4,6 | 8,..,14 | 1,3,5,7 | 9,..,15. The scale's bits moved into F16 are 2^-8 of its value; 0x7F is NaN.
__device__ __forceinline__ FastPiece16 fast_weights(uint32_t w0, uint32_t w1, uint32_t byte) {
    const uint32_t bits = (byte & 0x7Fu) == 0x7Fu ? 0x7E00u : ((byte & 0x80u) << 8) | ((byte & 0x7Fu) << 7);
    const _Float16 s = __builtin_bit_cast(_Float16, static_cast<uint16_t>(bits)) * static_cast<_Float16>(256.0f);
    const FastHalf2 scale = {s, s};
    FastWords d;
    uint32_t low, high;
    fast_codes(w0 & 0x0F0F0F0Fu, scale, low, high), d[0] = low, d[1] = high;
    fast_codes(w1 & 0x0F0F0F0Fu, scale, low, high), d[2] = low, d[3] = high;
    fast_codes((w0 >> 4) & 0x0F0F0F0Fu, scale, low, high), d[4] = low, d[5] = high;
    fast_codes((w1 >> 4) & 0x0F0F0F0Fu, scale, low, high), d[6] = low, d[7] = high;
    return __builtin_bit_cast(FastPiece16, d);
}

// Where output row `row` goes, so that the next matrix reads its inputs in the order of `fast_weights`.
__device__ __forceinline__ uint32_t fast_piece_at(uint32_t row) {
    return (row & ~15u) | ((row & 15u) >> 1) | ((row & 1u) << 3);
}

// sum[slot][row] += X[slot][column] W[row][column]: lane (l16, half) passes row l16 of the weights and slot l16 of
// the inputs, and holds the sums of row l16 for the slots 2c + half.
__device__ __forceinline__ FastSum fast_mul_add(FastPiece16 x, FastPiece16 w, FastSum sum) {
#if defined(__GFX11__)
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(x, w, sum);
#else
    return sum;
#endif
}

// The shared-memory rows of a wave's 16 inputs or weights at step block `d`.
__device__ __forceinline__ FastPiece16 fast_row(const _Float16* shared, uint32_t row, uint32_t d) {
    return *reinterpret_cast<const FastPiece16*>(shared + row * kFastPitch + 16u * d);
}

// One item's sums over a matrix, four blocks of 16 columns a step. Thread (r, h) unpacks blocks 2h and 2h + 1 of
// weight row r and copies those of slot r; it reads a whole 128-byte line of codes at once, four steps' worth, and the
// next line while the current one is multiplied. Wave (wm, wn) multiplies weight rows 32 wm.. with slots 64 wn...
template <bool Up>
__device__ __forceinline__ void fast_body(const FastExpertArgs& a, const uint2 item) {
    __shared__ __align__(32) _Float16 weights[128u * kFastPitch];
    __shared__ __align__(32) _Float16 inputs[128u * kFastPitch];
    const uint32_t expert = (item.x & 0xFFFFu) < a.candidates ? item.x & 0xFFFFu : 0u;
    const uint32_t count = item.x >> 16, pos = item.y;
    const ExpertPointers* table = a.experts + expert;
    const unsigned char* codes = scalar_load(Up ? &table->gate_up_codes : &table->down_codes);
    const unsigned char* scales = scalar_load(Up ? &table->gate_up_scales : &table->down_scales);
    const float ts = scalar_load(scalar_load(Up ? &table->gate_up_tensor_scale : &table->down_tensor_scale));
    const uint32_t cols = Up ? a.hidden : a.intermediate, rows = Up ? a.intermediate : a.hidden, blocks = cols / 16u;
    const uint32_t lane = threadIdx.x % 32u, l16 = lane % 16u, half = lane / 16u;
    const uint32_t wm = threadIdx.x / 32u % 4u, wn = threadIdx.x / 128u;
    const uint32_t r = threadIdx.x / 2u, h = threadIdx.x % 2u;
    // Of gate and up, an even r is a gate row and the odd one after it the up row of the same number.
    const uint32_t row = Up ? blockIdx.y * 64u + r / 32u * 16u + r % 32u / 2u + r % 2u * rows : blockIdx.y * 128u + r;
    const uint4* row_codes = reinterpret_cast<const uint4*>(codes + static_cast<uint64_t>(row) * (cols / 2u)) + h;
    const FastScales* row_scales = reinterpret_cast<const FastScales*>(scales + static_cast<uint64_t>(row) * blocks);
    const uint32_t p = pos + (r < count ? r : 0u);  // past the item's slots the first one is repeated and not stored
    const FastPiece16* x = reinterpret_cast<const FastPiece16*>(
                               Up ? a.x + static_cast<uint64_t>(a.order[p] / a.top_k) * (a.hidden + kFastPad)
                                  : a.act + static_cast<uint64_t>(p) * (a.intermediate + kFastPad)) + 2u * h;
    // The rows of gate and up are 1024 bytes apart, so read from one column on they load a quarter of the memory
    // channels. Blocks therefore start at different columns, chosen by expert and rows, never by the chunk.
    const bool turns = Up && (blocks & (blocks - 1u)) == 0u;
    const uint32_t wrap = turns ? blocks - 1u : 0xFFFFFFFFu;
    const uint32_t turn = turns ? (32u * ((blockIdx.y + expert) % 4u)) & wrap : 0u;
    FastPiece16* weights_out = reinterpret_cast<FastPiece16*>(weights + r * kFastPitch + 32u * h);
    FastPiece16* inputs_out = reinterpret_cast<FastPiece16*>(inputs + r * kFastPitch + 32u * h);
    const uint32_t tiles = count > 64u * wn ? min(4u, (count - 64u * wn + 15u) / 16u) : 0u;
    FastSum sum[2][4];
#pragma unroll
    for (uint32_t s = 0; s < 2u; ++s)
#pragma unroll
        for (uint32_t t = 0; t < 4u; ++t) sum[s][t] = 0.0f;
    uint4 line[4], next[4];
    FastPiece16 x0 = x[turn], x1 = x[turn + 1u];
#pragma unroll
    for (uint32_t i = 0; i < 4u; ++i) next[i] = row_codes[turn / 2u + 2u * i];
    FastScales next_scales = row_scales[turn / 16u];
#pragma unroll 1
    for (uint32_t m = 0; m < blocks; m += 16u) {
#pragma unroll
        for (uint32_t i = 0; i < 4u; ++i) line[i] = next[i];
        const FastScales line_scales = next_scales;
        if (m + 16u < blocks) {
            const uint32_t to = (m + 16u + turn) & wrap;
#pragma unroll
            for (uint32_t i = 0; i < 4u; ++i) next[i] = row_codes[to / 2u + 2u * i];
            next_scales = row_scales[to / 16u];
        }
#pragma unroll
        for (uint32_t q = 0; q < 4u; ++q) {
            const uint32_t bytes = line_scales[q] >> (16u * h);
            weights_out[0] = fast_weights(line[q].x, line[q].y, bytes & 0xFFu);
            weights_out[1] = fast_weights(line[q].z, line[q].w, (bytes >> 8) & 0xFFu);
            inputs_out[0] = x0, inputs_out[1] = x1;
            if (m + 4u * q + 4u < blocks) {
                const uint32_t to = (m + 4u * q + 4u + turn) & wrap;
                x0 = x[to], x1 = x[to + 1u];
            }
            __syncthreads();
            // The two sides of a wave: gate and up of 16 rows, or two times 16 rows of down.
            const auto multiply = [&](uint32_t limit) {
#pragma unroll
                for (uint32_t d = 0; d < 4u; ++d) {
                    const FastPiece16 w0 = fast_row(weights, 32u * wm + (Up ? 2u * l16 : l16), d);
                    const FastPiece16 w1 = fast_row(weights, 32u * wm + (Up ? 2u * l16 + 1u : 16u + l16), d);
#pragma unroll
                    for (uint32_t t = 0; t < 4u; ++t) {
                        if (t >= limit) continue;
                        const FastPiece16 in = fast_row(inputs, 64u * wn + 16u * t + l16, d);
                        sum[0][t] = fast_mul_add(in, w0, sum[0][t]);
                        sum[1][t] = fast_mul_add(in, w1, sum[1][t]);
                    }
                }
            };
            if (tiles == 4u) {
                multiply(4u);
            } else if (tiles != 0u) {
                multiply(tiles);
            }
            __syncthreads();
        }
    }
#pragma unroll
    for (uint32_t t = 0; t < 4u; ++t) {
#pragma unroll
        for (uint32_t c = 0; c < 8u; ++c) {
            const uint32_t n = 64u * wn + 16u * t + 2u * c + half;
            if (n >= count) continue;
            const float v0 = atlas_q4_round(__fmul_rn(sum[0][t][c], ts), 1u);
            const float v1 = atlas_q4_round(__fmul_rn(sum[1][t][c], ts), 1u);
            if constexpr (Up) {
                const uint32_t out = blockIdx.y * 64u + wm * 16u + l16;
                a.act[static_cast<uint64_t>(pos + n) * (a.intermediate + kFastPad) + fast_piece_at(out)] =
                    static_cast<_Float16>(glu_value(v0, v1, 1u));
            } else {
                const uint32_t slot = a.order[pos + n], out = blockIdx.y * 128u + wm * 32u + l16;
                const float weight = a.weights[slot];
                uint16_t* to = a.contributions + static_cast<uint64_t>(slot) * (a.hidden + kFastPad) + out;
                to[0] = static_cast<uint16_t>(__float_as_uint(atlas_q4_round(__fmul_rn(v0, weight), 1u)) >> 16);
                to[16] = static_cast<uint16_t>(__float_as_uint(atlas_q4_round(__fmul_rn(v1, weight), 1u)) >> 16);
            }
        }
    }
}

// Grid (bound on the items, intermediate / 64 or hidden / 128). Blocks past the real count only count themselves done.
template <bool Up>
__global__ __launch_bounds__(256) void fast_expert(FlowGate gate, FastExpertArgs a) {
    atlas_flow_wait(gate);
    if (blockIdx.x < scalar_load(a.count)) fast_body<Up>(a, a.items[blockIdx.x]);
    atlas_flow_done(gate);
}

// Grid (tokens, ceil(hidden / 512)), two columns a thread: `large_reduce` on BF16 contributions.
__global__ __launch_bounds__(256) void fast_reduce(FlowGate gate, FastExpertArgs a) {
    atlas_flow_wait(gate);
    const uint32_t pair = blockIdx.y * 256u + threadIdx.x;
    if (pair < a.hidden / 2u) {
        const uint32_t stride = (a.hidden + kFastPad) / 2u;
        const uint32_t* part = reinterpret_cast<const uint32_t*>(a.contributions) +
                               static_cast<uint64_t>(blockIdx.x) * a.top_k * stride + pair;
        uint32_t v[kFastTopK];
#pragma unroll
        for (uint32_t e = 0; e < kFastTopK; ++e) v[e] = e < a.top_k ? part[e * stride] : 0u;
        float low = 0.0f, high = 0.0f;
#pragma unroll
        for (uint32_t e = 0; e < kFastTopK; ++e) {
            low = atlas_q4_round(__fadd_rn(low, __uint_as_float(v[e] << 16)), 1u);
            high = atlas_q4_round(__fadd_rn(high, __uint_as_float(v[e] & 0xFFFF0000u)), 1u);
        }
        reinterpret_cast<float2*>(scalar_load(a.outputs + blockIdx.x))[pair] = make_float2(low, high);
    }
    atlas_flow_done(gate);
}

// Lays the fast tables out in the large scratch. False when the fast kernels do not serve the operation. That depends
// on the geometry alone: the tables of `kLargeRows` tokens must fit, however few the call has, so that every call of a
// sequence gets the same kernels.
bool fast_layout(const AtlasHipRoutedRowsV1& x, unsigned char* scratch, uint64_t scratch_bytes, FastExpertArgs& a) {
    if (x.bf16_rounding == 0u || x.top_k > kFastTopK || x.candidates > kFastCandidates || x.hidden % 256u != 0u ||
        x.intermediate % 256u != 0u || !atlas_fast_wmma_device()) {
        return false;
    }
    uint64_t end = 0u;
    uint64_t at[8];
    const auto place = [&](uint64_t rows) {
        const uint64_t slots = rows * x.top_k;
        const uint64_t bytes[8] = {16u,
                                   atlas_ceil_div(slots, kFastSortSlots) * kFastCandidates * 4u,
                                   slots * 4u,
                                   slots * 8u,
                                   rows * 24u,
                                   rows * (x.hidden + kFastPad) * 2u,
                                   slots * (x.intermediate + kFastPad) * 2u,
                                   slots * (x.hidden + kFastPad) * 2u};
        end = 0u;
        for (uint32_t i = 0; i < 8u; ++i) {
            at[i] = end;
            end += (bytes[i] + 255u) / 256u * 256u;
        }
    };
    place(kLargeRows);
    if (end > scratch_bytes) return false;
    place(x.rows);
    if (end > scratch_bytes) return false;
    uint64_t* pointers = reinterpret_cast<uint64_t*>(scratch + at[4]);
    a.count = reinterpret_cast<uint32_t*>(scratch + at[0]);
    a.first = reinterpret_cast<uint32_t*>(scratch + at[1]);
    a.order = reinterpret_cast<uint32_t*>(scratch + at[2]);
    a.items = reinterpret_cast<uint2*>(scratch + at[3]);
    a.inputs = reinterpret_cast<const float* const*>(pointers);
    a.outputs = reinterpret_cast<float* const*>(pointers + 2u * x.rows);
    a.x = reinterpret_cast<_Float16*>(scratch + at[5]);
    a.act = reinterpret_cast<_Float16*>(scratch + at[6]);
    a.contributions = reinterpret_cast<uint16_t*>(scratch + at[7]);
    a.experts = reinterpret_cast<const ExpertPointers*>(atlas_bytes_at(x.table, x.table_offset));
    a.hidden = static_cast<uint32_t>(x.hidden);
    a.intermediate = static_cast<uint32_t>(x.intermediate);
    a.slots = x.rows * x.top_k;
    a.top_k = x.top_k;
    a.candidates = x.candidates;
    return true;
}

// An expert of n slots makes ceil(n / 128) items.
uint32_t fast_item_bound(uint32_t slots, uint32_t candidates) {
    const uint32_t experts = candidates < slots ? candidates : slots;
    const uint32_t bound = (slots + (kFastItemSlots - 1u) * experts) / kFastItemSlots;
    return bound < slots ? bound : slots;
}

// Grouping, inputs, gate-up, down and the per-token sum; each launch waits for the one before it.
int32_t launch_fast_experts(const AtlasHipRoutedRowsV1& x, const FastExpertArgs& a) {
    int32_t status = launch_large_pointers(x, reinterpret_cast<uint64_t*>(const_cast<float**>(a.inputs)));
    if (status != 0) return status;
    const dim3 sorts(static_cast<uint32_t>(atlas_ceil_div(a.slots, kFastSortSlots)));
    status = ATLAS_HIP_FLOW(fast_count, sorts, dim3(256), 0, nullptr, a);
    if (status != 0) return status;
    status = ATLAS_HIP_FLOW(fast_plan, dim3(1), dim3(256), 0, nullptr, a);
    if (status != 0) return status;
    status = ATLAS_HIP_FLOW(fast_place, sorts, dim3(256), 0, nullptr, a);
    if (status != 0) return status;
    const dim3 inputs(x.rows, static_cast<uint32_t>(atlas_ceil_div(a.hidden, 2048u)));
    status = ATLAS_HIP_FLOW(fast_inputs, inputs, dim3(128), 0, nullptr, a);
    if (status != 0) return status;
    const uint32_t items = fast_item_bound(a.slots, a.candidates);
    status = ATLAS_HIP_FLOW((fast_expert<true>), dim3(items, a.intermediate / 64u), dim3(256), 0, nullptr, a);
    if (status != 0) return status;
    status = ATLAS_HIP_FLOW((fast_expert<false>), dim3(items, a.hidden / 128u), dim3(256), 0, nullptr, a);
    if (status != 0) return status;
    const dim3 sums(x.rows, static_cast<uint32_t>(atlas_ceil_div(a.hidden, 512u)));
    return ATLAS_HIP_FLOW(fast_reduce, sums, dim3(256), 0, nullptr, a);
}
}  // namespace

#endif
