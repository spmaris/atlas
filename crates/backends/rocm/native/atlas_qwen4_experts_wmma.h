#ifndef ATLAS_QWEN4_EXPERTS_WMMA_H
#define ATLAS_QWEN4_EXPERTS_WMMA_H

#include "atlas_qwen4_experts_large.h"
#include "atlas_qwen4_fast_int8.h"

#pragma clang fp contract(off)

// The fast form of the large routed experts: the same grouping and per-token sum as `atlas_qwen4_experts_large.h`,
// with gate-up and down run by the matrix instructions on F16 copies of the activations and the E2M1 weights. The
// weights are exact. A BF16 activation is exact between about 6.1e-5 and 65504 in magnitude; smaller ones can lose
// bits and larger ones become infinite. The largest activation measured on real prompts was 352. A tile is up to 16
// slots of one expert, an item up to two tiles. A slot's output is computed from its own activations and its expert's
// weights alone, at any position of any tile, so its bits do not depend on which other slots are read with it. Bits
// differ from the exact kernels in the order of the sums: one accumulator over the blocks in increasing order, and the
// order inside a block is the hardware's.
namespace {
constexpr uint32_t kWmmaSlots = 16u;    // slots of a tile
constexpr uint32_t kWmmaTiles = 2u;     // tiles of an item: more spill the accumulators
constexpr uint32_t kWmmaThreads = 64u;  // two waves, 16 output rows each

typedef _Float16 WmmaPiece __attribute__((ext_vector_type(16)));
typedef float WmmaSum __attribute__((ext_vector_type(8)));
typedef uint32_t WmmaWords __attribute__((ext_vector_type(8)));

struct WmmaArgs {
    LargeArgs a;         // `count` holds the items, then the tiles; `groups` holds the items (expert | tiles << 16, first)
    const uint2* tiles;  // (expert | slots << 16, first position in `order`)
    _Float16* packed;    // [tile][block of 16 columns][16 slots][16]
};

// Elements of a 16-column block in the order the codes expand in: 0,2,4,6 | 8,..,14 | 1,3,5,7 | 9,..,15.
__device__ __forceinline__ uint32_t wmma_element(uint32_t i) { return i < 8u ? 2u * i : 2u * (i - 8u) + 1u; }

// Grid (bound on the tiles, columns / 64): every lane copies one slot's 16 values of a block; a wave's two halves
// take two blocks. Slots past the tile's count are zero.
template <bool Down>
__global__ __launch_bounds__(kWmmaThreads) void wmma_pack(FlowGate gate, WmmaArgs w) {
    atlas_flow_wait(gate);
    const LargeArgs& a = w.a;
    if (blockIdx.x < scalar_load(a.count + 1)) {
        const uint32_t wave = threadIdx.x / 32u, lane = threadIdx.x % 32u, l16 = lane % 16u, half = lane / 16u;
        const uint64_t cols = Down ? a.intermediate : a.hidden;
        const uint32_t blocks = static_cast<uint32_t>(cols / kWmmaSlots);
        const uint2 tile = w.tiles[blockIdx.x];
        const uint32_t count = tile.x >> 16;
        uint32_t slot = 0u;
        const float* x = nullptr;
        if (l16 < count) {
            const uint32_t s = a.order[tile.y + l16];
            slot = s < a.slots ? s : 0u;
            x = Down ? a.activations[slot / a.top_k] + static_cast<uint64_t>(slot % a.top_k) * a.intermediate
                     : a.inputs[slot / a.top_k];
        }
        for (uint32_t b = blockIdx.y * 4u + wave * 2u + half; b < blocks; b += gridDim.y * 4u) {
            float v[16];
#pragma unroll
            for (uint32_t i = 0; i < 16u; ++i) v[i] = 0.0f;
            if (x != nullptr) {
                const float4* p = reinterpret_cast<const float4*>(x + b * 16u);
#pragma unroll
                for (uint32_t q = 0; q < 4u; ++q) {
                    const float4 f = p[q];
                    v[4u * q] = f.x, v[4u * q + 1u] = f.y, v[4u * q + 2u] = f.z, v[4u * q + 3u] = f.w;
                }
            }
            WmmaPiece out;
#pragma unroll
            for (uint32_t i = 0; i < 16u; ++i) out[i] = static_cast<_Float16>(v[wmma_element(i)]);
            reinterpret_cast<WmmaPiece*>(w.packed)[(static_cast<uint64_t>(blockIdx.x) * blocks + b) * 16u + l16] = out;
        }
    }
    atlas_flow_done(gate);
}

// The E2M1 values of four codes, one nibble per byte, as F16 in two dwords.
__device__ __forceinline__ void wmma_codes(uint32_t nibbles, uint32_t& low, uint32_t& high) {
    const uint32_t top = __builtin_amdgcn_perm(0x46444240u, 0x3E3C3800u, nibbles & 0x07070707u) |
                         ((nibbles << 4) & 0x80808080u);
    low = __builtin_amdgcn_perm(top, 0u, 0x05000400u);
    high = __builtin_amdgcn_perm(top, 0u, 0x07000600u);
}

// The 16 weights of one row and block from its two code words, in `wmma_element` order.
__device__ __forceinline__ WmmaPiece wmma_weights(uint32_t w0, uint32_t w1) {
    WmmaWords d;
    uint32_t low, high;
    wmma_codes(w0 & 0x0F0F0F0Fu, low, high), d[0] = low, d[1] = high;
    wmma_codes(w1 & 0x0F0F0F0Fu, low, high), d[2] = low, d[3] = high;
    wmma_codes((w0 >> 4) & 0x0F0F0F0Fu, low, high), d[4] = low, d[5] = high;
    wmma_codes((w1 >> 4) & 0x0F0F0F0Fu, low, high), d[6] = low, d[7] = high;
    return __builtin_bit_cast(WmmaPiece, d);
}

// The 16 rows from `r0` of an expert's gate and up (`Up`) or down matrix for NT tiles. C[slot][row] is the sum of
// X[slot][column] W[row][column]: lane (l16, half) holds row l16 of the weights and the outputs of slots 2c + half.
template <uint32_t NT, bool Up>
__device__ __forceinline__ void wmma_body(const WmmaArgs& w, uint32_t expert, uint32_t first_tile, uint32_t r0) {
    const LargeArgs& a = w.a;
    const ExpertPointers* table = a.experts + expert;
    const unsigned char* codes = scalar_load(Up ? &table->gate_up_codes : &table->down_codes);
    const unsigned char* scales = scalar_load(Up ? &table->gate_up_scales : &table->down_scales);
    const float ts = scalar_load(scalar_load(Up ? &table->gate_up_tensor_scale : &table->down_tensor_scale));
    const uint64_t cols = Up ? a.hidden : a.intermediate;
    const uint64_t rows = Up ? a.intermediate : a.hidden;
    const uint32_t blocks = static_cast<uint32_t>(cols / 16u);
    const uint32_t lane = threadIdx.x % 32u, l16 = lane % 16u, half = lane / 16u;
    constexpr uint32_t S = Up ? 2u : 1u;
    float acc[S][NT][8];
#pragma unroll
    for (uint32_t s = 0; s < S; ++s)
#pragma unroll
        for (uint32_t t = 0; t < NT; ++t)
#pragma unroll
            for (uint32_t c = 0; c < 8u; ++c) acc[s][t][c] = 0.0f;
    const uint32_t row = r0 + l16;
    const uint4* row_codes[S];
    const unsigned char* row_scales[S];
#pragma unroll
    for (uint32_t s = 0; s < S; ++s) {
        row_codes[s] = reinterpret_cast<const uint4*>(codes + (row + s * rows) * (cols / 2u));
        row_scales[s] = scales + (row + s * rows) * (cols / 16u);
    }
    for (uint32_t b = 0; b < blocks; b += 4u) {
        uint4 words[S][2];
        uint32_t bytes[S];
#pragma unroll
        for (uint32_t s = 0; s < S; ++s) {
            words[s][0] = row_codes[s][b / 2u];
            words[s][1] = row_codes[s][b / 2u + 1u];
            bytes[s] = *reinterpret_cast<const uint32_t*>(row_scales[s] + b);
        }
#pragma unroll
        for (uint32_t d = 0; d < 4u; ++d) {
            WmmaPiece weights[S];
            float scale[S];
#pragma unroll
            for (uint32_t s = 0; s < S; ++s) {
                const uint4 v = words[s][d / 2u];
                weights[s] = wmma_weights((d & 1u) != 0u ? v.z : v.x, (d & 1u) != 0u ? v.w : v.y);
                scale[s] = __fmul_rn(e4m3_value((bytes[s] >> (8u * d)) & 0xFFu), ts);
            }
#pragma unroll
            for (uint32_t t = 0; t < NT; ++t) {
                const uint64_t at = (static_cast<uint64_t>(first_tile + t) * blocks + b + d) * 16u + l16;
                [[maybe_unused]] const WmmaPiece x = reinterpret_cast<const WmmaPiece*>(w.packed)[at];
#pragma unroll
                for (uint32_t s = 0; s < S; ++s) {
                    WmmaSum r = 0.0f;
#if defined(__GFX11__)
                    r = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(x, weights[s], r);
#endif
#pragma unroll
                    for (uint32_t c = 0; c < 8u; ++c) acc[s][t][c] = __builtin_fmaf(r[c], scale[s], acc[s][t][c]);
                }
            }
        }
    }
#pragma unroll
    for (uint32_t t = 0; t < NT; ++t) {
        const uint2 tile = w.tiles[first_tile + t];
        const uint32_t count = tile.x >> 16;
#pragma unroll
        for (uint32_t c = 0; c < 8u; ++c) {
            const uint32_t n = 2u * c + half;
            if (n >= count) continue;
            const uint32_t s = a.order[tile.y + n];
            const uint32_t slot = s < a.slots ? s : 0u;
            if constexpr (Up) {
                float* out = a.activations[slot / a.top_k] + static_cast<uint64_t>(slot % a.top_k) * a.intermediate;
                out[row] = glu_value(atlas_q4_round(acc[0][t][c], a.bf16), atlas_q4_round(acc[1][t][c], a.bf16),
                                     a.bf16);
            } else {
                a.contributions[static_cast<uint64_t>(slot) * a.hidden + row] =
                    atlas_q4_round(__fmul_rn(atlas_q4_round(acc[0][t][c], a.bf16), a.weights[slot]), a.bf16);
            }
        }
    }
}

// Grid (bound on the items, rows / 32). Items of two tiles come first.
template <bool Up>
__global__ __launch_bounds__(kWmmaThreads) void wmma_expert(FlowGate gate, WmmaArgs w) {
    atlas_flow_wait(gate);
    if (blockIdx.x < scalar_load(w.a.count)) {
        const uint2 item = w.a.groups[blockIdx.x];
        const uint32_t expert = (item.x & 0xFFFFu) < w.a.candidates ? item.x & 0xFFFFu : 0u;
        const uint32_t r0 = (blockIdx.y * (kWmmaThreads / 32u) + threadIdx.x / 32u) * 16u;
        if ((item.x >> 16) == 2u) {
            wmma_body<2u, Up>(w, expert, item.y, r0);
        } else {
            wmma_body<1u, Up>(w, expert, item.y, r0);
        }
    }
    atlas_flow_done(gate);
}

// An expert of n slots makes ceil(n / per) groups of `per` slots, at most (slots + (per - 1) * experts) / per.
uint32_t wmma_bound(uint32_t slots, uint32_t candidates, uint32_t per) {
    const uint32_t experts = candidates < slots ? candidates : slots;
    const uint32_t bound = static_cast<uint32_t>((slots + static_cast<uint64_t>(per - 1u) * experts) / per);
    return bound < slots ? bound : slots;
}

// Lays the fast tables out in `scratch`, after `large_layout`. False when the fast kernels do not serve the call:
// no matrix instructions, or less scratch than the tiles of this call may need.
bool wmma_layout(const LargeArgs& a, void* scratch, uint64_t scratch_bytes, WmmaArgs& w) {
    const uint64_t cols = a.hidden > a.intermediate ? a.hidden : a.intermediate;
    const uint64_t tiles = wmma_bound(a.slots, a.candidates, kWmmaSlots);
    const uint64_t table = (tiles * sizeof(uint2) + 15u) / 16u * 16u;
    if (scratch == nullptr || scratch_bytes < table + tiles * cols * kWmmaSlots * sizeof(_Float16) ||
        !atlas_fast_wmma_device()) {
        return false;
    }
    w.a = a;
    w.tiles = static_cast<const uint2*>(scratch);
    w.packed = reinterpret_cast<_Float16*>(static_cast<unsigned char*>(scratch) + table);
    return true;
}

// `launch_large` with the fast gate-up and down; each launch waits for the one before it, so both can pack into the
// same scratch.
int32_t launch_large_wmma(const WmmaArgs& w, uint32_t rows) {
    const LargeArgs& a = w.a;
    int32_t status = ATLAS_HIP_FLOW((large_group<true>), dim3(1), dim3(256), 0, nullptr, a,
                                    const_cast<uint2*>(w.tiles));
    if (status != 0) return status;
    const uint32_t tiles = wmma_bound(a.slots, a.candidates, kWmmaSlots);
    const uint32_t items = wmma_bound(a.slots, a.candidates, kWmmaSlots * kWmmaTiles);
    const uint32_t hidden = static_cast<uint32_t>(a.hidden);
    const uint32_t intermediate = static_cast<uint32_t>(a.intermediate);
    status = ATLAS_HIP_FLOW((wmma_pack<false>), dim3(tiles, hidden / kWmmaThreads), dim3(kWmmaThreads), 0, nullptr, w);
    if (status != 0) return status;
    status = ATLAS_HIP_FLOW((wmma_expert<true>), dim3(items, intermediate / 32u), dim3(kWmmaThreads), 0, nullptr, w);
    if (status != 0) return status;
    status = ATLAS_HIP_FLOW((wmma_pack<true>), dim3(tiles, intermediate / kWmmaThreads), dim3(kWmmaThreads), 0, nullptr,
                            w);
    if (status != 0) return status;
    status = ATLAS_HIP_FLOW((wmma_expert<false>), dim3(items, hidden / 32u), dim3(kWmmaThreads), 0, nullptr, w);
    if (status != 0) return status;
    const dim3 sums(rows, static_cast<uint32_t>(atlas_ceil_div(a.hidden, 256u)));
    return ATLAS_HIP_FLOW(large_reduce, sums, dim3(256), 0, nullptr, a);
}
}  // namespace

#endif
