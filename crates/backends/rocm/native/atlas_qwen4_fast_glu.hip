// The fast shared-expert tail: GLU, int8 down product and gated add of a whole prompt chunk, the down product run by the
// matrix instructions on F16 copies of the activations and the int8 codes. Not bit-identical to the exact kernels
// (atlas_qwen4_glu_rows.inc), which serve everything this file does not.
//
// The codes are exact in F16. A BF16 activation is exact between about 6.1e-5 and 65504 in magnitude; smaller ones can
// lose bits and larger ones become infinite. So the products are those of the exact kernels and only the order of the
// sum differs: blocks of 16 columns in increasing order, the order inside a block being the hardware's. A token's
// output is computed from its own activations alone, at any position of any tile, so its bits do not depend on the
// other tokens of the call.
#include "atlas_hip_bridge.h"
#include "atlas_qwen4_common.h"
#include "atlas_qwen4_fast_int8.h"

#include <atomic>

#pragma clang fp contract(off)

namespace {
constexpr uint32_t kGluMin = 17u;       // fewer tokens keep the exact kernels, as in atlas_qwen4_fast_linear.hip
constexpr uint32_t kGluTokens = 512u;   // per multiply launch
constexpr uint32_t kGluColumns = 2048u;
constexpr uint32_t kGluSlice = 192u;    // tokens per pack launch: their addresses go by value
constexpr uint32_t kGluThreads = 64u;   // two waves
constexpr uint32_t kGluTile = 16u;      // tokens, output rows and columns of one matrix instruction
constexpr uint32_t kGluTiles = 2u;      // token tiles per wave, sharing one read of 16 weight rows
constexpr uint32_t kGluPackWaves = 2u;  // waves per token of a pack launch
constexpr uint32_t kGluUnit = 16u;      // bytes per step of a packed address
// Scratch: F16 activations [token tile][block of 16 columns][16 tokens][16], then per token the output and base
// addresses and the rounded sigmoid gate.
constexpr uint64_t kGluOutputAt = static_cast<uint64_t>(kGluTokens) * kGluColumns * sizeof(_Float16);
constexpr uint64_t kGluBaseAt = kGluOutputAt + kGluTokens * 8u;
constexpr uint64_t kGluGateAt = kGluBaseAt + kGluTokens * 8u;
constexpr uint64_t kGluScratchBytes = kGluGateAt + kGluTokens * 4u;
static_assert(kGluScratchBytes == 2107392u, "keep the figure in atlas_hip_bridge.h equal");

typedef _Float16 GluPiece __attribute__((ext_vector_type(16)));
typedef _Float16 GluHalf __attribute__((ext_vector_type(8)));
typedef _Float16 GluPair __attribute__((ext_vector_type(2)));
typedef float GluSum __attribute__((ext_vector_type(8)));
typedef uint32_t GluWords __attribute__((ext_vector_type(8)));

enum GluOperand : uint32_t { kGluGate, kGluUp, kGluBase, kGluLogit, kGluOutput, kGluOperands };

// Addresses of a slice's operands, in units of kGluUnit bytes from `origin`.
struct GluSlice {
    const unsigned char* origin;
    uint32_t at[kGluOperands][kGluSlice];
};
static_assert(sizeof(FlowGate) + sizeof(GluSlice) + 64u <= 4096u, "kernel arguments exceed 4 KiB");

// Grid (tokens / 2, kGluPackWaves): a wave takes one token, a lane 8 columns at a time. Tokens `first..first + count`
// of the batch.
__global__ __launch_bounds__(kGluThreads) void fast_glu_pack(FlowGate gate, GluSlice from, unsigned char* scratch,
                                                             uint32_t first, uint32_t count, uint32_t columns) {
    atlas_flow_wait(gate);
    const uint32_t local = blockIdx.x * (kGluThreads / 32u) + threadIdx.x / 32u;
    const uint32_t lane = blockIdx.y * 32u + threadIdx.x % 32u;
    if (local < count) {
        const uint32_t m = first + local, blocks = columns / kGluTile;
        auto operand = [&](GluOperand k) {
            return reinterpret_cast<const float*>(from.origin + static_cast<uint64_t>(from.at[k][local]) * kGluUnit);
        };
        if (lane == 0u) {
            reinterpret_cast<const float**>(scratch + kGluOutputAt)[m] = operand(kGluOutput);
            reinterpret_cast<const float**>(scratch + kGluBaseAt)[m] = operand(kGluBase);
            reinterpret_cast<float*>(scratch + kGluGateAt)[m] =
                atlas_q4_round(atlas_q4_sigmoid(operand(kGluLogit)[0]), 1u);
        }
        const float4* gates = reinterpret_cast<const float4*>(operand(kGluGate));
        const float4* ups = reinterpret_cast<const float4*>(operand(kGluUp));
        for (uint32_t b = lane; b < blocks * 2u; b += kGluPackWaves * 32u) {
            GluHalf out;
#pragma unroll
            for (uint32_t q = 0; q < 2u; ++q) {
                const float4 g = gates[b * 2u + q], u = ups[b * 2u + q];
                out[4u * q] = static_cast<_Float16>(glu_value(g.x, u.x, 1u));
                out[4u * q + 1u] = static_cast<_Float16>(glu_value(g.y, u.y, 1u));
                out[4u * q + 2u] = static_cast<_Float16>(glu_value(g.z, u.z, 1u));
                out[4u * q + 3u] = static_cast<_Float16>(glu_value(g.w, u.w, 1u));
            }
            const uint64_t piece = (static_cast<uint64_t>(m / kGluTile) * blocks + b / 2u) * kGluTile + m % kGluTile;
            reinterpret_cast<GluHalf*>(scratch)[piece * 2u + b % 2u] = out;
        }
    }
    atlas_flow_done(gate);
}

// 16 int8 codes as F16: the code plus 128 goes into the low significand bits of 1024, and subtracting 1152 is exact.
__device__ __forceinline__ GluPiece glu_codes(const FastPiece& codes) {
    GluWords d;
    const GluPair bias = static_cast<_Float16>(1152.0f);
#pragma unroll
    for (uint32_t i = 0; i < 4u; ++i) {
        const uint32_t w = static_cast<uint32_t>(codes[i]) ^ 0x80808080u;
        const GluPair low = __builtin_bit_cast(GluPair, __builtin_amdgcn_perm(0x64646464u, w, 0x04010400u));
        const GluPair high = __builtin_bit_cast(GluPair, __builtin_amdgcn_perm(0x64646464u, w, 0x04030402u));
        d[2u * i] = __builtin_bit_cast(uint32_t, low - bias);
        d[2u * i + 1u] = __builtin_bit_cast(uint32_t, high - bias);
    }
    return __builtin_bit_cast(GluPiece, d);
}

struct GluMul {
    const FastPiece* weights;  // checkpoint order [rows][columns]
    const float* scales;
    const unsigned char* scratch;
    uint32_t used, columns, rows;
};

// Grid (token tiles / kGluTiles, rows / 32). C[token][row] is the sum of X[token][column] W[row][column]: lane
// (l16, half) holds row l16 of the weights and the outputs of tokens 2c + half.
__global__ __launch_bounds__(kGluThreads) void fast_glu_down(FlowGate gate, GluMul a) {
    atlas_flow_wait(gate);
    const uint32_t lane = threadIdx.x % 32u, l16 = lane % 16u, half = lane / 16u;
    const uint32_t blocks = a.columns / kGluTile, tiles = (a.used + kGluTile - 1u) / kGluTile;
    const uint32_t first = blockIdx.x * kGluTiles;
    const uint32_t row = (blockIdx.y * (kGluThreads / 32u) + threadIdx.x / 32u) * kGluTile + l16;
    // Rows come in whole tiles, so a wave past the last row has no row at all.
    if (row < a.rows) {
        GluSum sum[kGluTiles];
#pragma unroll
        for (uint32_t n = 0; n < kGluTiles; ++n) sum[n] = 0.0f;
        const FastPiece* codes = a.weights + static_cast<uint64_t>(row) * blocks;
        for (uint32_t b = 0; b < blocks; b += 4u) {
            FastPiece ahead[4];
#pragma unroll
            for (uint32_t k = 0; k < 4u; ++k) ahead[k] = codes[b + k];
#pragma unroll
            for (uint32_t k = 0; k < 4u; ++k) {
                [[maybe_unused]] const GluPiece w = glu_codes(ahead[k]);
#pragma unroll
                for (uint32_t n = 0; n < kGluTiles; ++n) {
                    // Tiles past the last one repeat it; their results are not stored.
                    const uint32_t tile = first + n < tiles ? first + n : tiles - 1u;
                    [[maybe_unused]] const GluPiece x = reinterpret_cast<const GluPiece*>(
                        a.scratch)[(static_cast<uint64_t>(tile) * blocks + b + k) * kGluTile + l16];
#if defined(__GFX11__)
                    sum[n] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(x, w, sum[n]);
#endif
                }
            }
        }
        const float scale = a.scales[row];
#pragma unroll
        for (uint32_t n = 0; n < kGluTiles; ++n) {
#pragma unroll
            for (uint32_t c = 0; c < 8u; ++c) {
                const uint32_t m = (first + n) * kGluTile + 2u * c + half;
                if (m >= a.used) continue;
                const float* base = reinterpret_cast<const float* const*>(a.scratch + kGluBaseAt)[m];
                float* output = reinterpret_cast<float* const*>(a.scratch + kGluOutputAt)[m];
                const float open = reinterpret_cast<const float*>(a.scratch + kGluGateAt)[m];
                output[row] = gated_add_value(base[row], open, atlas_q4_round(__fmul_rn(scale, sum[n][c]), 1u), 1u);
            }
        }
    }
    atlas_flow_done(gate);
}

// Fills `slice` with the addresses of tokens `first..first + count`. False when one is not a multiple of kGluUnit
// bytes or lies too far from the others.
bool glu_slice(const void* const* const (&operands)[kGluOperands], const uint64_t* const (&offsets)[kGluOperands],
               uint32_t first, uint32_t count, GluSlice& slice) {
    uintptr_t low = UINTPTR_MAX;
    for (uint32_t k = 0; k < kGluOperands; ++k) {
        for (uint32_t n = first; n < first + count; ++n) {
            const uintptr_t at = reinterpret_cast<uintptr_t>(operands[k][n]) + offsets[k][n];
            if (at % kGluUnit != 0u) return false;
            low = at < low ? at : low;
        }
    }
    slice.origin = reinterpret_cast<const unsigned char*>(low);
    for (uint32_t k = 0; k < kGluOperands; ++k) {
        for (uint32_t n = 0; n < count; ++n) {
            const uintptr_t at = reinterpret_cast<uintptr_t>(operands[k][first + n]) + offsets[k][first + n];
            const uint64_t units = (at - low) / kGluUnit;
            if (units > UINT32_MAX) return false;
            slice.at[k][n] = static_cast<uint32_t>(units);
        }
    }
    return true;
}

std::atomic<uint64_t> fast_glu_engaged{0};
}  // namespace

// Returns -1, before launching anything, when it does not serve the call. The caller has validated every span.
extern "C" int32_t atlas_hip_fast_glu_linear_gated_add_rows_v1(
    const void* const* gates, const uint64_t* gate_offsets, const void* const* ups, const uint64_t* up_offsets,
    const void* weights, uint64_t weight_offset, const void* scales, uint64_t scales_offset, uint64_t columns,
    uint64_t rows, uint32_t bf16_rounding, const void* const* bases, const uint64_t* base_offsets,
    const void* const* logits, const uint64_t* logit_offsets, void* const* outputs, const uint64_t* output_offsets,
    uint32_t used, void* scratch, uint64_t scratch_bytes) {
    if (gates == nullptr || gate_offsets == nullptr || ups == nullptr || up_offsets == nullptr || bases == nullptr ||
        base_offsets == nullptr || logits == nullptr || logit_offsets == nullptr || outputs == nullptr ||
        output_offsets == nullptr || scratch == nullptr || used == 0u || columns == 0u || rows == 0u ||
        bf16_rounding > 1u || rows > UINT64_MAX / columns ||
        !atlas_q4_valid_span(weights, weight_offset, rows * columns, 1u) ||
        !atlas_q4_valid_span(scales, scales_offset, rows, 4u)) {
        return atlas_q4_invalid();
    }
    const unsigned char* codes = atlas_bytes_at(weights, weight_offset);
    if (used < kGluMin || bf16_rounding == 0u || columns % 64u != 0u || columns > kGluColumns ||
        rows % kGluTile != 0u || rows / kGluTile > atlas_max_grid || scratch_bytes < kGluScratchBytes ||
        !atlas_q4_vector_rows(codes, columns, 1u) || !atlas_fast_wmma_device()) {
        return -1;
    }
    const void* const* const operands[kGluOperands] = {gates, ups, bases, logits,
                                                       const_cast<const void* const*>(outputs)};
    const uint64_t* const offsets[kGluOperands] = {gate_offsets, up_offsets, base_offsets, logit_offsets,
                                                   output_offsets};
    GluSlice slice = {};
    for (uint32_t first = 0; first < used; first += kGluSlice) {
        const uint32_t count = used - first < kGluSlice ? used - first : kGluSlice;
        if (!glu_slice(operands, offsets, first, count, slice)) return -1;
    }
    GluMul mul = {reinterpret_cast<const FastPiece*>(codes), atlas_input_at(scales, scales_offset),
                  static_cast<const unsigned char*>(scratch), 0u, static_cast<uint32_t>(columns),
                  static_cast<uint32_t>(rows)};
    // Every launch is gated on all earlier ones, so reuse of the scratch is ordered.
    for (uint32_t start = 0; start < used; start += kGluTokens) {
        mul.used = used - start < kGluTokens ? used - start : kGluTokens;
        for (uint32_t first = 0; first < mul.used; first += kGluSlice) {
            const uint32_t count = mul.used - first < kGluSlice ? mul.used - first : kGluSlice;
            if (!glu_slice(operands, offsets, start + first, count, slice)) return atlas_q4_invalid();
            const int32_t status = ATLAS_HIP_FLOW(
                fast_glu_pack, dim3(static_cast<uint32_t>(atlas_ceil_div(count, kGluThreads / 32u)), kGluPackWaves),
                dim3(kGluThreads), 0, nullptr, slice, static_cast<unsigned char*>(scratch), first, count, mul.columns);
            if (status != 0) return status;
        }
        const dim3 grid(static_cast<uint32_t>(atlas_ceil_div(mul.used, kGluTiles * kGluTile)),
                        static_cast<uint32_t>(atlas_ceil_div(rows, kGluTile * (kGluThreads / 32u))));
        const int32_t status = ATLAS_HIP_FLOW(fast_glu_down, grid, dim3(kGluThreads), 0, nullptr, mul);
        if (status != 0) return status;
    }
    fast_glu_engaged.fetch_add(1u, std::memory_order_relaxed);
    return 0;
}

extern "C" uint64_t atlas_hip_fast_glu_engaged_v1(void) { return fast_glu_engaged.load(std::memory_order_relaxed); }
