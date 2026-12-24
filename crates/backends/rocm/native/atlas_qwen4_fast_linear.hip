// Fast linear arithmetic: int8 rows with one scale each against inputs re-quantised to int8 with one scale per 32
// columns, multiplied with WMMA. Not bit-identical to the exact kernels; the exact ones serve everything this file
// does not.
#include "atlas_hip_bridge.h"
#include "atlas_qwen4_common.h"
#include "atlas_qwen4_fast_int8.h"

#include <atomic>

#pragma clang fp contract(off)

namespace {
constexpr uint32_t kFastMin = 17u;       // fewer inputs keep the exact kernels
constexpr uint32_t kFastInputs = 512u;   // per multiply launch
constexpr uint32_t kFastColumns = 4096u;
constexpr uint32_t kFastSegments = 4u;
constexpr uint32_t kFastSlice = 64u;     // inputs per quantise launch: their pointers go by value
constexpr uint32_t kQuantThreads = 128u;
constexpr uint32_t kMulThreads = 64u;
// Scratch: quantised inputs (int8, 16 bytes of each of 16 inputs side by side), block scales, output pointers.
constexpr uint64_t kScaleAt = static_cast<uint64_t>(kFastInputs) * kFastColumns;
constexpr uint64_t kOutputAt = kScaleAt + static_cast<uint64_t>(kFastInputs) * (kFastColumns / kFastBlock) * 4u;
constexpr uint64_t kScratchBytes = kOutputAt + static_cast<uint64_t>(kFastSegments) * kFastInputs * 8u;
static_assert(kScratchBytes == 2375680u, "keep FAST_LINEAR_SCRATCH_BYTES in fast_linear.rs equal");

struct FastSlice {
    const float* inputs[kFastSlice];
    float* outputs[kFastSegments][kFastSlice];
};
static_assert(sizeof(FlowGate) + sizeof(FastSlice) + 64u <= 4096u, "kernel arguments exceed 4 KiB");

// One input per wave: inputs `first..first + count` of the batch, columns in blocks of 32.
__global__ __launch_bounds__(kQuantThreads) void fast_quantise(FlowGate gate, FastSlice from, unsigned char* scratch,
                                                               uint32_t first, uint32_t count, uint32_t segments,
                                                               uint32_t columns) {
    atlas_flow_wait(gate);
    const uint32_t local = blockIdx.x * (kQuantThreads / 32u) + threadIdx.x / 32u, lane = threadIdx.x % 32u;
    if (local < count) {
        const uint32_t m = first + local, blocks = columns / kFastBlock;
        FastPiece* q = reinterpret_cast<FastPiece*>(scratch);
        float* s = reinterpret_cast<float*>(scratch + kScaleAt);
        if (lane < segments) {
            reinterpret_cast<float**>(scratch + kOutputAt)[lane * kFastInputs + m] = from.outputs[lane][local];
        }
        for (uint32_t b = lane; b < blocks; b += 32u) {
            FastPiece* o = q + (static_cast<uint64_t>(m / 16u) * (columns / 16u) + b * 2u) * 16u + m % 16u;
            atlas_fast_quantise_block(reinterpret_cast<const float4*>(from.inputs[local] + b * kFastBlock), o,
                                      s + (static_cast<uint64_t>(m / 16u) * blocks + b) * 16u + m % 16u);
        }
    }
    atlas_flow_done(gate);
}

struct FastSegment {
    const FastPiece* weights;  // checkpoint order [rows][columns]
    const float* scales;
    uint32_t tiles;            // rows / 16
    uint32_t first_block;
};

struct FastMul {
    FastSegment items[kFastSegments];
    const unsigned char* scratch;
    uint32_t count, used, columns, bf16;
};

// A wave multiplies RB tiles of 16 weight rows with NB groups of 16 inputs; lane l of a half holds input l.
template <uint32_t RB, uint32_t NB>
__global__ __launch_bounds__(kMulThreads) void fast_mul(FlowGate gate, FastMul a) {
    atlas_flow_wait(gate);
    uint32_t index = 0u;
    for (uint32_t i = 1u; i < a.count; ++i) {
        if (blockIdx.y >= a.items[i].first_block) index = i;
    }
    const FastSegment& segment = a.items[index];
    const uint32_t lane = threadIdx.x % 32u, half = lane / 16u, l16 = lane % 16u;
    const uint32_t pieces = a.columns / 16u, blocks = a.columns / kFastBlock, groups = (a.used + 15u) / 16u;
    const uint32_t r0 = ((blockIdx.y - segment.first_block) * (kMulThreads / 32u) + threadIdx.x / 32u) * RB;
    const uint32_t n0 = blockIdx.x * NB;
    if (r0 < segment.tiles) {
        const FastPiece* q = reinterpret_cast<const FastPiece*>(a.scratch);
        const float* s = reinterpret_cast<const float*>(a.scratch + kScaleAt);
        float sum[RB][NB][8];
#pragma unroll
        for (uint32_t i = 0; i < RB; ++i)
#pragma unroll
            for (uint32_t n = 0; n < NB; ++n)
#pragma unroll
                for (uint32_t c = 0; c < 8u; ++c) sum[i][n][c] = 0.0f;
        const FastPiece* row[RB];
#pragma unroll
        for (uint32_t i = 0; i < RB; ++i) {
            const uint32_t tile = r0 + i < segment.tiles ? r0 + i : segment.tiles - 1u;
            row[i] = segment.weights + static_cast<uint64_t>(tile * 16u + l16) * pieces;
        }
        for (uint32_t b = 0; b < blocks; b += 2u) {
            FastPiece w[RB][4];
#pragma unroll
            for (uint32_t i = 0; i < RB; ++i)
#pragma unroll
                for (uint32_t k = 0; k < 4u; ++k) w[i][k] = row[i][b * 2u + k];
#pragma unroll
            for (uint32_t d = 0; d < 2u; ++d)
#pragma unroll
                for (uint32_t n = 0; n < NB; ++n) {
                    // Groups past the last one repeat it; their results are not stored.
                    const uint32_t group = n0 + n < groups ? n0 + n : groups - 1u;
                    const FastPiece* y = q + (static_cast<uint64_t>(group) * pieces + (b + d) * 2u) * 16u + l16;
                    [[maybe_unused]] const FastPiece y0 = y[0], y1 = y[16];
                    const float f = s[(static_cast<uint64_t>(group) * blocks + b + d) * 16u + l16];
#pragma unroll
                    for (uint32_t i = 0; i < RB; ++i) {
                        FastAcc t = 0;
#if defined(__GFX11__)
                        t = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, w[i][d * 2u], true, y0, t, false);
                        t = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, w[i][d * 2u + 1u], true, y1, t, false);
#endif
#pragma unroll
                        for (uint32_t c = 0; c < 8u; ++c) {
                            sum[i][n][c] = __builtin_fmaf(static_cast<float>(t[c]), f, sum[i][n][c]);
                        }
                    }
                }
        }
        float* const* table = reinterpret_cast<float* const*>(a.scratch + kOutputAt) + index * kFastInputs;
#pragma unroll
        for (uint32_t n = 0; n < NB; ++n) {
            const uint32_t m = (n0 + n) * 16u + l16;
            if (m >= a.used) continue;
            float* out = table[m];
#pragma unroll
            for (uint32_t i = 0; i < RB; ++i) {
                if (r0 + i >= segment.tiles) continue;
#pragma unroll
                for (uint32_t c = 0; c < 8u; ++c) {
                    const uint32_t r = (r0 + i) * 16u + 2u * c + half;
                    out[r] = atlas_q4_round(__fmul_rn(segment.scales[r], sum[i][n][c]), a.bf16);
                }
            }
        }
    }
    atlas_flow_done(gate);
}

template <uint32_t RB, uint32_t NB>
int32_t launch_fast_mul(FastMul& a) {
    uint32_t blocks = 0u;
    for (uint32_t i = 0; i < a.count; ++i) {
        a.items[i].first_block = blocks;
        blocks += static_cast<uint32_t>(atlas_ceil_div(a.items[i].tiles, RB * (kMulThreads / 32u)));
    }
    const dim3 grid(static_cast<uint32_t>(atlas_ceil_div(a.used, NB * 16u)), blocks);
    return ATLAS_HIP_FLOW((fast_mul<RB, NB>), grid, dim3(kMulThreads), 0, nullptr, a);
}

std::atomic<uint64_t> fast_linear_engaged{0};
}  // namespace

// Returns -1, before launching anything, when it does not serve the call.
extern "C" int32_t atlas_hip_fast_linear_group_rows_v1(const AtlasHipLinearSegmentV1* segments, uint32_t count,
                                                       const void* const* inputs, const uint64_t* input_offsets,
                                                       uint32_t used, uint64_t columns, uint32_t dtype,
                                                       uint32_t bf16_rounding, void* scratch, uint64_t scratch_bytes) {
    if (segments == nullptr || inputs == nullptr || input_offsets == nullptr || scratch == nullptr || count == 0u ||
        used == 0u || bf16_rounding > 1u) {
        return atlas_q4_invalid();
    }
    if (dtype != 3u || columns == 0u || columns % 64u != 0u || columns > kFastColumns || used < kFastMin ||
        count > kFastSegments || scratch_bytes < kScratchBytes || !atlas_fast_wmma_device()) {
        return -1;
    }
    FastMul mul = {};
    mul.scratch = static_cast<const unsigned char*>(scratch);
    mul.count = count;
    mul.columns = static_cast<uint32_t>(columns);
    mul.bf16 = bf16_rounding;
    uint64_t tiles = 0u;
    uint64_t largest = 0u;
    for (uint32_t i = 0; i < count; ++i) {
        const AtlasHipLinearSegmentV1& s = segments[i];
        if (s.rows == 0u || s.rows > UINT64_MAX / columns ||
            !atlas_q4_valid_span(s.weights, s.weights_offset, s.rows * columns, 1u) ||
            !atlas_q4_valid_span(s.scales, s.scales_offset, s.rows, 4u)) {
            return atlas_q4_invalid();
        }
        const unsigned char* w = atlas_bytes_at(s.weights, s.weights_offset);
        // The block limit of one grid dimension, at the smallest tile (32 rows per block).
        tiles += s.rows / 16u;
        if (s.rows % 16u != 0u || !atlas_q4_vector_rows(w, columns, 1u) || s.rows / 16u > atlas_max_grid ||
            tiles > atlas_max_grid) {
            return -1;
        }
        largest = s.rows > largest ? s.rows : largest;
        mul.items[i] = {reinterpret_cast<const FastPiece*>(w), atlas_input_at(s.scales, s.scales_offset),
                        static_cast<uint32_t>(s.rows / 16u), 0u};
    }
    for (uint32_t n = 0; n < used; ++n) {
        if (!atlas_q4_valid_span(inputs[n], input_offsets[n], columns, 4u)) return atlas_q4_invalid();
        if (reinterpret_cast<uintptr_t>(atlas_input_at(inputs[n], input_offsets[n])) % 16u != 0u) return -1;
        for (uint32_t i = 0; i < count; ++i) {
            const AtlasHipLinearSegmentV1& s = segments[i];
            const AtlasHipLinearSegmentV1& o = segments[static_cast<uint64_t>(n) * count + i];
            if (o.weights != s.weights || o.weights_offset != s.weights_offset || o.rows != s.rows ||
                o.scales != s.scales || o.scales_offset != s.scales_offset ||
                !atlas_q4_valid_span(o.output, o.output_offset, s.rows, 4u)) {
                return atlas_q4_invalid();
            }
        }
    }
    // Every launch is gated on all earlier ones, so reuse of the scratch is ordered: a quantise starts after the
    // previous multiply, and a multiply after all of its quantises.
    for (uint32_t start = 0; start < used; start += kFastInputs) {
        mul.used = used - start < kFastInputs ? used - start : kFastInputs;
        for (uint32_t first = 0; first < mul.used; first += kFastSlice) {
            const uint32_t slice = mul.used - first < kFastSlice ? mul.used - first : kFastSlice;
            FastSlice from = {};
            for (uint32_t k = 0; k < slice; ++k) {
                const uint32_t n = start + first + k;
                from.inputs[k] = atlas_input_at(inputs[n], input_offsets[n]);
                for (uint32_t i = 0; i < count; ++i) {
                    const AtlasHipLinearSegmentV1& o = segments[static_cast<uint64_t>(n) * count + i];
                    from.outputs[i][k] = atlas_output_at(o.output, o.output_offset);
                }
            }
            const int32_t status = ATLAS_HIP_FLOW(
                fast_quantise, dim3(static_cast<uint32_t>(atlas_ceil_div(slice, kQuantThreads / 32u))),
                dim3(kQuantThreads), 0, nullptr, from, static_cast<unsigned char*>(scratch), first, slice, count,
                mul.columns);
            if (status != 0) return status;
        }
        // Rows x inputs per wave, by the largest segment; few inputs take the narrow tile.
        const bool wide = mul.used > 64u;
        const int32_t status = wide && largest >= 4096u   ? launch_fast_mul<1u, 4u>(mul)
                               : wide && largest >= 1024u ? launch_fast_mul<2u, 2u>(mul)
                                                          : launch_fast_mul<1u, 2u>(mul);
        if (status != 0) return status;
    }
    fast_linear_engaged.fetch_add(1u, std::memory_order_relaxed);
    return 0;
}

extern "C" uint64_t atlas_hip_fast_linear_engaged_v1(void) {
    return fast_linear_engaged.load(std::memory_order_relaxed);
}
