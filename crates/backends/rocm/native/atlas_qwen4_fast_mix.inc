// The fast (inexact) int8 hyper-connection mix, included at the end of atlas_qwen4_hyper.hip. The norm, the inject
// rows and every rounding point are those of the exact chunk kernels; only the down and up sums differ: their inputs
// are rounded to int8 per 32 columns and multiplied with WMMA, for up to 512 rows per launch. A row's sum adds its
// blocks in an order fixed by the shape, so its bits do not depend on the other rows of the launch.
#include "atlas_qwen4_fast_int8.h"

namespace {
constexpr uint32_t kFastMixRows = 512u;  // per launch
constexpr uint32_t kFastMixWidth = 8192u;
constexpr uint32_t kFastMixRank = 256u;
constexpr uint32_t kFastMixStreams = 4u;
constexpr uint32_t kFastMixSlice = 128u;  // rows per table launch: their pointers go by value
constexpr uint32_t kFastMixQuant = 128u;
constexpr uint32_t kFastMixMul = 64u;
// A down row is summed in four column segments, one wave each, added in segment order: a few rows then still fill
// the GPU. A down block takes two row tiles.
constexpr uint32_t kFastMixSegments = 4u;
constexpr uint32_t kFastMixDown = 2u * kFastMixSegments * 32u;
// Scratch: `hn[width]` then `bottleneck[rank]` per row, the quantised inputs of the multiply running, their block
// scales, and the x, inject and mixed pointers of every row.
constexpr uint64_t kFastMixCodesAt = static_cast<uint64_t>(kFastMixRows) * (kFastMixWidth + kFastMixRank) * 4u;
constexpr uint64_t kFastMixScaleAt = kFastMixCodesAt + static_cast<uint64_t>(kFastMixRows) * kFastMixWidth;
constexpr uint64_t kFastMixTableAt =
    kFastMixScaleAt + static_cast<uint64_t>(kFastMixRows) * (kFastMixWidth / kFastBlock) * 4u;
constexpr uint64_t kFastMixBytes = kFastMixTableAt + 3u * kFastMixRows * 8u;
static_assert(kFastMixBytes == 22032384u, "keep FAST_MIX_SCRATCH_BYTES in fast_hyper_mix.rs equal");

struct FastMixSlice {
    const float* x[kFastMixSlice];
    float* inject[kFastMixSlice];
    float* mixed[kFastMixSlice];
};
static_assert(sizeof(FlowGate) + sizeof(FastMixSlice) + 64u <= 4096u, "kernel arguments exceed 4 KiB");

struct FastMix {
    const FastPiece* down;  // checkpoint order [rank][width]
    const FastPiece* up;    // checkpoint order [width][rank]
    const float* down_scales;
    const float* up_scales;
    unsigned char* scratch;
    uint32_t count, hidden, rank, bf16;
};

__global__ __launch_bounds__(kFastMixSlice) void fast_mix_table(FlowGate gate, FastMixSlice from,
                                                               unsigned char* scratch, uint32_t first,
                                                               uint32_t count) {
    atlas_flow_wait(gate);
    const uint32_t r = threadIdx.x;
    if (r < count) {
        float** table = reinterpret_cast<float**>(scratch + kFastMixTableAt);
        table[first + r] = const_cast<float*>(from.x[r]);
        table[kFastMixRows + first + r] = from.inject[r];
        table[2u * kFastMixRows + first + r] = from.mixed[r];
    }
    atlas_flow_done(gate);
}

// `mix_chunk_norm` with the input pointers in the table.
__global__ __launch_bounds__(kParallelBlock) void fast_mix_norm(FlowGate gate, unsigned char* scratch,
                                                               const unsigned char* __restrict__ norm,
                                                               uint64_t hidden, uint64_t rank, float epsilon,
                                                               uint32_t dtype, uint32_t bf16, uint32_t x_vector) {
    atlas_flow_wait(gate);
    const float* x = reinterpret_cast<float* const*>(scratch + kFastMixTableAt)[blockIdx.y];
    float* hn = reinterpret_cast<float*>(scratch) + blockIdx.y * (kFastMixStreams * hidden + rank);
    if (dtype == 2u) {
        mix_norm_block<2u, kParallelBlock>(x, norm, kFastMixStreams, hidden, epsilon, bf16, x_vector, hn, blockIdx.x);
    } else {
        mix_norm_block<1u, kParallelBlock>(x, norm, kFastMixStreams, hidden, epsilon, bf16, x_vector, hn, blockIdx.x);
    }
    atlas_flow_done(gate);
}

// The exact inject rows of `mix_chunk_down`: block (s, r) is inject row `s` of bundle `r`.
template <uint32_t Dtype>
__global__ __launch_bounds__(kMixDownBlock) void fast_mix_inject(FlowGate gate, unsigned char* scratch,
                                                                const unsigned char* __restrict__ inject_weights,
                                                                uint64_t width, uint64_t rank, uint32_t bf16,
                                                                uint32_t inject_vector) {
    atlas_flow_wait(gate);
    float* hn = reinterpret_cast<float*>(scratch) + blockIdx.y * (width + rank);
    float* inject = reinterpret_cast<float**>(scratch + kFastMixTableAt)[kFastMixRows + blockIdx.y];
    mix_down_row<Dtype, 3u, kMixDownBlock>(hn, nullptr, nullptr, inject_weights, kFastMixStreams, width, rank, bf16,
                                           1u, inject_vector, hn + width, inject, rank + blockIdx.x, threadIdx.x);
    atlas_flow_done(gate);
}

// One input per wave: the `columns` floats at `offset` of each row's scratch.
__global__ __launch_bounds__(kFastMixQuant) void fast_mix_quantise(FlowGate gate, unsigned char* scratch,
                                                                  uint64_t stride, uint64_t offset, uint32_t count,
                                                                  uint32_t columns) {
    atlas_flow_wait(gate);
    const uint32_t m = blockIdx.x * (kFastMixQuant / 32u) + threadIdx.x / 32u, lane = threadIdx.x % 32u;
    if (m < count) {
        const uint32_t blocks = columns / kFastBlock;
        const float* from = reinterpret_cast<const float*>(scratch) + m * stride + offset;
        FastPiece* q = reinterpret_cast<FastPiece*>(scratch + kFastMixCodesAt);
        float* s = reinterpret_cast<float*>(scratch + kFastMixScaleAt);
        for (uint32_t b = lane; b < blocks; b += 32u) {
            FastPiece* o = q + (static_cast<uint64_t>(m / 16u) * (columns / 16u) + b * 2u) * 16u + m % 16u;
            atlas_fast_quantise_block(reinterpret_cast<const float4*>(from + b * kFastBlock), o,
                                      s + (static_cast<uint64_t>(m / 16u) * blocks + b) * 16u + m % 16u);
        }
    }
    atlas_flow_done(gate);
}

// Sets `sum` to the products of the 16 weight rows at `row` (the lane's row) with the NB groups of 16 quantised
// inputs from `n0`, over the column blocks `[begin, end)`. Groups past the last one repeat it; their results are not
// stored.
template <uint32_t NB>
__device__ __forceinline__ void fast_mix_sums(const FastPiece* __restrict__ row, const unsigned char* scratch,
                                              uint32_t n0, uint32_t count, uint32_t columns, uint32_t begin,
                                              uint32_t end, float (&sum)[NB][8]) {
    const uint32_t l16 = threadIdx.x % 16u;
    const uint32_t pieces = columns / 16u, blocks = columns / kFastBlock, groups = (count + 15u) / 16u;
    const FastPiece* q = reinterpret_cast<const FastPiece*>(scratch + kFastMixCodesAt);
    const float* s = reinterpret_cast<const float*>(scratch + kFastMixScaleAt);
#pragma unroll
    for (uint32_t n = 0; n < NB; ++n)
#pragma unroll
        for (uint32_t c = 0; c < 8u; ++c) sum[n][c] = 0.0f;
    for (uint32_t b = begin; b < end; b += 2u) {
        FastPiece w[4];
#pragma unroll
        for (uint32_t k = 0; k < 4u; ++k) w[k] = row[b * 2u + k];
#pragma unroll
        for (uint32_t d = 0; d < 2u; ++d)
#pragma unroll
            for (uint32_t n = 0; n < NB; ++n) {
                const uint32_t group = n0 + n < groups ? n0 + n : groups - 1u;
                const FastPiece* y = q + (static_cast<uint64_t>(group) * pieces + (b + d) * 2u) * 16u + l16;
                [[maybe_unused]] const FastPiece y0 = y[0], y1 = y[16];
                const float f = s[(static_cast<uint64_t>(group) * blocks + b + d) * 16u + l16];
                FastAcc t = 0;
#if defined(__GFX11__)
                t = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, w[d * 2u], true, y0, t, false);
                t = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, w[d * 2u + 1u], true, y1, t, false);
#endif
#pragma unroll
                for (uint32_t c = 0; c < 8u; ++c) sum[n][c] = __builtin_fmaf(static_cast<float>(t[c]), f, sum[n][c]);
            }
    }
}

// Four waves (y) take the column segments of 16 bottleneck rows, block x the NB groups of 16 bundles.
template <uint32_t NB>
__global__ __launch_bounds__(kFastMixDown) void fast_mix_down(FlowGate gate, const FastMix a) {
    atlas_flow_wait(gate);
    __shared__ float partial[2][kFastMixSegments][32][NB][8];
    const uint32_t lane = threadIdx.x % 32u, half = lane / 16u, l16 = lane % 16u, wave = threadIdx.x / 32u;
    const uint32_t pair = wave / kFastMixSegments, segment = wave % kFastMixSegments;
    const uint32_t tile = blockIdx.y * 2u + pair, n0 = blockIdx.x * NB;
    const uint32_t width = kFastMixStreams * a.hidden, blocks = width / kFastBlock;
    // An even number of blocks, as the tile takes two at a time.
    const uint32_t length = (blocks + 2u * kFastMixSegments - 1u) / (2u * kFastMixSegments) * 2u;
    if (tile * 16u < a.rank) {
        float sum[NB][8];
        const uint32_t begin = segment * length, end = begin + length < blocks ? begin + length : blocks;
        fast_mix_sums<NB>(a.down + static_cast<uint64_t>(tile * 16u + l16) * (width / 16u), a.scratch, n0, a.count,
                          width, begin, end, sum);
#pragma unroll
        for (uint32_t n = 0; n < NB; ++n)
#pragma unroll
            for (uint32_t c = 0; c < 8u; ++c) partial[pair][segment][lane][n][c] = sum[n][c];
    }
    __syncthreads();
    if (segment == 0u && tile * 16u < a.rank) {
        const float streams = static_cast<float>(kFastMixStreams);
#pragma unroll
        for (uint32_t n = 0; n < NB; ++n) {
            const uint32_t m = (n0 + n) * 16u + l16;
            if (m >= a.count) continue;
            float* bottleneck = reinterpret_cast<float*>(a.scratch) +
                                static_cast<uint64_t>(m) * (width + a.rank) + width;
#pragma unroll
            for (uint32_t c = 0; c < 8u; ++c) {
                const uint32_t r = tile * 16u + 2u * c + half;
                float sum = partial[pair][0][lane][n][c];
#pragma unroll
                for (uint32_t k = 1u; k < kFastMixSegments; ++k) sum = __fadd_rn(sum, partial[pair][k][lane][n][c]);
                const float scaled = atlas_q4_round(
                    __fdiv_rn(atlas_q4_round(__fmul_rn(a.down_scales[r], sum), a.bf16), streams), a.bf16);
                bottleneck[r] = atlas_q4_round(atlas_q4_silu(scaled), a.bf16);
            }
        }
    }
    atlas_flow_done(gate);
}

// Wave (y) takes 16 hidden columns, block x the NB groups of 16 bundles: stream by stream the up sums, the gates
// and the gated products, added in stream order.
template <uint32_t NB>
__global__ __launch_bounds__(kFastMixMul) void fast_mix_up(FlowGate gate, const FastMix a) {
    atlas_flow_wait(gate);
    const uint32_t lane = threadIdx.x % 32u, half = lane / 16u, l16 = lane % 16u;
    const uint32_t tile = blockIdx.y * (kFastMixMul / 32u) + threadIdx.x / 32u, n0 = blockIdx.x * NB;
    const uint64_t stride = static_cast<uint64_t>(kFastMixStreams) * a.hidden + a.rank;
    if (tile * 16u < a.hidden) {
        float accumulator[NB][8];
#pragma unroll
        for (uint32_t n = 0; n < NB; ++n)
#pragma unroll
            for (uint32_t c = 0; c < 8u; ++c) accumulator[n][c] = 0.0f;
        for (uint32_t s = 0; s < kFastMixStreams; ++s) {
            const uint64_t first = static_cast<uint64_t>(s) * a.hidden;
            float sum[NB][8];
            fast_mix_sums<NB>(a.up + (first + tile * 16u + l16) * (a.rank / 16u), a.scratch, n0, a.count, a.rank, 0u,
                              a.rank / kFastBlock, sum);
#pragma unroll
            for (uint32_t n = 0; n < NB; ++n) {
                const uint32_t m = (n0 + n) * 16u + l16;
                if (m >= a.count) continue;
                const float* hn = reinterpret_cast<const float*>(a.scratch) + m * stride + first;
#pragma unroll
                for (uint32_t c = 0; c < 8u; ++c) {
                    const uint32_t j = tile * 16u + 2u * c + half;
                    const float scaled = __fmul_rn(a.up_scales[first + j], sum[n][c]);
                    const float gate_value =
                        atlas_q4_round(atlas_q4_sigmoid(atlas_q4_round(scaled, a.bf16)), a.bf16);
                    accumulator[n][c] =
                        __fadd_rn(accumulator[n][c], atlas_q4_round(__fmul_rn(gate_value, hn[j]), a.bf16));
                }
            }
        }
        float* const* mixed = reinterpret_cast<float* const*>(a.scratch + kFastMixTableAt) + 2u * kFastMixRows;
#pragma unroll
        for (uint32_t n = 0; n < NB; ++n) {
            const uint32_t m = (n0 + n) * 16u + l16;
            if (m >= a.count) continue;
            float* out = mixed[m];
#pragma unroll
            for (uint32_t c = 0; c < 8u; ++c) {
                out[tile * 16u + 2u * c + half] = atlas_q4_round(
                    __fdiv_rn(accumulator[n][c], static_cast<float>(kFastMixStreams)), a.bf16);
            }
        }
    }
    atlas_flow_done(gate);
}

template <uint32_t NB>
int32_t launch_fast_mix_multiplies(const FastMix& a) {
    const uint64_t width = static_cast<uint64_t>(kFastMixStreams) * a.hidden;
    const uint64_t stride = width + a.rank;
    const uint32_t inputs = static_cast<uint32_t>(atlas_ceil_div(a.count, NB * 16u));
    const dim3 quantise(static_cast<uint32_t>(atlas_ceil_div(a.count, kFastMixQuant / 32u)));
    int32_t status = ATLAS_HIP_FLOW(fast_mix_quantise, quantise, dim3(kFastMixQuant), 0, nullptr, a.scratch, stride,
                                    static_cast<uint64_t>(0u), a.count, static_cast<uint32_t>(width));
    if (status != 0) return status;
    const uint32_t down_blocks = static_cast<uint32_t>(atlas_ceil_div(a.rank / 16u, 2u));
    status = ATLAS_HIP_FLOW((fast_mix_down<NB>), dim3(inputs, down_blocks), dim3(kFastMixDown), 0, nullptr, a);
    if (status != 0) return status;
    status = ATLAS_HIP_FLOW(fast_mix_quantise, quantise, dim3(kFastMixQuant), 0, nullptr, a.scratch, stride, width,
                            a.count, a.rank);
    if (status != 0) return status;
    const uint32_t up_blocks = static_cast<uint32_t>(atlas_ceil_div(a.hidden / 16u, kFastMixMul / 32u));
    return ATLAS_HIP_FLOW((fast_mix_up<NB>), dim3(inputs, up_blocks), dim3(kFastMixMul), 0, nullptr, a);
}
}  // namespace

// `atlas_hip_low_rank_hyper_mix_rows_v1` in fast arithmetic. Returns -1, before launching anything, when it does
// not serve the call.
extern "C" int32_t atlas_hip_fast_low_rank_hyper_mix_rows_v1(
    const void* const* streams_data, const uint64_t* streams_offsets, const void* norm, uint64_t norm_offset,
    const void* down, uint64_t down_offset, const void* up, uint64_t up_offset, const void* down_scales,
    uint64_t down_scales_offset, const void* up_scales, uint64_t up_scales_offset, const void* inject_weights,
    uint64_t inject_weights_offset, void* const* inject_outputs, const uint64_t* inject_output_offsets,
    void* const* mixed, const uint64_t* mixed_offsets, uint32_t used, uint64_t streams, uint64_t hidden,
    uint64_t rank, float epsilon, uint32_t dtype, uint32_t bf16_rounding, void* scratch, uint64_t scratch_bytes) {
    if ((dtype != 1u && dtype != 2u) || bf16_rounding > 1u || !atlas_positive_finite(epsilon) ||
        streams_data == nullptr || streams_offsets == nullptr || mixed == nullptr || mixed_offsets == nullptr ||
        (inject_weights == nullptr) != (inject_outputs == nullptr) || scratch == nullptr || used == 0u ||
        (down_scales == nullptr) != (up_scales == nullptr)) {
        return atlas_q4_invalid();
    }
    // Int8 down and up over four streams; the down sums take 64 columns at a time, the up sums 64 ranks.
    if (down_scales == nullptr || streams != kFastMixStreams || hidden == 0u || hidden % 16u != 0u ||
        hidden > kFastMixWidth / kFastMixStreams || rank == 0u || rank % 64u != 0u || rank > kFastMixRank ||
        scratch_bytes < kFastMixBytes || !atlas_fast_wmma_device()) {
        return -1;
    }
    const uint64_t width = streams * hidden;
    const uint64_t element = atlas_q4_element(dtype);
    if (!atlas_q4_valid_span(norm, norm_offset, width, element) ||
        !atlas_q4_valid_span(down, down_offset, rank * width, 1u) ||
        !atlas_q4_valid_span(up, up_offset, rank * width, 1u) ||
        !atlas_q4_valid_span(down_scales, down_scales_offset, rank, 4u) ||
        !atlas_q4_valid_span(up_scales, up_scales_offset, width, 4u) ||
        (inject_weights != nullptr &&
         !atlas_q4_valid_span(inject_weights, inject_weights_offset, streams * width, element))) {
        return atlas_q4_invalid();
    }
    const unsigned char* norm_bytes = atlas_bytes_at(norm, norm_offset);
    const unsigned char* down_bytes = atlas_bytes_at(down, down_offset);
    const unsigned char* up_bytes = atlas_bytes_at(up, up_offset);
    const unsigned char* inject_bytes =
        inject_weights != nullptr ? atlas_bytes_at(inject_weights, inject_weights_offset) : nullptr;
    if (!atlas_q4_vector_rows(down_bytes, width, 1u) || !atlas_q4_vector_rows(up_bytes, rank, 1u)) return -1;
    // Every bundle is checked before the first launch.
    for (uint32_t n = 0; n < used; ++n) {
        if (!atlas_q4_valid_span(streams_data[n], streams_offsets[n], width, 4u) ||
            !atlas_q4_valid_span(mixed[n], mixed_offsets[n], hidden, 4u) ||
            (inject_outputs != nullptr &&
             !atlas_q4_valid_span(inject_outputs[n], inject_output_offsets[n], streams, 4u))) {
            return atlas_q4_invalid();
        }
    }
    FastMix mix = {};
    mix.down = reinterpret_cast<const FastPiece*>(down_bytes);
    mix.up = reinterpret_cast<const FastPiece*>(up_bytes);
    mix.down_scales = atlas_input_at(down_scales, down_scales_offset);
    mix.up_scales = atlas_input_at(up_scales, up_scales_offset);
    mix.scratch = static_cast<unsigned char*>(scratch);
    mix.hidden = static_cast<uint32_t>(hidden);
    mix.rank = static_cast<uint32_t>(rank);
    mix.bf16 = bf16_rounding;
    const uint32_t inject_vector = inject_bytes == nullptr || atlas_q4_vector_rows(inject_bytes, width, element);
    // Every launch is gated on all earlier ones, which orders each reuse of the scratch.
    for (uint32_t start = 0; start < used; start += kFastMixRows) {
        mix.count = used - start < kFastMixRows ? used - start : kFastMixRows;
        uint32_t x_vector = 1u;
        for (uint32_t first = 0; first < mix.count; first += kFastMixSlice) {
            const uint32_t slice = mix.count - first < kFastMixSlice ? mix.count - first : kFastMixSlice;
            FastMixSlice from = {};
            for (uint32_t k = 0; k < slice; ++k) {
                const uint32_t n = start + first + k;
                from.x[k] = atlas_input_at(streams_data[n], streams_offsets[n]);
                from.inject[k] = inject_outputs != nullptr
                                     ? atlas_output_at(inject_outputs[n], inject_output_offsets[n])
                                     : nullptr;
                from.mixed[k] = atlas_output_at(mixed[n], mixed_offsets[n]);
                if (!atlas_q4_vector_rows(from.x[k], hidden, 4u)) x_vector = 0u;
            }
            const int32_t status = ATLAS_HIP_FLOW(fast_mix_table, dim3(1u), dim3(kFastMixSlice), 0, nullptr, from,
                                                  mix.scratch, first, slice);
            if (status != 0) return status;
        }
        int32_t status = ATLAS_HIP_FLOW(fast_mix_norm, dim3(atlas_q4_grid(width, kMixNormSlice), mix.count),
                                        dim3(kParallelBlock), 0, nullptr, mix.scratch, norm_bytes, hidden, rank,
                                        epsilon, dtype, bf16_rounding, x_vector);
        if (status != 0) return status;
        if (inject_bytes != nullptr) {
            const dim3 grid(kFastMixStreams, mix.count);
            status = dtype == 2u ? ATLAS_HIP_FLOW(fast_mix_inject<2u>, grid, dim3(kMixDownBlock), 0, nullptr,
                                                  mix.scratch, inject_bytes, width, rank, bf16_rounding, inject_vector)
                                 : ATLAS_HIP_FLOW(fast_mix_inject<1u>, grid, dim3(kMixDownBlock), 0, nullptr,
                                                  mix.scratch, inject_bytes, width, rank, bf16_rounding, inject_vector);
            if (status != 0) return status;
        }
        // Few bundles take the narrow tile.
        status = mix.count > 16u ? launch_fast_mix_multiplies<2u>(mix) : launch_fast_mix_multiplies<1u>(mix);
        if (status != 0) return status;
    }
    return 0;
}
