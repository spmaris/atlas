#ifndef ATLAS_QWEN4_WAVE_ROWS_H
#define ATLAS_QWEN4_WAVE_ROWS_H

#include "atlas_qwen4_parallel.h"

// The parallel summation of int8 (Dtype 3) or BF16 (Dtype 2) vector rows against up to N inputs at once. A wave32
// owns R = 32 / N rows and the block walks the columns in passes of 512 = 64 groups: in a pass lane l holds groups
// 2l and 2l + 1 of every (row, input), which are the accumulators 2l and 2l + 1 of `team_partial<Dtype, 64, U>`,
// added in the same order. The inputs' columns of a pass are staged in LDS once for the whole block, and each lane
// converts its weights once per pass for all inputs. The finished accumulators are combined in the same pairwise tree
// as `team_sum<64, ..>`: the in-lane pair first, then lanes xor 1 .. 16, as a reduce-scatter that leaves every lane
// one finished (row, input) sum.
namespace {
constexpr uint32_t kWaveLanes = 32u;
constexpr uint32_t kWaveBlock = 256u;
constexpr uint32_t kWavePass = 2u * kWaveLanes * kSummationGroup;
// Floats per lane's 16 staged columns: the padding keeps the lanes' 16-byte LDS reads on distinct banks.
constexpr uint32_t kWaveStride = 20u;

template <uint32_t N>
constexpr uint32_t kWaveRows = kWaveLanes / N;
// Output rows per block.
template <uint32_t N>
constexpr uint32_t kWaveBlockRows = kWaveBlock / kWaveLanes * kWaveRows<N>;

// Rows must be 16-byte aligned with `columns` a multiple of 16 (int8) or 8 (BF16). The block handles the row groups
// first_row, first_row + row_step, ... below `rows`; `row_ptr(row)` gives a row's weights and `epilogue(n, row, sum)`
// consumes the finished sum of an in-range row against input n < used.
template <uint32_t Dtype, uint32_t N, class RowPtr, class Epilogue>
__device__ inline void wave_rows_from(const float* const* inputs, uint32_t used, uint64_t columns, uint64_t rows,
                                      uint64_t first_row, uint64_t row_step, RowPtr row_ptr, Epilogue epilogue) {
    static_assert(Dtype == 2u || Dtype == 3u, "int8 or BF16 rows");
    constexpr uint32_t R = kWaveRows<N>;
    constexpr uint32_t chunks = Dtype == 2u ? 2u : 1u;
    constexpr uint32_t xrow = kWavePass / 16u * kWaveStride;
    constexpr uint32_t xper = N * kWavePass / kWaveBlock;
    constexpr uint32_t per = kWavePass / kWaveBlock;
    static_assert(R * N == kWaveLanes && kWavePass % kWaveBlock == 0u, "pass geometry");
    __shared__ __align__(16) float xs[N * xrow];
    const uint32_t lane = threadIdx.x % kWaveLanes;
    const uint32_t wave = threadIdx.x / kWaveLanes;
    const uint64_t groups = columns / kSummationGroup;
    const uint64_t passes = (columns + kWavePass - 1u) / kWavePass;
    const float* in[N];
#pragma unroll
    for (uint32_t n = 0; n < N; ++n) in[n] = inputs[n < used ? n : 0u];
    for (uint64_t row0 = first_row; row0 < rows; row0 += row_step) {
        const Chunk* row_base[R];
#pragma unroll
        for (uint32_t r = 0; r < R; ++r) {
            const uint64_t row = row0 + wave * R + r;
            row_base[r] = reinterpret_cast<const Chunk*>(row_ptr(row < rows ? row : rows - 1u));
        }
        float acc[R][N][2];
#pragma unroll
        for (uint32_t r = 0; r < R; ++r) {
#pragma unroll
            for (uint32_t n = 0; n < N; ++n) acc[r][n][0] = acc[r][n][1] = 0.0f;
        }
        for (uint64_t p = 0; p < passes; ++p) {
            const uint64_t g0 = p * (kWavePass / kSummationGroup) + 2u * lane;
            const bool first = g0 < groups;
            const bool second = g0 + 1u < groups;
            // Out-of-range chunks and columns re-read the last valid one; no add uses them.
            Chunk w[R][chunks];
#pragma unroll
            for (uint32_t r = 0; r < R; ++r) {
                if constexpr (Dtype == 3u) {
                    w[r][0] = weight_load(row_base[r] + (first ? g0 / 2u : groups / 2u - 1u));
                } else {
                    w[r][0] = weight_load(row_base[r] + (first ? g0 : groups - 1u));
                    w[r][1] = weight_load(row_base[r] + (second ? g0 + 1u : groups - 1u));
                }
            }
            float staged[xper];
#pragma unroll
            for (uint32_t i = 0; i < xper; ++i) {
                if (i / per >= used) continue;
                const uint64_t col = p * kWavePass + i % per * kWaveBlock + threadIdx.x;
                staged[i] = in[i / per][col < columns ? col : columns - 1u];
            }
#pragma unroll
            for (uint32_t i = 0; i < xper; ++i) {
                if (i / per >= used) continue;
                const uint32_t c = i % per * kWaveBlock + threadIdx.x;
                xs[i / per * xrow + c / 16u * kWaveStride + c % 16u] = staged[i];
            }
            lds_barrier();
            float wf[R][16];
#pragma unroll
            for (uint32_t r = 0; r < R; ++r) {
#pragma unroll
                for (uint32_t q = 0; q < 4u; ++q) {
                    if constexpr (Dtype == 3u) {
                        const uint32_t word = w[r][0][q];
#pragma unroll
                        for (uint32_t b = 0; b < 4u; ++b) {
                            wf[r][4u * q + b] = static_cast<float>(static_cast<int32_t>(word << (24u - 8u * b)) >> 24);
                        }
                    } else {
#pragma unroll
                        for (uint32_t h = 0; h < 2u; ++h) {
                            const uint32_t word = w[r][h][q];
                            wf[r][8u * h + 2u * q] = __uint_as_float(word << 16);
                            wf[r][8u * h + 2u * q + 1u] = __uint_as_float(word & 0xFFFF0000u);
                        }
                    }
                }
            }
#pragma unroll
            for (uint32_t h = 0; h < 2u; ++h) {
                if (!(h == 0u ? first : second)) continue;
#pragma unroll
                for (uint32_t n = 0; n < N; ++n) {
                    if (n >= used) continue;
                    const float4* src = reinterpret_cast<const float4*>(&xs[n * xrow + lane * kWaveStride + 8u * h]);
                    const float4 lo = src[0];
                    const float4 hi = src[1];
                    const float x[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
#pragma unroll
                    for (uint32_t r = 0; r < R; ++r) {
#pragma unroll
                        for (uint32_t i = 0; i < 8u; ++i) {
                            if constexpr (Dtype == 3u) acc[r][n][h] = __fmaf_rn(wf[r][8u * h + i], x[i], acc[r][n][h]);
                            else acc[r][n][h] = __fadd_rn(acc[r][n][h], __fmul_rn(wf[r][8u * h + i], x[i]));
                        }
                    }
                }
            }
            lds_barrier();
        }
        float items[kWaveLanes];
#pragma unroll
        for (uint32_t r = 0; r < R; ++r) {
#pragma unroll
            for (uint32_t n = 0; n < N; ++n) items[r * N + n] = __fadd_rn(acc[r][n][0], acc[r][n][1]);
        }
        // Lanes with bit s set keep the upper half of their items and send the lower; each add pairs the same two
        // partial sums as the butterfly, and lane l ends with item bitreverse5(l).
#pragma unroll
        for (uint32_t stage = 0; stage < 5u; ++stage) {
            const uint32_t s = 1u << stage;
            const uint32_t half = 16u >> stage;
            const bool upper = (lane & s) != 0u;
#pragma unroll
            for (uint32_t k = 0; k < half; ++k) {
                const float sent = upper ? items[k] : items[half + k];
                const float kept = upper ? items[half + k] : items[k];
                items[k] = __fadd_rn(kept, __shfl_xor(sent, static_cast<int>(s), static_cast<int>(kWaveLanes)));
            }
        }
        const uint32_t item = __builtin_bitreverse32(lane) >> 27u;
        const uint32_t n = item % N;
        const uint64_t row = row0 + wave * R + item / N;
        if (n < used && row < rows) epilogue(n, row, items[0]);
    }
}
}  // namespace

#endif
