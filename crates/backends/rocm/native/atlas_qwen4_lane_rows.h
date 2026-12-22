#ifndef ATLAS_QWEN4_LANE_ROWS_H
#define ATLAS_QWEN4_LANE_ROWS_H

#include "atlas_qwen4_parallel.h"

// The parallel summation order with one weight row per lane: a block of S waves owns 32 rows, lane l of every wave
// owns row l, and wave w owns accumulators [w L, (w + 1) L), L = 64 / S. For each accumulator j it adds the groups
// j, j + 64, j + 128, ... in column order, which is the chain of accumulator j; the L accumulators of the wave are
// combined in the adjacent pairwise tree as they finish (a binary counter of partial trees), and the S subtree roots
// are combined in the same tree through LDS. Every column index is the same across the wave, so the inputs are read
// as scalars and each weight load serves all N inputs.
// J accumulators are worked on together (one load of 8 J codes). The chain of each accumulator is CH groups long:
// a row must have 512 CH columns, which the caller checks.
namespace {
// Input loads in flight. One input's values fill 16 scalar registers, and the compiler spills when it issues more.
constexpr uint32_t kLaneInputsAhead = 4u;

template <uint32_t S>
constexpr uint32_t kLaneBlock = 32u * S;

template <class T>
__device__ inline T scalar_load(const T* p) {
    typedef const __attribute__((address_space(4))) T* Constant;
    return *(Constant)(p);
}

// Returns p, but not before `sum` is computed, so a load through the result cannot be scheduled earlier.
// At -O0 the pointer arrives in vector registers, which the "s" constraint rejects.
__device__ inline const float* pointer_after(const float* p, float sum) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__OPTIMIZE__)
    __asm__("" : "+s"(p) : "v"(sum));
#endif
    return p;
}

template <uint32_t Dtype, uint32_t N, uint32_t S, uint32_t J, uint32_t CH, bool Stream = true, class RowPtr,
          class Epilogue>
__device__ inline void lane_rows_from(const float* const* inputs, uint32_t used, uint64_t rows, uint64_t first_row,
                                      uint64_t row_step, RowPtr row_ptr, Epilogue epilogue) {
    static_assert(Dtype == 2u || Dtype == 3u, "int8 or BF16 rows");
    constexpr uint32_t L = 64u / S;
    static_assert(L % J == 0u && (L & (L - 1u)) == 0u, "whole accumulator sets per wave");
    constexpr uint32_t levels = __builtin_ctz(L) + 1u;
    __shared__ float roots[S][N][32];
    const uint32_t lane = threadIdx.x % 32u;
    const uint32_t wave = __builtin_amdgcn_readfirstlane(threadIdx.x / 32u);
    // Inputs past `used` read input 0 and are never stored.
    const float* in[N];
#pragma unroll
    for (uint32_t n = 0; n < N; ++n) in[n] = inputs[n < used ? n : 0u] + wave * L * kSummationGroup;
    for (uint64_t row0 = first_row; row0 < rows; row0 += row_step) {
        const uint64_t row = row0 + lane;
        const unsigned char* base = row_ptr(row < rows ? row : rows - 1u);
        float stack[levels][N];
#pragma unroll
        for (uint32_t t0 = 0; t0 < L; t0 += J) {
            const uint32_t j0 = wave * L + t0;
            float acc[J][N];
#pragma unroll
            for (uint32_t a = 0; a < J; ++a) {
#pragma unroll
                for (uint32_t n = 0; n < N; ++n) acc[a][n] = 0.0f;
            }
            // All the chain's codes first, so that every load of the J accumulators is in flight at once.
            constexpr uint32_t W = Dtype == 3u ? 2u : 4u;
            uint32_t raw[CH][J * W];
#pragma unroll
            for (uint32_t k = 0; k < CH; ++k) {
                const uint64_t g0 = j0 + 64u * k;
                const unsigned char* p = base + g0 * (8u * (Dtype == 3u ? 1u : 2u));
#pragma unroll
                for (uint32_t h = 0; h < J * W / 4u; ++h) {
                    const uint4 v = weight_load<Stream>(reinterpret_cast<const uint4*>(p) + h);
                    raw[k][4u * h] = v.x;
                    raw[k][4u * h + 1u] = v.y;
                    raw[k][4u * h + 2u] = v.z;
                    raw[k][4u * h + 3u] = v.w;
                }
                if constexpr (J * W < 4u) {
                    const uint2 v = weight_load<Stream>(reinterpret_cast<const uint2*>(p));
                    raw[k][0] = v.x;
                    raw[k][1] = v.y;
                }
            }
#pragma unroll
            for (uint32_t k = 0; k < CH; ++k) {
                float wf[J][8];
#pragma unroll
                for (uint32_t a = 0; a < J; ++a) {
                    if constexpr (Dtype == 3u) {
#pragma unroll
                        for (uint32_t b = 0; b < 4u; ++b) {
                            wf[a][b] = static_cast<float>(static_cast<int32_t>(raw[k][2u * a] << (24u - 8u * b)) >> 24);
                            wf[a][4u + b] =
                                static_cast<float>(static_cast<int32_t>(raw[k][2u * a + 1u] << (24u - 8u * b)) >> 24);
                        }
                    } else {
#pragma unroll
                        for (uint32_t i = 0; i < 4u; ++i) {
                            wf[a][2u * i] = __uint_as_float(raw[k][4u * a + i] << 16);
                            wf[a][2u * i + 1u] = __uint_as_float(raw[k][4u * a + i] & 0xFFFF0000u);
                        }
                    }
                }
#pragma unroll
                for (uint32_t n = 0; n < N; ++n) {
                    if (k * N + n >= kLaneInputsAhead) {
                        const uint32_t before = (k * N + n - kLaneInputsAhead) % N;
#pragma unroll
                        for (uint32_t a = 0; a < J; ++a) in[n] = pointer_after(in[n], acc[a][before]);
                    }
#pragma unroll
                    for (uint32_t a = 0; a < J; ++a) {
                        const float* xp = in[n] + (t0 + 64u * k + a) * kSummationGroup;
                        float x[8];
#pragma unroll
                        for (uint32_t i = 0; i < 8u; ++i) x[i] = scalar_load(xp + i);
#pragma unroll
                        for (uint32_t i = 0; i < 8u; ++i) {
                            if constexpr (Dtype == 3u) acc[a][n] = __fmaf_rn(wf[a][i], x[i], acc[a][n]);
                            else acc[a][n] = __fadd_rn(acc[a][n], __fmul_rn(wf[a][i], x[i]));
                        }
                    }
                }
            }
            // Push the J finished accumulators into the binary counter of partial trees.
#pragma unroll
            for (uint32_t a = 0; a < J; ++a) {
                const uint32_t t = t0 + a;
                uint32_t lvl = 0;
#pragma unroll
                for (; lvl < levels - 1u && ((t >> lvl) & 1u); ++lvl) {
#pragma unroll
                    for (uint32_t n = 0; n < N; ++n) acc[a][n] = __fadd_rn(stack[lvl][n], acc[a][n]);
                }
#pragma unroll
                for (uint32_t l = 0; l < levels; ++l) {
                    if (l == lvl) {
#pragma unroll
                        for (uint32_t n = 0; n < N; ++n) stack[l][n] = acc[a][n];
                    }
                }
            }
        }
        // stack[levels - 1] holds the root of this wave's L accumulators.
#pragma unroll
        for (uint32_t n = 0; n < N; ++n) roots[wave][n][lane] = stack[levels - 1u][n];
        __syncthreads();
        for (uint32_t item = threadIdx.x; item < N * 32u; item += kLaneBlock<S>) {
            const uint32_t n = item / 32u;
            const uint32_t l = item % 32u;
            float v[S];
#pragma unroll
            for (uint32_t w = 0; w < S; ++w) v[w] = roots[w][n][l];
#pragma unroll
            for (uint32_t span = 1u; span < S; span <<= 1u) {
#pragma unroll
                for (uint32_t w = 0; w < S; w += 2u * span) v[w] = __fadd_rn(v[w], v[w + span]);
            }
            const uint64_t r = row0 + l;
            if (n < used && r < rows) epilogue(n, r, v[0]);
        }
        __syncthreads();
    }
}
}  // namespace

#endif
