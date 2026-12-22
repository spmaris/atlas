#ifndef ATLAS_QWEN4_PARALLEL_H
#define ATLAS_QWEN4_PARALLEL_H

#include "atlas_qwen4_tiled.h"

// The parallel summation order (`Summation::Parallel` in atlas-core): a sum over terms t[0..n) keeps
// kSummationLanes accumulators that start at +0.0; term k is added to accumulator (k / kSummationGroup) % lanes in
// increasing k; the accumulators are then combined as the adjacent pairwise tree ((a0+a1)+(a2+a3))+...
// A row team of `L` consecutive threads computes one such sum: lane j owns the groups of 8 consecutive columns
// j, j + L, j + 2L, ... and adds them in column order, then a `__shfl_xor` butterfly (steps 1, 2, 4, ...) forms the
// tree. Products are rounded to F32 before they are added and nothing is fused.
namespace {
// Must equal atlas_core::SUMMATION_LANES and SUMMATION_GROUP.
constexpr uint32_t kSummationLanes = 64u;
constexpr uint32_t kSummationGroup = 8u;
// Threads per block and groups each lane keeps in flight, as swept in the parallel lane sweep.
constexpr uint32_t kParallelBlock = 128u;
constexpr uint32_t kParallelWindow = 2u;
// Groups per lane in flight for weight dtype `Dtype`: int8 rows are short enough to want more.
template <uint32_t Dtype>
constexpr uint32_t kWindowOf = Dtype == 3u ? 4u : kParallelWindow;
static_assert(kSummationGroup == 8u, "a group is one 16-byte BF16 chunk, two F32 chunks or 8 int8 codes");

// Adds the accumulators of the `L` lanes of a team in the pairwise tree. Every lane of a team of up to 32 lanes
// returns the result; for L = 64 (two waves, combined through LDS) only lane 0 does. All threads of the block
// must call it together.
template <uint32_t L, uint32_t Threads>
__device__ inline float team_sum(float a) {
    constexpr uint32_t width = L < 32u ? L : 32u;
#pragma unroll
    for (uint32_t s = 1u; s < width; s <<= 1u) a = __fadd_rn(a, __shfl_xor(a, static_cast<int>(s), static_cast<int>(width)));
    if constexpr (L > 32u) {
        static_assert(L == 64u && Threads % 64u == 0u, "teams wider than a wave are 64 lanes of whole blocks");
        __shared__ float halves[Threads / 64u];
        const uint32_t team = threadIdx.x / 64u;
        if (threadIdx.x % 64u == 32u) halves[team] = a;
        __syncthreads();
        a = __fadd_rn(a, halves[team]);
        __syncthreads();
    }
    return a;
}

// The partial sum of lane `lane` of a team over one row of `columns` stored weights against `input_at`. With
// `vector` the row is 16-byte aligned and a whole number of chunks and `U` groups per lane are loaded before they
// are added (in order); otherwise the scalar loop walks the same groups column by column.
template <uint32_t Dtype, uint32_t L, uint32_t U, class InputAt>
__device__ inline float team_partial(const unsigned char* row, uint64_t columns, InputAt input_at, uint32_t lane,
                                     bool vector) {
    constexpr uint32_t per = Dtype == 2u ? 8u : (Dtype == 3u ? 8u : 4u);
    constexpr uint32_t cpg = kSummationGroup / per;
    const uint64_t groups = (columns + kSummationGroup - 1u) / kSummationGroup;
    float acc = 0.0f;
    if (!vector) {
        for (uint64_t g = lane; g < groups; g += L) {
            const uint64_t end = (g + 1u) * kSummationGroup < columns ? (g + 1u) * kSummationGroup : columns;
            for (uint64_t c = g * kSummationGroup; c < end; ++c) {
                if constexpr (Dtype == 3u) acc = __fmaf_rn(atlas_q4_weight(row, c, Dtype), input_at(c), acc);
                else acc = __fadd_rn(acc, __fmul_rn(atlas_q4_weight(row, c, Dtype), input_at(c)));
            }
        }
        return acc;
    }
    if constexpr (Dtype == 3u) {
        // Int8 codes: one 8-byte load per group, loads clamped and issued before the adds as below.
        const uint2* codes = reinterpret_cast<const uint2*>(row);
        for (uint64_t g = lane; g < groups; g += static_cast<uint64_t>(L) * U) {
            uint2 w[U];
            float x[U][kSummationGroup];
#pragma unroll
            for (uint32_t u = 0; u < U; ++u) {
                const uint64_t gi = g + static_cast<uint64_t>(u) * L;
                const uint64_t gc = gi < groups ? gi : groups - 1u;
                w[u] = weight_load(codes + gc);
#pragma unroll
                for (uint32_t i = 0; i < kSummationGroup; ++i) x[u][i] = input_at(gc * kSummationGroup + i);
            }
#pragma unroll
            for (uint32_t u = 0; u < U; ++u) {
                if (g + static_cast<uint64_t>(u) * L < groups) acc = atlas_q4_i8_dot8(acc, w[u], x[u]);
            }
        }
        return acc;
    }
    const Chunk* chunks = reinterpret_cast<const Chunk*>(row);
    const uint64_t count = columns / per;
    for (uint64_t g = lane; g < groups; g += static_cast<uint64_t>(L) * U) {
        // Loads are unconditional (out-of-range chunks re-read the last valid one) so they can all be issued before
        // the first add; the adds below skip what is out of range.
        Chunk w[U][cpg];
        float x[U][kSummationGroup];
#pragma unroll
        for (uint32_t u = 0; u < U; ++u) {
#pragma unroll
            for (uint32_t q = 0; q < cpg; ++q) {
                const uint64_t chunk = (g + static_cast<uint64_t>(u) * L) * cpg + q;
                w[u][q] = weight_load(chunks + (chunk < count ? chunk : count - 1u));
#pragma unroll
                for (uint32_t i = 0; i < per; ++i) {
                    const uint64_t col = chunk * per + i;
                    x[u][q * per + i] = input_at(col < columns ? col : columns - 1u);
                }
            }
        }
#pragma unroll
        for (uint32_t u = 0; u < U; ++u) {
#pragma unroll
            for (uint32_t q = 0; q < cpg; ++q) {
                if ((g + static_cast<uint64_t>(u) * L) * cpg + q < count) {
                    acc = atlas_q4_chunk_dot<Dtype>(acc, as_uint4(w[u][q]), x[u] + q * per);
                }
            }
        }
    }
    return acc;
}

// Groups of one int8 row a lane can hold when its codes are loaded ahead (rows of up to 64 x 16 groups of a team).
constexpr uint32_t kAheadGroups = 16u;

// The codes `team_partial` would load for lane `lane` of an int8 vector row of at most L x kAheadGroups groups, loaded
// before the input is ready; `team_partial_ahead` then adds them in the same order, so only the load moves.
template <uint32_t L>
__device__ inline void team_codes_ahead(const unsigned char* row, uint64_t columns, uint32_t lane, uint2* w) {
    const uint2* codes = reinterpret_cast<const uint2*>(row);
    const uint64_t groups = (columns + kSummationGroup - 1u) / kSummationGroup;
#pragma unroll
    for (uint32_t k = 0; k < kAheadGroups; ++k) {
        const uint64_t gi = lane + static_cast<uint64_t>(k) * L;
        w[k] = codes[gi < groups ? gi : groups - 1u];
    }
}

template <uint32_t L, uint32_t U, class InputAt>
__device__ inline float team_partial_ahead(const uint2* w, uint64_t columns, InputAt input_at, uint32_t lane) {
    const uint64_t groups = (columns + kSummationGroup - 1u) / kSummationGroup;
    float acc = 0.0f;
#pragma unroll
    for (uint32_t k = 0; k < kAheadGroups; k += U) {
        float x[U][kSummationGroup];
#pragma unroll
        for (uint32_t u = 0; u < U; ++u) {
            const uint64_t gi = lane + static_cast<uint64_t>(k + u) * L;
            const uint64_t gc = gi < groups ? gi : groups - 1u;
#pragma unroll
            for (uint32_t i = 0; i < kSummationGroup; ++i) x[u][i] = input_at(gc * kSummationGroup + i);
        }
#pragma unroll
        for (uint32_t u = 0; u < U; ++u) {
            if (lane + static_cast<uint64_t>(k + u) * L < groups) acc = atlas_q4_i8_dot8(acc, w[k + u], x[u]);
        }
    }
    return acc;
}

// The BF16 counterpart of `team_codes_ahead`: the 16-byte chunks (one per group) `team_partial` would load for lane
// `lane` of a BF16 vector row of at most L x kAheadGroups groups; `team_partial_chunks_ahead` adds them in that order.
template <uint32_t L>
__device__ inline void team_chunks_ahead(const unsigned char* row, uint64_t columns, uint32_t lane, Chunk* w) {
    const Chunk* chunks = reinterpret_cast<const Chunk*>(row);
    const uint64_t count = columns / 8u;
#pragma unroll
    for (uint32_t k = 0; k < kAheadGroups; ++k) {
        const uint64_t chunk = lane + static_cast<uint64_t>(k) * L;
        w[k] = chunks[chunk < count ? chunk : count - 1u];
    }
}

template <uint32_t L, uint32_t U, class InputAt>
__device__ inline float team_partial_chunks_ahead(const Chunk* w, uint64_t columns, InputAt input_at, uint32_t lane) {
    const uint64_t count = columns / 8u;
    float acc = 0.0f;
#pragma unroll
    for (uint32_t k = 0; k < kAheadGroups; k += U) {
        float x[U][kSummationGroup];
#pragma unroll
        for (uint32_t u = 0; u < U; ++u) {
            const uint64_t chunk = lane + static_cast<uint64_t>(k + u) * L;
            const uint64_t cc = chunk < count ? chunk : count - 1u;
#pragma unroll
            for (uint32_t i = 0; i < kSummationGroup; ++i) {
                const uint64_t col = cc * kSummationGroup + i;
                x[u][i] = input_at(col < columns ? col : columns - 1u);
            }
        }
#pragma unroll
        for (uint32_t u = 0; u < U; ++u) {
            if (lane + static_cast<uint64_t>(k + u) * L < count) acc = atlas_q4_chunk_dot<2u>(acc, as_uint4(w[k + u]), x[u]);
        }
    }
    return acc;
}

// `team_partial` of a vector row against `N` inputs at once: the weights of each group are loaded once and every
// input has its own accumulator, which sees the same groups in the same order as `team_partial` would give it.
template <uint32_t Dtype, uint32_t L, uint32_t U, uint32_t N>
__device__ inline void team_partial_few(const unsigned char* row, uint64_t columns, const float* const* inputs,
                                        uint32_t lane, float (&acc)[N]) {
    constexpr uint32_t per = Dtype == 2u ? 8u : (Dtype == 3u ? 8u : 4u);
    constexpr uint32_t cpg = kSummationGroup / per;
    const uint64_t groups = (columns + kSummationGroup - 1u) / kSummationGroup;
#pragma unroll
    for (uint32_t n = 0; n < N; ++n) acc[n] = 0.0f;
    if constexpr (Dtype == 3u) {
        const uint2* codes = reinterpret_cast<const uint2*>(row);
        for (uint64_t g = lane; g < groups; g += static_cast<uint64_t>(L) * U) {
            uint2 w[U];
            float x[N][U][kSummationGroup];
#pragma unroll
            for (uint32_t u = 0; u < U; ++u) {
                const uint64_t gi = g + static_cast<uint64_t>(u) * L;
                const uint64_t gc = gi < groups ? gi : groups - 1u;
                w[u] = weight_load(codes + gc);
#pragma unroll
                for (uint32_t n = 0; n < N; ++n) {
#pragma unroll
                    for (uint32_t i = 0; i < kSummationGroup; ++i) x[n][u][i] = inputs[n][gc * kSummationGroup + i];
                }
            }
#pragma unroll
            for (uint32_t n = 0; n < N; ++n) {
#pragma unroll
                for (uint32_t u = 0; u < U; ++u) {
                    if (g + static_cast<uint64_t>(u) * L < groups) acc[n] = atlas_q4_i8_dot8(acc[n], w[u], x[n][u]);
                }
            }
        }
        return;
    }
    const Chunk* chunks = reinterpret_cast<const Chunk*>(row);
    const uint64_t count = columns / per;
    for (uint64_t g = lane; g < groups; g += static_cast<uint64_t>(L) * U) {
        Chunk w[U][cpg];
        float x[N][U][kSummationGroup];
#pragma unroll
        for (uint32_t u = 0; u < U; ++u) {
#pragma unroll
            for (uint32_t q = 0; q < cpg; ++q) {
                const uint64_t chunk = (g + static_cast<uint64_t>(u) * L) * cpg + q;
                w[u][q] = weight_load(chunks + (chunk < count ? chunk : count - 1u));
#pragma unroll
                for (uint32_t n = 0; n < N; ++n) {
#pragma unroll
                    for (uint32_t i = 0; i < per; ++i) {
                        const uint64_t col = chunk * per + i;
                        x[n][u][q * per + i] = inputs[n][col < columns ? col : columns - 1u];
                    }
                }
            }
        }
#pragma unroll
        for (uint32_t n = 0; n < N; ++n) {
#pragma unroll
            for (uint32_t u = 0; u < U; ++u) {
#pragma unroll
                for (uint32_t q = 0; q < cpg; ++q) {
                    if ((g + static_cast<uint64_t>(u) * L) * cpg + q < count) {
                        acc[n] = atlas_q4_chunk_dot<Dtype>(acc[n], as_uint4(w[u][q]), x[n][u] + q * per);
                    }
                }
            }
        }
    }
}

// `parallel_rows_from` for vector rows against `N` inputs: the sums of the inputs are formed in order n = 0..N-1,
// all threads of the block together, and `epilogue(n, row, sum)` consumes each finished sum of an in-range row in
// lane 0 of its team.
template <uint32_t Dtype, uint32_t L, uint32_t Threads, uint32_t U, uint32_t N, class RowPtr, class Epilogue>
__device__ inline void parallel_rows_few(const float* const* inputs, uint64_t columns, uint64_t rows,
                                         uint64_t first_row, uint64_t row_step, RowPtr row_ptr, Epilogue epilogue) {
    const uint32_t team = threadIdx.x / L;
    const uint32_t lane = threadIdx.x % L;
    for (uint64_t row0 = first_row; row0 < rows; row0 += row_step) {
        const uint64_t row = row0 + team;
        float acc[N];
        team_partial_few<Dtype, L, U, N>(row_ptr(row < rows ? row : rows - 1u), columns, inputs, lane, acc);
#pragma unroll
        for (uint32_t n = 0; n < N; ++n) {
            const float sum = team_sum<L, Threads>(acc[n]);
            if (lane == 0u && row < rows) epilogue(n, row, sum);
        }
    }
}

// A team per output row: the block's `Threads / L` teams take consecutive rows and the block walks the row groups
// first_row, first_row + row_step, ... below `rows`. `row_ptr(row)` gives the start of a row's weights (16-byte
// aligned when `vector`), `epilogue(row, sum)` consumes the finished sum of an in-range row in lane 0 of its team.
// The trip count is the same for every thread of the block, since `team_sum` may use block barriers.
template <uint32_t Dtype, uint32_t L, uint32_t Threads, uint32_t U, class InputAt, class RowPtr, class Epilogue>
__device__ inline void parallel_rows_from(InputAt input_at, uint64_t columns, uint64_t rows, uint64_t first_row,
                                          uint64_t row_step, bool vector, RowPtr row_ptr, Epilogue epilogue) {
    const uint32_t team = threadIdx.x / L;
    const uint32_t lane = threadIdx.x % L;
    for (uint64_t row0 = first_row; row0 < rows; row0 += row_step) {
        const uint64_t row = row0 + team;
        const float partial =
            team_partial<Dtype, L, U>(row_ptr(row < rows ? row : rows - 1u), columns, input_at, lane, vector);
        const float sum = team_sum<L, Threads>(partial);
        if (lane == 0u && row < rows) epilogue(row, sum);
    }
}

// A row's finished sum; int8 rows (Dtype 3) are then multiplied by their F32 scale.
template <uint32_t Dtype>
__device__ inline float atlas_q4_scaled(float sum, const float* scales, uint64_t row) {
    if constexpr (Dtype == 3u) return __fmul_rn(scales[row], sum);
    return sum;
}

template <uint32_t Dtype, uint32_t L, uint32_t Threads, uint32_t U>
__device__ __forceinline__ void parallel_linear_body(const float* __restrict__ input,
                                                     const unsigned char* __restrict__ weights,
                                                     const float* __restrict__ scales, uint64_t columns,
                                                     uint64_t rows, uint32_t bf16, uint32_t vector,
                                                     float* __restrict__ output) {
    constexpr uint32_t teams = Threads / L;
    const uint64_t row_bytes = columns * atlas_q4_element(Dtype);
    parallel_rows_from<Dtype, L, Threads, U>(
        PlainInput{input}, columns, rows, static_cast<uint64_t>(blockIdx.x) * teams,
        static_cast<uint64_t>(gridDim.x) * teams, vector != 0u,
        [=](uint64_t row) { return weights + row * row_bytes; },
        [=](uint64_t row, float sum) { output[row] = atlas_q4_round(atlas_q4_scaled<Dtype>(sum, scales, row), bf16); });
}

template <uint32_t Dtype, uint32_t L, uint32_t Threads, uint32_t U>
__global__ __launch_bounds__(Threads) void parallel_linear(FlowGate gate, const float* __restrict__ input,
                                                           const unsigned char* __restrict__ weights,
                                                           const float* __restrict__ scales, uint64_t columns,
                                                           uint64_t rows, uint32_t bf16, uint32_t vector,
                                                           float* __restrict__ output) {
    atlas_flow_wait(gate);
    parallel_linear_body<Dtype, L, Threads, U>(input, weights, scales, columns, rows, bf16, vector, output);
    atlas_flow_done(gate);
}
}  // namespace

#endif
