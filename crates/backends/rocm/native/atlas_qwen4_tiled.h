#ifndef ATLAS_QWEN4_TILED_H
#define ATLAS_QWEN4_TILED_H

#include "atlas_qwen4_common.h"

namespace {
constexpr uint32_t kGroup = 4u;

// Plain native vector: unlike `uint4`, copies of it stay in registers instead of becoming memcpy on a local array.
typedef unsigned int Chunk __attribute__((ext_vector_type(4)));

__device__ inline uint4 as_uint4(Chunk c) { return make_uint4(c.x, c.y, c.z, c.w); }

// Workgroup barrier ordering only LDS accesses: `__syncthreads` would also wait for the global loads that are
// deliberately still in flight.
__device__ inline void lds_barrier() {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}

// A block owns R output rows and walks the columns in tiles of T. All R*H threads load the R x T weight
// tile with coalesced 16-byte reads, one tile ahead through registers, into padded double-buffered LDS;
// the first R threads then each add their own row's tile in column order. Only the data movement differs
// from a thread reading its own row; every row is still one thread's plain left-to-right sum.
// `row_ptr(row)` gives the 16-byte aligned start of a row's `columns` weights (so one launch can cover rows
// of several tensors), `epilogue(row, sum)` consumes the finished F32 sum of an in-range row and
// `input_at(column)` yields column `column` of the F32 input vector (a plain load, or a value computed from
// other tensors). The block handles the row groups first_row, first_row + row_step, ... below `rows`.
template <uint32_t Dtype, uint32_t R, uint32_t H, uint32_t T, class InputAt, class RowPtr, class Epilogue>
__device__ inline void tiled_rows_from(InputAt input_at, uint64_t columns, uint64_t rows, uint64_t first_row,
                                       uint64_t row_step, RowPtr row_ptr, Epilogue epilogue) {
    constexpr uint32_t per = Dtype == 2u ? 8u : 4u;
    constexpr uint32_t cpr = T / per;
    constexpr uint32_t threads = R * H;
    constexpr uint32_t cpt = cpr / H;
    constexpr uint32_t row_bytes = cpr * 16u + 16u;
    constexpr uint32_t xpt = (T + threads - 1u) / threads;
    static_assert(cpr % H == 0u && cpr % kGroup == 0u, "tile chunks must split evenly over threads and groups");
    __shared__ __align__(16) unsigned char tile[2][R * row_bytes];
    __shared__ __align__(16) float xtile[2][T];
    const uint64_t per_row = columns / per;
    const uint32_t tiles = static_cast<uint32_t>((per_row + cpr - 1u) / cpr);
    const uint32_t tid = threadIdx.x;
    for (uint64_t row0 = first_row; row0 < rows; row0 += row_step) {
        // Loads are unconditional (out-of-range chunks re-read the last valid row or column) so the compiler can
        // count them in flight; stores to LDS are unconditional too and the sum never reads what they put there.
        const Chunk* row_base[cpt];
#pragma unroll
        for (uint32_t i = 0; i < cpt; ++i) {
            const uint64_t row = row0 + (tid + i * threads) / cpr;
            row_base[i] = row_ptr(row < rows ? row : rows - 1u);
        }
        Chunk staged[cpt];
        float xstaged[xpt];
        auto load = [&](uint32_t t) {
#pragma unroll
            for (uint32_t i = 0; i < xpt; ++i) {
                const uint64_t col = static_cast<uint64_t>(t) * T + (tid + i * threads) % T;
                xstaged[i] = input_at(col < columns ? col : columns - 1u);
            }
#pragma unroll
            for (uint32_t i = 0; i < cpt; ++i) {
                const uint64_t col = static_cast<uint64_t>(t) * cpr + (tid + i * threads) % cpr;
                staged[i] = weight_load(row_base[i] + (col < per_row ? col : per_row - 1u));
            }
        };
        auto read_group = [](const unsigned char* row, const float* xt, uint32_t c, Chunk(&w)[kGroup],
                             float(&xv)[kGroup][per]) {
#pragma unroll
            for (uint32_t g = 0; g < kGroup; ++g) {
                w[g] = *reinterpret_cast<const Chunk*>(row + (c + g) * 16u);
#pragma unroll
                for (uint32_t i = 0; i < per; ++i) xv[g][i] = xt[(c + g) * per + i];
            }
        };
        float acc = 0.0f;
        load(0u);
        for (uint32_t t = 0; t < tiles; ++t) {
            const uint32_t buffer = t & 1u;
#pragma unroll
            for (uint32_t i = 0; i < xpt; ++i) xtile[buffer][(tid + i * threads) % T] = xstaged[i];
#pragma unroll
            for (uint32_t i = 0; i < cpt; ++i) {
                const uint32_t q = tid + i * threads;
                *reinterpret_cast<Chunk*>(&tile[buffer][(q / cpr) * row_bytes + (q % cpr) * 16u]) = staged[i];
            }
            load(t + 1u < tiles ? t + 1u : t);
            lds_barrier();
            if (tid < R) {
                const uint64_t left = per_row - static_cast<uint64_t>(t) * cpr;
                const unsigned char* mine = &tile[buffer][tid * row_bytes];
                const float* x = xtile[buffer];
                if (left >= cpr) {
                    // Groups of kGroup chunks are read from LDS one group ahead of the sum.
                    Chunk current[kGroup];
                    float xs[kGroup][per];
                    read_group(mine, x, 0u, current, xs);
                    for (uint32_t c = 0; c < cpr; c += kGroup) {
                        Chunk next[kGroup];
                        float xn[kGroup][per];
                        if (c + kGroup < cpr) read_group(mine, x, c + kGroup, next, xn);
#pragma unroll
                        for (uint32_t g = 0; g < kGroup; ++g) {
                            acc = atlas_q4_chunk_dot<Dtype>(acc, as_uint4(current[g]), xs[g]);
                        }
#pragma unroll
                        for (uint32_t g = 0; g < kGroup; ++g) {
                            current[g] = next[g];
#pragma unroll
                            for (uint32_t i = 0; i < per; ++i) xs[g][i] = xn[g][i];
                        }
                    }
                } else {
                    for (uint32_t c = 0; c < left; ++c) {
                        acc = atlas_q4_chunk_dot<Dtype>(
                            acc, as_uint4(*reinterpret_cast<const Chunk*>(mine + c * 16u)), x + c * per);
                    }
                }
            }
        }
        if (tid < R && row0 + tid < rows) epilogue(row0 + tid, acc);
        __syncthreads();
    }
}

// Plain load of the F32 input vector.
struct PlainInput {
    const float* __restrict__ values;
    __device__ inline float operator()(uint64_t column) const { return values[column]; }
};

// Every block walks the row groups of the whole grid.
template <uint32_t Dtype, uint32_t R, uint32_t H, uint32_t T, class RowPtr, class Epilogue>
__device__ inline void tiled_rows(const float* __restrict__ input, uint64_t columns, uint64_t rows, RowPtr row_ptr,
                                  Epilogue epilogue) {
    tiled_rows_from<Dtype, R, H, T>(PlainInput{input}, columns, rows, static_cast<uint64_t>(blockIdx.x) * R,
                                    static_cast<uint64_t>(gridDim.x) * R, row_ptr, epilogue);
}
}  // namespace

#endif
