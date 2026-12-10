#ifndef ATLAS_HIP_BLOCK_DOT_H
#define ATLAS_HIP_BLOCK_DOT_H

#include <hip/hip_runtime.h>
#include <stdint.h>

// Thread count of every kernel that calls `atlas_block_dot`: the launch must use exactly this
// block size so the shared partial buffer is large enough.
#define ATLAS_DOT_THREADS 256u
// Elements summed sequentially inside one partial.
#define ATLAS_DOT_BLOCK 128u

// Block-parallel version of the reference blocked sum, bit-identical to the sequential form
//   total = 0; for each 128-element block: partial = 0; partial = partial + term(k) for k ascending;
//   total = total + partial;
// One thread computes one block's partial with that same sequential inner loop; after a barrier
// thread 0 adds the partials to `total` in ascending block order, starting from 0.0f. More than
// ATLAS_DOT_THREADS blocks are processed in consecutive rounds, so the order is unchanged and the
// shared memory use is fixed. `term(k)` is the already-rounded k-th addend. Must be called by every
// thread of the block (it contains barriers); every thread receives the total.
template <typename Term>
__device__ inline float atlas_block_dot(uint64_t n, Term term) {
    __shared__ float partials[ATLAS_DOT_THREADS];
    __shared__ float shared_total;
    const uint64_t blocks = n / ATLAS_DOT_BLOCK + (n % ATLAS_DOT_BLOCK != 0u ? 1u : 0u);
    float total = 0.0f;
    for (uint64_t first = 0; first < blocks; first += ATLAS_DOT_THREADS) {
        const uint64_t index = first + threadIdx.x;
        if (index < blocks) {
            const uint64_t low = index * ATLAS_DOT_BLOCK;
            const uint64_t high = low + ATLAS_DOT_BLOCK < n ? low + ATLAS_DOT_BLOCK : n;
            float partial = 0.0f;
            for (uint64_t k = low; k < high; ++k) partial = __fadd_rn(partial, term(k));
            partials[threadIdx.x] = partial;
        }
        __syncthreads();
        if (threadIdx.x == 0u) {
            const uint64_t left = blocks - first;
            const uint64_t count = left < ATLAS_DOT_THREADS ? left : ATLAS_DOT_THREADS;
            for (uint64_t i = 0; i < count; ++i) total = __fadd_rn(total, partials[i]);
        }
        __syncthreads();
    }
    if (threadIdx.x == 0u) shared_total = total;
    __syncthreads();
    const float result = shared_total;
    __syncthreads();
    return result;
}

// Rows of a matrix-vector product that one GPU block of `atlas_row_block_dot` covers: as many
// whole rows as fit their block partials into ATLAS_DOT_THREADS threads, or one row (in rounds)
// when a row has more blocks than that. `blocks` is at least 1.
__host__ __device__ inline uint64_t atlas_rows_per_group(uint64_t blocks) {
    return blocks <= ATLAS_DOT_THREADS ? ATLAS_DOT_THREADS / blocks : 1u;
}

// Row-parallel form of the per-row reference loop
//   accumulator = 0; for block ascending: accumulator = accumulator + term(row, block);
//   y[row] = accumulator;
// where `term(row, block)` is that block's complete addend (its sequential partial, already
// multiplied by any scale exactly as the reference does before the add). One thread computes one
// (row, block) term into shared memory; after a barrier one thread per row adds its row's terms in
// ascending block order starting from 0.0f, which is the reference sum bit for bit. GPU block g
// covers rows [g * atlas_rows_per_group(blocks), ...); a row with more than ATLAS_DOT_THREADS
// blocks is covered alone, in consecutive rounds as `atlas_block_dot`, so shared memory is fixed.
// The launch must use exactly ATLAS_DOT_THREADS threads and
// ceil(rows / atlas_rows_per_group(blocks)) blocks; every thread must call it (barriers).
template <typename Term>
__device__ inline void atlas_row_block_dot(uint64_t rows, uint64_t blocks, Term term, float* y) {
    __shared__ float terms[ATLAS_DOT_THREADS];
    if (blocks <= ATLAS_DOT_THREADS) {
        const uint64_t per_group = ATLAS_DOT_THREADS / blocks;
        const uint64_t first_row = static_cast<uint64_t>(blockIdx.x) * per_group;
        const uint64_t local_row = threadIdx.x / blocks;
        if (local_row < per_group && first_row + local_row < rows) {
            terms[threadIdx.x] = term(first_row + local_row, threadIdx.x % blocks);
        }
        __syncthreads();
        if (threadIdx.x < per_group && first_row + threadIdx.x < rows) {
            float accumulator = 0.0f;
            for (uint64_t i = 0; i < blocks; ++i) {
                accumulator = __fadd_rn(accumulator, terms[threadIdx.x * blocks + i]);
            }
            y[first_row + threadIdx.x] = accumulator;
        }
        return;
    }
    const uint64_t row = blockIdx.x;
    float accumulator = 0.0f;
    for (uint64_t first = 0; first < blocks; first += ATLAS_DOT_THREADS) {
        const uint64_t index = first + threadIdx.x;
        if (index < blocks) terms[threadIdx.x] = term(row, index);
        __syncthreads();
        if (threadIdx.x == 0u) {
            const uint64_t left = blocks - first;
            const uint64_t count = left < ATLAS_DOT_THREADS ? left : ATLAS_DOT_THREADS;
            for (uint64_t i = 0; i < count; ++i) accumulator = __fadd_rn(accumulator, terms[i]);
        }
        __syncthreads();
    }
    if (threadIdx.x == 0u) y[row] = accumulator;
}

// dot(a, b) with the reference blocked order, computed by the whole thread block (every thread of
// the block must call it and receives the total).
__device__ inline float atlas_dot_blocked(const float* a, const float* b, uint64_t n) {
    return atlas_block_dot(n, [=](uint64_t k) { return __fmul_rn(a[k], b[k]); });
}

#endif
