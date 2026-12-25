#include "atlas_hip_bf16.h"
#include "atlas_hip_block_dot.h"
#include "atlas_hip_bridge.h"
#include "atlas_hip_fp4.h"
#include "atlas_hip_helpers.h"
#include "atlas_hip_launch.h"
#include <hip/hip_runtime.h>
#include <limits>

// Indexer operations: Hadamard rotation with FP4 fake quantization, and index
// scoring. Every operation is integer arithmetic or one correctly rounded F32
// operation (no contraction), in the order of the CPU reference and the oracle,
// so both are bit-identical to the CPU.
#pragma clang fp contract(off)

namespace {
constexpr uint32_t kMaxRow = 1024u;
constexpr uint32_t kFp4Block = 32u;

__device__ float bf(uint32_t qat, float x) { return qat != 0u ? atlas_bf16_round(x) : x; }

// One workgroup per row, one thread per element. Each butterfly stage reads the
// partner into a register, synchronizes, then writes, which is the sequential
// stage order of the reference: the lower element becomes `a + b`, the upper
// `a - b`.
__global__ void hadamard_fp4(float* x, uint32_t row_len, float scale, uint32_t qat) {
    __shared__ float row[kMaxRow];
    const uint32_t i = threadIdx.x;
    float* source = x + static_cast<uint64_t>(blockIdx.x) * row_len;
    row[i] = source[i];
    __syncthreads();
    for (uint32_t half = 1u; half < row_len; half <<= 1u) {
        const float own = row[i];
        const float partner = row[i ^ half];
        __syncthreads();
        row[i] = (i & half) == 0u ? __fadd_rn(own, partner) : __fsub_rn(partner, own);
        __syncthreads();
    }
    const float rotated = bf(qat, __fmul_rn(row[i], scale));
    if (qat == 0u) {
        source[i] = rotated;
        return;
    }
    __syncthreads();
    row[i] = rotated;
    __syncthreads();
    const uint32_t first = i - i % kFp4Block;
    float amax = 0.0f;
    for (uint32_t k = 0u; k < kFp4Block; ++k) amax = fmaxf(amax, fabsf(row[first + k]));
    source[i] = atlas_fp4_fake_quantise(rotated, atlas_fp4_round_scale(amax));
}

constexpr uint32_t kScoreThreads = 64u;

// One workgroup per index row. Heads are processed in chunks of one per thread;
// each thread forms `bf(dot_blocked(q_h, row))` with the 128-element block
// partials added ascending, then thread 0 adds `bf(max(dot, 0) * w_h)` over the
// heads in ascending order from 0.0.
__global__ void indexer_score(const float* query, const float* weights, const float* rows, uint64_t heads,
                              uint64_t head_dim, uint32_t qat, float* y) {
    __shared__ float dots[kScoreThreads];
    const float* row = rows + static_cast<uint64_t>(blockIdx.x) * head_dim;
    float total = 0.0f;
    for (uint64_t first = 0; first < heads; first += kScoreThreads) {
        const uint64_t head = first + threadIdx.x;
        if (head < heads) {
            const float* q = query + head * head_dim;
            float sum = 0.0f;
            for (uint64_t low = 0; low < head_dim; low += ATLAS_DOT_BLOCK) {
                const uint64_t high = low + ATLAS_DOT_BLOCK < head_dim ? low + ATLAS_DOT_BLOCK : head_dim;
                float partial = 0.0f;
                for (uint64_t k = low; k < high; ++k) partial = __fadd_rn(partial, __fmul_rn(q[k], row[k]));
                sum = __fadd_rn(sum, partial);
            }
            dots[threadIdx.x] = bf(qat, sum);
        }
        __syncthreads();
        if (threadIdx.x == 0u) {
            const uint64_t count = heads - first < kScoreThreads ? heads - first : kScoreThreads;
            for (uint64_t h = 0; h < count; ++h) {
                total = __fadd_rn(total, bf(qat, __fmul_rn(fmaxf(dots[h], 0.0f), weights[first + h])));
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0u) y[blockIdx.x] = bf(qat, total);
}

bool valid_span(const void* p, uint64_t offset, uint64_t count) {
    const uint64_t max = static_cast<uint64_t>(std::numeric_limits<size_t>::max());
    return p != nullptr && count != 0u && offset <= max && count <= (max - offset) / 4u;
}
}  // namespace

extern "C" int32_t atlas_hip_hadamard_fp4_v1(void* span, uint64_t offset, uint64_t rows, uint64_t row_len,
                                             float scale, uint32_t qat) {
    if (rows == 0u || row_len == 0u || row_len > kMaxRow || (row_len & (row_len - 1u)) != 0u || qat > 1u ||
        (qat == 1u && row_len % kFp4Block != 0u) || rows > UINT32_MAX || rows > UINT64_MAX / row_len ||
        !valid_span(span, offset, rows * row_len)) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    return ATLAS_HIP_LAUNCH(hadamard_fp4, dim3(static_cast<uint32_t>(rows)), dim3(static_cast<uint32_t>(row_len)), 0,
                       nullptr, atlas_float_at(span, offset), static_cast<uint32_t>(row_len), scale, qat);
}

extern "C" int32_t atlas_hip_indexer_score_v1(const void* query, uint64_t query_offset, const void* weights,
                                              uint64_t weight_offset, const void* rows, uint64_t rows_offset,
                                              uint64_t heads, uint64_t head_dim, uint64_t row_count,
                                              uint32_t qat, void* output, uint64_t output_offset) {
    if (heads == 0u || head_dim == 0u || row_count == 0u || qat > 1u || row_count > UINT32_MAX ||
        heads > UINT64_MAX / head_dim || row_count > UINT64_MAX / head_dim ||
        !valid_span(query, query_offset, heads * head_dim) || !valid_span(weights, weight_offset, heads) ||
        !valid_span(rows, rows_offset, row_count * head_dim) || !valid_span(output, output_offset, row_count)) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    return ATLAS_HIP_LAUNCH(indexer_score, dim3(static_cast<uint32_t>(row_count)), dim3(kScoreThreads), 0, nullptr,
                       atlas_float_at(query, query_offset), atlas_float_at(weights, weight_offset), atlas_float_at(rows, rows_offset),
                       heads, head_dim, qat, atlas_float_at(output, output_offset));
}
