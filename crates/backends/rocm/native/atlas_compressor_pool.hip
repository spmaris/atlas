#include "atlas_hip_bridge.h"
#include "atlas_hip_helpers.h"
#include "atlas_hip_launch.h"
#include "atlas_hip_math.h"
#include <hip/hip_runtime.h>
#include <cmath>
#include <limits>

// Scalar reference-order kernel for compressor pooling, one thread per channel.
// Every add, subtract, multiply and divide is separately rounded (no
// contraction); per channel the maximum, the exponential total and the pooled
// sum all run in row order, exactly like the CPU reference. The exponentials are
// recomputed per pass instead of stored, which is deterministic. `exp` goes through
// atlas_exp_rounded (double result rounded to float), which agrees with the CPU
// except in rare double-rounding cases.
#pragma clang fp contract(off)

namespace {
constexpr uint32_t kThreads = 128u;

__device__ float bias_at(const void* bias, uint32_t bf16, uint64_t index) {
    if (bf16 == 0u) return static_cast<const float*>(bias)[index];
    const unsigned short half = static_cast<const unsigned short*>(bias)[index];
    return __uint_as_float(static_cast<uint32_t>(half) << 16);
}

// The score of one element, plus its position bias if the pool has one.
__device__ float score_at(const float* scores, const void* bias, uint32_t bf16, uint64_t index) {
    return bias == nullptr ? scores[index] : __fadd_rn(scores[index], bias_at(bias, bf16, index));
}

__global__ void compressor_pool(const float* values, const float* scores, const void* bias,
                                uint32_t bf16, uint64_t ratio, uint64_t width, float* y) {
    for (uint64_t c = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; c < width;
         c += static_cast<uint64_t>(gridDim.x) * blockDim.x) {
        float maximum = -INFINITY;
        for (uint64_t r = 0; r < ratio; ++r) {
            const float t = score_at(scores, bias, bf16, r * width + c);
            maximum = fmaxf(maximum, t);
        }
        float total = 0.0f;
        for (uint64_t r = 0; r < ratio; ++r) {
            const float t = score_at(scores, bias, bf16, r * width + c);
            total = __fadd_rn(total, atlas_exp_rounded(__fsub_rn(t, maximum)));
        }
        float pooled = 0.0f;
        for (uint64_t r = 0; r < ratio; ++r) {
            const float t = score_at(scores, bias, bf16, r * width + c);
            const float weight = __fdiv_rn(atlas_exp_rounded(__fsub_rn(t, maximum)), total);
            pooled = __fadd_rn(pooled, __fmul_rn(values[r * width + c], weight));
        }
        y[c] = pooled;
    }
}

bool valid_span(const void* p, uint64_t offset, uint64_t count, uint64_t element) {
    const uint64_t max = static_cast<uint64_t>(std::numeric_limits<size_t>::max());
    return p != nullptr && count != 0u && offset <= max && count <= (max - offset) / element;
}
}  // namespace

extern "C" int32_t atlas_hip_compressor_pool_v1(const void* values, uint64_t value_offset,
    const void* scores, uint64_t score_offset, const void* bias, uint64_t bias_offset,
    uint32_t bias_bf16, uint64_t ratio, uint64_t width, void* output, uint64_t output_offset) {
    if (ratio == 0u || width == 0u || ratio > UINT64_MAX / width || bias_bf16 > 1u) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    const uint64_t plane = ratio * width;
    if (!valid_span(values, value_offset, plane, 4u) ||
        !valid_span(scores, score_offset, plane, 4u) ||
        (bias != nullptr && !valid_span(bias, bias_offset, plane, bias_bf16 != 0u ? 2u : 4u)) ||
        !valid_span(output, output_offset, width, 4u)) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    const uint64_t blocks = atlas_ceil_div(width, kThreads);
    const uint32_t grid = static_cast<uint32_t>(blocks < atlas_max_grid ? blocks : atlas_max_grid);
    return ATLAS_HIP_LAUNCH(compressor_pool, dim3(grid), dim3(kThreads), 0, nullptr,
                       reinterpret_cast<const float*>(atlas_bytes_at(values, value_offset)),
                       reinterpret_cast<const float*>(atlas_bytes_at(scores, score_offset)),
                       bias == nullptr ? nullptr : static_cast<const void*>(atlas_bytes_at(bias, bias_offset)), bias_bf16, ratio,
                       width,
                       reinterpret_cast<float*>(static_cast<unsigned char*>(output) + output_offset));
}
