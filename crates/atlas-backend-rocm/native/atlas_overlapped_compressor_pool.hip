#include "atlas_hip_bridge.h"
#include "atlas_hip_math.h"
#include <hip/hip_runtime.h>
#include <cmath>
#include <limits>

// Overlapped (coefficient 2) compressor pooling, one thread per output channel.
// Per channel the 2 * ratio terms run in the oracle's order: the previous group's
// rows at channel `c` (or `(0, -inf)` when there is no previous group), then the
// current group's rows at channel `head_dim + c`. Every add, subtract, multiply
// and divide is separately rounded (no contraction); the maximum, the
// exponential total and the pooled sum all run in term order, exactly like the
// CPU reference. The exponential uses atlas_exp_rounded (double result rounded to float), which
// agrees with the CPU except in rare double-rounding cases.
#pragma clang fp contract(off)

namespace {
constexpr uint32_t kThreads = 128u;
constexpr uint64_t kMaxGrid = 65535u;

struct Planes {
    const float* previous_values;  // null for group 0
    const float* previous_scores;
    const float* values;
    const float* scores;
    const void* bias;
    uint32_t bf16;
    uint64_t ratio;
    uint64_t head_dim;
};

__device__ float bias_at(const Planes& p, uint64_t index) {
    if (p.bf16 == 0u) return static_cast<const float*>(p.bias)[index];
    const unsigned short half = static_cast<const unsigned short*>(p.bias)[index];
    return __uint_as_float(static_cast<uint32_t>(half) << 16);
}

__device__ float term_value(const Planes& p, uint64_t width, uint64_t c, uint64_t t) {
    if (t < p.ratio) return p.previous_values == nullptr ? 0.0f : p.previous_values[t * width + c];
    return p.values[(t - p.ratio) * width + p.head_dim + c];
}

__device__ float term_score(const Planes& p, uint64_t width, uint64_t c, uint64_t t) {
    if (t < p.ratio) {
        if (p.previous_scores == nullptr) return -INFINITY;
        return __fadd_rn(p.previous_scores[t * width + c], bias_at(p, t * width + c));
    }
    const uint64_t index = (t - p.ratio) * width + p.head_dim + c;
    return __fadd_rn(p.scores[index], bias_at(p, index));
}

__global__ void overlapped_compressor_pool(Planes p, float* y) {
    const uint64_t width = 2u * p.head_dim;
    const uint64_t terms = 2u * p.ratio;
    for (uint64_t c = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; c < p.head_dim;
         c += static_cast<uint64_t>(gridDim.x) * blockDim.x) {
        float maximum = -INFINITY;
        for (uint64_t t = 0; t < terms; ++t) maximum = fmaxf(maximum, term_score(p, width, c, t));
        float total = 0.0f;
        for (uint64_t t = 0; t < terms; ++t) {
            total = __fadd_rn(total, atlas_exp_rounded(__fsub_rn(term_score(p, width, c, t), maximum)));
        }
        float pooled = 0.0f;
        for (uint64_t t = 0; t < terms; ++t) {
            const float weight = __fdiv_rn(atlas_exp_rounded(__fsub_rn(term_score(p, width, c, t), maximum)), total);
            pooled = __fadd_rn(pooled, __fmul_rn(term_value(p, width, c, t), weight));
        }
        y[c] = pooled;
    }
}

bool valid_span(const void* p, uint64_t offset, uint64_t count, uint64_t element) {
    const uint64_t max = static_cast<uint64_t>(std::numeric_limits<size_t>::max());
    return p != nullptr && count != 0u && offset <= max && count <= (max - offset) / element;
}
const unsigned char* bytes_at(const void* p, uint64_t offset) {
    return static_cast<const unsigned char*>(p) + offset;
}
}  // namespace

extern "C" int32_t atlas_hip_overlapped_compressor_pool_v1(
    const void* previous_values, uint64_t previous_value_offset, const void* previous_scores,
    uint64_t previous_score_offset, const void* values, uint64_t value_offset, const void* scores,
    uint64_t score_offset, const void* bias, uint64_t bias_offset, uint32_t bias_bf16,
    uint64_t ratio, uint64_t head_dim, void* output, uint64_t output_offset) {
    if (ratio == 0u || head_dim == 0u || head_dim > UINT64_MAX / 2u || bias_bf16 > 1u ||
        ratio > UINT64_MAX / (2u * head_dim)) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    const uint64_t plane = ratio * 2u * head_dim;
    const bool has_previous = previous_values != nullptr || previous_scores != nullptr;
    if (!valid_span(values, value_offset, plane, 4u) || !valid_span(scores, score_offset, plane, 4u) ||
        !valid_span(bias, bias_offset, plane, bias_bf16 != 0u ? 2u : 4u) ||
        !valid_span(output, output_offset, head_dim, 4u) ||
        (has_previous && (!valid_span(previous_values, previous_value_offset, plane, 4u) ||
                          !valid_span(previous_scores, previous_score_offset, plane, 4u)))) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    Planes planes;
    planes.previous_values =
        has_previous ? reinterpret_cast<const float*>(bytes_at(previous_values, previous_value_offset)) : nullptr;
    planes.previous_scores =
        has_previous ? reinterpret_cast<const float*>(bytes_at(previous_scores, previous_score_offset)) : nullptr;
    planes.values = reinterpret_cast<const float*>(bytes_at(values, value_offset));
    planes.scores = reinterpret_cast<const float*>(bytes_at(scores, score_offset));
    planes.bias = bytes_at(bias, bias_offset);
    planes.bf16 = bias_bf16;
    planes.ratio = ratio;
    planes.head_dim = head_dim;
    const uint64_t blocks = head_dim / kThreads + (head_dim % kThreads != 0u ? 1u : 0u);
    const uint32_t grid = static_cast<uint32_t>(blocks < kMaxGrid ? blocks : kMaxGrid);
    hipLaunchKernelGGL(overlapped_compressor_pool, dim3(grid), dim3(kThreads), 0, nullptr, planes,
                       reinterpret_cast<float*>(static_cast<unsigned char*>(output) + output_offset));
    return static_cast<int32_t>(hipGetLastError());
}
