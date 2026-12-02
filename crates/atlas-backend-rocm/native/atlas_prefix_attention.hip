#include "atlas_hip_bridge.h"
#include "atlas_hip_math.h"
#include <hip/hip_runtime.h>
#include <cmath>
#include <limits>

// Scalar reference-order kernel for attention over cached key and value rows.
// Every multiply, add and divide is separately rounded (no contraction); the
// scores, the denominator and the weighted sum all run in key order and the
// weighted sum starts from the first term, exactly like the CPU reference.
// Scores are recomputed per pass instead of stored, which is deterministic.
// The exponential uses atlas_exp_rounded (double result rounded to float), which
// agrees with the CPU except in rare double-rounding cases.
#pragma clang fp contract(off)

namespace {
__device__ float scaled_score(const float* query, const float* key, uint64_t head_dim,
                              float divisor) {
    float score = 0.0f;
    for (uint64_t c = 0; c < head_dim; ++c) score = __fadd_rn(score, __fmul_rn(query[c], key[c]));
    return __fdiv_rn(score, divisor);
}

__global__ void prefix_attention(const float* q, const float* k, const float* v, uint64_t heads,
                                 uint64_t head_dim, uint64_t keys, float* y) {
    const uint64_t row = heads * head_dim;
    const float divisor = sqrtf(static_cast<float>(head_dim));
    for (uint64_t h = 0; h < heads; ++h) {
        const float* query = q + h * head_dim;
        float maximum = 0.0f;
        for (uint64_t j = 0; j < keys; ++j) {
            const float score = scaled_score(query, k + j * row + h * head_dim, head_dim, divisor);
            if (j == 0u || score > maximum) maximum = score;
        }
        float denominator = 0.0f;
        for (uint64_t j = 0; j < keys; ++j) {
            const float score = scaled_score(query, k + j * row + h * head_dim, head_dim, divisor);
            const float numerator = atlas_exp_rounded(__fsub_rn(score, maximum));
            denominator = j == 0u ? numerator : __fadd_rn(denominator, numerator);
        }
        for (uint64_t j = 0; j < keys; ++j) {
            const float score = scaled_score(query, k + j * row + h * head_dim, head_dim, divisor);
            const float weight = __fdiv_rn(atlas_exp_rounded(__fsub_rn(score, maximum)), denominator);
            const float* value = v + j * row + h * head_dim;
            for (uint64_t c = 0; c < head_dim; ++c) {
                const float term = __fmul_rn(weight, value[c]);
                y[h * head_dim + c] = j == 0u ? term : __fadd_rn(y[h * head_dim + c], term);
            }
        }
    }
}

bool valid_span(const void* p, uint64_t offset, uint64_t count, uint64_t element) {
    const uint64_t max = static_cast<uint64_t>(std::numeric_limits<size_t>::max());
    return p != nullptr && count != 0u && offset <= max && count <= (max - offset) / element;
}
const float* input_at(const void* p, uint64_t offset) {
    return reinterpret_cast<const float*>(static_cast<const unsigned char*>(p) + offset);
}
float* output_at(void* p, uint64_t offset) {
    return reinterpret_cast<float*>(static_cast<unsigned char*>(p) + offset);
}
}  // namespace

extern "C" int32_t atlas_hip_prefix_attention_v1(const void* query, uint64_t query_offset,
    const void* keys, uint64_t key_offset, const void* values, uint64_t value_offset,
    uint64_t heads, uint64_t head_dim, uint64_t key_count, void* output, uint64_t output_offset) {
    if (heads == 0u || head_dim == 0u || key_count == 0u || heads > UINT64_MAX / head_dim) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    const uint64_t row = heads * head_dim;
    if (key_count > UINT64_MAX / row) return static_cast<int32_t>(hipErrorInvalidValue);
    const uint64_t plane = row * key_count;
    if (!valid_span(query, query_offset, row, 4u) || !valid_span(keys, key_offset, plane, 4u) ||
        !valid_span(values, value_offset, plane, 4u) || !valid_span(output, output_offset, row, 4u)) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    hipLaunchKernelGGL(prefix_attention, dim3(1), dim3(1), 0, nullptr, input_at(query, query_offset),
                       input_at(keys, key_offset), input_at(values, value_offset), heads, head_dim,
                       key_count, output_at(output, output_offset));
    return static_cast<int32_t>(hipGetLastError());
}
