#pragma once

#include "atlas_qwen4_common.h"

#pragma clang fp contract(off)

namespace {
// Scaled by the plain-sum inverse RMS and (1 + weight), rounded; every thread must call it.
__device__ inline void head_norm(float* x, float* inverse_slot, const unsigned char* weight, uint64_t head_dim,
                                 float epsilon, uint32_t dtype, uint32_t bf16) {
    __syncthreads();
    if (threadIdx.x == 0u) {
        float sum = 0.0f;
        for (uint64_t i = 0; i < head_dim; ++i) sum = __fadd_rn(sum, __fmul_rn(x[i], x[i]));
        *inverse_slot =
            __fdiv_rn(1.0f, sqrtf(__fadd_rn(__fdiv_rn(sum, static_cast<float>(head_dim)), epsilon)));
    }
    __syncthreads();
    float value = 0.0f;
    if (threadIdx.x < head_dim) {
        value = atlas_q4_round(
            __fmul_rn(__fmul_rn(x[threadIdx.x], *inverse_slot), __fadd_rn(1.0f, atlas_q4_weight(weight, threadIdx.x, dtype))),
            bf16);
    }
    __syncthreads();
    if (threadIdx.x < head_dim) x[threadIdx.x] = value;
    __syncthreads();
}

// `rotate`'s rounded cosine and sine of element `i`.
__device__ inline void rope_angle(uint64_t i, uint64_t rotary, float base, float position, uint32_t bf16,
                                  float& cosine, float& sine) {
    const uint64_t half = rotary / 2u;
    const uint64_t pair = i < half ? i : i - half;
    const float exponent = __fdiv_rn(static_cast<float>(2u * pair), static_cast<float>(rotary));
    const float frequency =
        __fdiv_rn(1.0f, static_cast<float>(pow(static_cast<double>(base), static_cast<double>(exponent))));
    const float angle = __fmul_rn(position, frequency);
    cosine = atlas_q4_round(atlas_cos_rounded(angle), bf16);
    sine = atlas_q4_round(atlas_sin_rounded(angle), bf16);
}

__device__ inline void rotate(float* x, uint64_t rotary, float base, float position, uint32_t bf16) {
    const uint64_t half = rotary / 2u;
    float result = 0.0f;
    const bool active = threadIdx.x < rotary;
    if (active) {
        const uint64_t i = threadIdx.x;
        float cosine = 0.0f;
        float sine = 0.0f;
        rope_angle(i, rotary, base, position, bf16, cosine, sine);
        const float rotated = i < half ? -x[i + half] : x[i - half];
        result = atlas_q4_round(__fadd_rn(atlas_q4_round(__fmul_rn(x[i], cosine), bf16),
                                          atlas_q4_round(__fmul_rn(rotated, sine), bf16)),
                                bf16);
    }
    __syncthreads();
    if (active) x[threadIdx.x] = result;
    __syncthreads();
}
}  // namespace
