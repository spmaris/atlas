#ifndef ATLAS_HIP_FP4_H
#define ATLAS_HIP_FP4_H

#include "atlas_hip_bf16.h"
#include <hip/hip_runtime.h>
#include <stdint.h>

// FP4 (E2M1) fake quantization shared by the indexer and the quantization kernels. Integer arithmetic or
// one correctly rounded F32 operation per step, so results are bit-identical to the CPU reference. The
// including file must disable floating-point contraction.

constexpr float kAtlasFp4Max = 6.0f;
// 1 / 6 rounded to f32, the constant `atlas_fp4_round_scale` multiplies by.
constexpr float kAtlasFp4MaxInv = 1.0f / 6.0f;
constexpr float kAtlasE2m1[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};

// The power of two at or above a sixth of `amax` (at least 6 * 2^-126), built from the exponent bits.
__device__ inline float atlas_fp4_round_scale(float amax) {
    const float floored = fmaxf(amax, __fmul_rn(kAtlasFp4Max, 1.17549435e-38f));
    const uint32_t bits = __float_as_uint(__fmul_rn(floored, kAtlasFp4MaxInv));
    const int32_t exponent = static_cast<int32_t>((bits >> 23u) & 0xFFu);
    const int32_t log2_ceil = exponent - 127 + ((bits & 0x007FFFFFu) != 0u ? 1 : 0);
    return __uint_as_float(static_cast<uint32_t>(log2_ceil + 127) << 23u);
}

// Nearest E2M1 value, ties to the even code, sign kept.
__device__ inline float atlas_round_to_e2m1(float value) {
    const float magnitude = fminf(fabsf(value), kAtlasFp4Max);
    uint32_t code = 7u;
    for (uint32_t k = 0u; k < 7u; ++k) {
        const float midpoint = __fmul_rn(__fadd_rn(kAtlasE2m1[k], kAtlasE2m1[k + 1u]), 0.5f);
        if (magnitude < midpoint) {
            code = k;
            break;
        }
        if (magnitude == midpoint) {
            code = (k % 2u == 0u) ? k : k + 1u;
            break;
        }
    }
    return copysignf(kAtlasE2m1[code], value);
}

// (x / scale) clamped to +-6, rounded to E2M1, multiplied back and rounded to BF16.
__device__ inline float atlas_fp4_fake_quantise(float x, float scale) {
    float clamped = __fdiv_rn(x, scale);
    if (clamped < -kAtlasFp4Max) clamped = -kAtlasFp4Max;
    if (clamped > kAtlasFp4Max) clamped = kAtlasFp4Max;
    return atlas_bf16_round(__fmul_rn(atlas_round_to_e2m1(clamped), scale));
}

#endif
