#ifndef ATLAS_HIP_BF16_H
#define ATLAS_HIP_BF16_H

#include <hip/hip_runtime.h>
#include <stdint.h>

// Round-to-nearest-even F32 to BF16 and back: integer arithmetic only, the
// same bit algorithm as the CPU reference. NaN stays a quiet NaN (payload high
// bits kept), overflow rounds to infinity, signed zero and infinities survive.
__device__ inline float atlas_bf16_round(float x) {
    const uint32_t bits = __float_as_uint(x);
    if (x != x) return __uint_as_float(((bits >> 16) | 0x0040u) << 16);
    const uint32_t lsb = (bits >> 16) & 1u;
    return __uint_as_float(((bits + 0x7FFFu + lsb) >> 16) << 16);
}

#endif
