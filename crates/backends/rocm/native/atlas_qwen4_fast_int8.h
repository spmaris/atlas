// The int8 form shared by the fast (inexact) kernels: inputs rounded to int8 with one scale per 32 columns, stored
// as 16-byte pieces of 16 inputs side by side for WMMA.
#ifndef ATLAS_QWEN4_FAST_INT8_H
#define ATLAS_QWEN4_FAST_INT8_H

#include <hip/hip_runtime.h>
#include <cfloat>
#include <cstring>

constexpr uint32_t kFastBlock = 32u;  // columns per input scale

typedef int FastPiece __attribute__((ext_vector_type(4)));  // 16 int8 codes
typedef int FastAcc __attribute__((ext_vector_type(8)));

// Quantises the 32 values at `p`: the codes go to `o[0]` and `o[16]` (the input's two pieces of this block) and the
// block's scale to `*scale`.
__device__ __forceinline__ void atlas_fast_quantise_block(const float4* p, FastPiece* o, float* scale) {
    float4 v[8];
    float a = 0.0f, zero = 0.0f;
#pragma unroll
    for (uint32_t i = 0; i < 8u; ++i) {
        v[i] = p[i];
        a = fmaxf(a, fmaxf(fmaxf(fabsf(v[i].x), fabsf(v[i].y)), fmaxf(fabsf(v[i].z), fabsf(v[i].w))));
        // NaN exactly when a value is NaN or infinite; `fmaxf` above drops NaN.
        zero += v[i].x * 0.0f + v[i].y * 0.0f + v[i].z * 0.0f + v[i].w * 0.0f;
    }
    const float id = a > 0.0f ? fminf(127.0f / a, FLT_MAX) : 0.0f;
    auto code = [&](float x) { return static_cast<int>(fminf(fmaxf(__builtin_rintf(x * id), -127.0f), 127.0f)) & 255; };
    int w[8];
#pragma unroll
    for (uint32_t i = 0; i < 8u; ++i) {
        w[i] = code(v[i].x) | code(v[i].y) << 8 | code(v[i].z) << 16 | code(v[i].w) << 24;
    }
    o[0] = FastPiece{w[0], w[1], w[2], w[3]};
    o[16] = FastPiece{w[4], w[5], w[6], w[7]};
    // A NaN scale carries a non-finite input into every output of its row.
    *scale = zero == zero ? a / 127.0f : __builtin_nanf("");
}

// WMMA in wave32 as used by these kernels exists on gfx11; offload builds for other devices keep an empty multiply.
inline bool atlas_fast_wmma_device() {
    int device = 0;
    hipDeviceProp_t properties = {};
    return hipGetDevice(&device) == hipSuccess && hipGetDeviceProperties(&properties, device) == hipSuccess &&
           std::strncmp(properties.gcnArchName, "gfx11", 5u) == 0;
}

#endif
