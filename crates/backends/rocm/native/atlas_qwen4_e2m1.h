#ifndef ATLAS_QWEN4_E2M1_H
#define ATLAS_QWEN4_E2M1_H

#include "atlas_qwen4_common.h"

#pragma clang fp contract(off)

namespace {

// 4-bit expert product, the same definition as crates/backends/cpu/src/qwen4/e2m1.rs: per output row
// and 16-column block b, p is the left-to-right sum of E2M1[code] * x, s_eff = E4M3[scale] * tensor
// scale, lane b % 8 adds s_eff * p in increasing b, and the row is ((a0+a1)+(a2+a3))+((a4+a5)+(a6+a7)).
// Eight threads cooperate on one output row: thread t owns accumulator lane t and the tree is finished
// with xor shuffles over the row's eight threads (see e2m1_row_sum).
constexpr uint32_t kBlock = 16u;
constexpr uint32_t kLanes = 8u;
constexpr uint32_t kThreads = 128u;

// E4M3 FN: bias 7, exponent 0 is subnormal, 0x7F / 0xFF are NaN. Every finite value is exact in F32.
// All three cases are computed and selected, so there is no divergent branch.
__device__ inline float e4m3_value(uint32_t byte) {
    const uint32_t exponent = (byte >> 3) & 15u;
    const uint32_t mantissa = byte & 7u;
    const float subnormal = __fmul_rn(static_cast<float>(mantissa), __uint_as_float((127u - 9u) << 23));
    const float normal =
        __fmul_rn(static_cast<float>(8u + mantissa), __uint_as_float((127u + exponent - 10u) << 23));
    float magnitude = exponent == 0u ? subnormal : normal;
    magnitude = (exponent == 15u && mantissa == 7u) ? __uint_as_float(0x7FC00000u) : magnitude;
    return (byte & 0x80u) != 0u ? -magnitude : magnitude;
}

// Exact E2M1 value of a nibble: {0, 0.5, 1, 1.5, 2, 3, 4, 6} with the sign in bit 3. Magnitudes 2..7 are
// the F32 bit pattern (m << 22) + 0x3F000000 (exponent and mantissa bits, no denormal), magnitudes 0 and
// 1 are 0 and 0x3F000000. Written as mask arithmetic so it compiles without per-element branches.
__device__ inline float e2m1_value(uint32_t nibble) {
    const uint32_t magnitude = nibble & 7u;
    const uint32_t wide = 0u - static_cast<uint32_t>(magnitude >= 2u);
    const uint32_t bits = (((magnitude << 22) + 0x3F000000u) & wide) | ((magnitude * 0x3F000000u) & ~wide);
    return __uint_as_float(bits | ((nibble & 8u) << 28));
}

// Sum of E2M1[code] * x over one 16-column block, added left to right from +0 (low nibble first).
__device__ inline float block_product(uint2 codes, const float (&x)[kBlock]) {
    const uint32_t words[2] = {codes.x, codes.y};
    float p = 0.0f;
#pragma unroll
    for (uint32_t w = 0; w < 2u; ++w) {
#pragma unroll
        for (uint32_t byte = 0; byte < 4u; ++byte) {
            const uint32_t pair = (words[w] >> (8u * byte)) & 0xFFu;
            const uint32_t k = 8u * w + 2u * byte;
            p = __fadd_rn(p, __fmul_rn(e2m1_value(pair & 15u), x[k]));
            p = __fadd_rn(p, __fmul_rn(e2m1_value(pair >> 4), x[k + 1u]));
        }
    }
    return p;
}

// The eight E2M1 values of one code word as exact F32, in element order (nibble i is element i). The
// magnitude picks the high byte of the exact F16 {0, .5, 1, 1.5, 2, 3, 4, 6} (every low byte is zero)
// out of an eight-byte table, the sign is or-ed into bit 7, and v_cvt_f32_f16 widens it: the same
// floats as e2m1_value, at a quarter of its instructions.
__device__ inline float f16_pair_low(uint32_t pair) { return static_cast<float>(__builtin_bit_cast(_Float16, static_cast<uint16_t>(pair))); }
__device__ inline float f16_pair_high(uint32_t pair) { return static_cast<float>(__builtin_bit_cast(_Float16, static_cast<uint16_t>(pair >> 16))); }

__device__ inline void e2m1_word_values(uint32_t word, float (&out)[8]) {
    const uint32_t even = __builtin_amdgcn_perm(0x46444240u, 0x3E3C3800u, word & 0x07070707u) | ((word << 4) & 0x80808080u);
    const uint32_t odd = __builtin_amdgcn_perm(0x46444240u, 0x3E3C3800u, (word >> 4) & 0x07070707u) | (word & 0x80808080u);
    const uint32_t even_low = __builtin_amdgcn_perm(even, 0u, 0x05000400u);
    const uint32_t even_high = __builtin_amdgcn_perm(even, 0u, 0x07000600u);
    const uint32_t odd_low = __builtin_amdgcn_perm(odd, 0u, 0x05000400u);
    const uint32_t odd_high = __builtin_amdgcn_perm(odd, 0u, 0x07000600u);
    out[0] = f16_pair_low(even_low);
    out[2] = f16_pair_high(even_low);
    out[4] = f16_pair_low(even_high);
    out[6] = f16_pair_high(even_high);
    out[1] = f16_pair_low(odd_low);
    out[3] = f16_pair_high(odd_low);
    out[5] = f16_pair_low(odd_high);
    out[7] = f16_pair_high(odd_high);
}

// block_product over a block whose 16 inputs sit in `x` (16-byte aligned shared memory).
__device__ inline float block_product_shared(uint2 codes, const float* x) {
    const uint32_t words[2] = {codes.x, codes.y};
    float p = 0.0f;
#pragma unroll
    for (uint32_t w = 0; w < 2u; ++w) {
        float e[8];
        e2m1_word_values(words[w], e);
        const float4 lo = reinterpret_cast<const float4*>(x)[2u * w];
        const float4 hi = reinterpret_cast<const float4*>(x)[2u * w + 1u];
        const float xs[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
#pragma unroll
        for (uint32_t k = 0; k < 8u; ++k) p = __fadd_rn(p, __fmul_rn(e[k], xs[k]));
    }
    return p;
}

__device__ inline uint2 load_block_bytes(const unsigned char* p) {
    uint32_t w[2] = {0u, 0u};
#pragma unroll
    for (uint32_t i = 0; i < 8u; ++i) w[i / 4u] |= static_cast<uint32_t>(p[i]) << (8u * (i % 4u));
    return make_uint2(w[0], w[1]);
}


// The lane accumulator of the calling thread for one output row: blocks b with b % 8 == lane in
// increasing b. `vector_codes` means the row's code bytes are 8-byte aligned (one load per block),
// `vector_input` that `input` is 16-byte aligned. Never fused.
__device__ inline float e2m1_lane_partial(const float* __restrict__ input, const unsigned char* __restrict__ row_codes,
                                          const unsigned char* __restrict__ row_scales, float ts, uint64_t blocks,
                                          uint32_t lane, bool vector_codes, bool vector_input) {
    float acc = 0.0f;
    for (uint64_t b = lane; b < blocks; b += kLanes) {
        const uint32_t scale = row_scales[b];
        const uint2 code = vector_codes ? *reinterpret_cast<const uint2*>(row_codes + b * 8u)
                                        : load_block_bytes(row_codes + b * 8u);
        float x[kBlock];
        if (vector_input) {
#pragma unroll
            for (uint32_t q = 0; q < kBlock / 4u; ++q) {
                const float4 v = reinterpret_cast<const float4*>(input + b * kBlock)[q];
                x[4u * q] = v.x;
                x[4u * q + 1u] = v.y;
                x[4u * q + 2u] = v.z;
                x[4u * q + 3u] = v.w;
            }
        } else {
#pragma unroll
            for (uint32_t k = 0; k < kBlock; ++k) x[k] = input[b * kBlock + k];
        }
        const float s_eff = __fmul_rn(e4m3_value(scale), ts);
        acc = __fadd_rn(acc, __fmul_rn(s_eff, block_product(code, x)));
    }
    return acc;
}

// Finishes the tree over the eight threads of a row; every thread of the row must call it, including
// those of a tail row past the last one. All eight threads end holding the identical row sum.
__device__ inline float e2m1_row_sum(float acc) {
    for (uint32_t mask = 1u; mask < kLanes; mask <<= 1) acc = __fadd_rn(acc, __shfl_xor(acc, mask, kLanes));
    return acc;
}

}  // namespace

#endif
