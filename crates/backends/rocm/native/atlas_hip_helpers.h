#ifndef ATLAS_HIP_HELPERS_H
#define ATLAS_HIP_HELPERS_H

#include <hip/hip_runtime.h>
#include <cmath>
#include <stdint.h>

constexpr uint64_t atlas_max_grid = 65535u;

inline uint64_t atlas_ceil_div(uint64_t numerator, uint64_t denominator) {
    return numerator / denominator + (numerator % denominator != 0u ? 1u : 0u);
}

inline bool atlas_positive_finite(float value) { return std::isfinite(value) && value > 0.0f; }

inline const unsigned char* atlas_bytes_at(const void* p, uint64_t offset) {
    return static_cast<const unsigned char*>(p) + offset;
}
inline const float* atlas_input_at(const void* p, uint64_t offset) {
    return reinterpret_cast<const float*>(static_cast<const unsigned char*>(p) + offset);
}
inline float* atlas_output_at(void* p, uint64_t offset) {
    return reinterpret_cast<float*>(static_cast<unsigned char*>(p) + offset);
}
inline float* atlas_float_at(void* p, uint64_t offset) { return atlas_output_at(p, offset); }
inline const float* atlas_float_at(const void* p, uint64_t offset) { return atlas_input_at(p, offset); }

__device__ inline float atlas_decode_e4m3(unsigned code) {
    if ((code & 0x7fu) == 0x7fu) return __uint_as_float(0x7fc00000u);
    const unsigned exponent = (code >> 3u) & 15u;
    const unsigned mantissa = code & 7u;
    const unsigned sign = (code & 0x80u) << 24u;
    if (exponent == 0u) {
        // mantissa/8 * 2^-6; 2^-9 is the f32 pattern 0x3b000000. Exact.
        const float magnitude = __fmul_rn(static_cast<float>(mantissa), __uint_as_float(0x3b000000u));
        return __uint_as_float(__float_as_uint(magnitude) | sign);
    }
    return __uint_as_float(sign | ((exponent + 120u) << 23u) | (mantissa << 20u));
}

#endif
