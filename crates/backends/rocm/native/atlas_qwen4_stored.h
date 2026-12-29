#ifndef ATLAS_QWEN4_STORED_H
#define ATLAS_QWEN4_STORED_H

#include "atlas_qwen4_common.h"

// Stored rows of the attention state (cached keys, values and pooled indexer keys). An element is a float, or under
// BF16 rounding a uint16_t holding the upper half of the float's bits. Only loads and stores depend on it.

// Fault code: a value with a low half was given to a 2-byte row.
constexpr uint32_t kStoredFaultInexact = 6u;

__device__ __forceinline__ float atlas_q4_load(const float* p) { return *p; }
__device__ __forceinline__ float atlas_q4_load(const uint16_t* p) {
    return __uint_as_float(static_cast<uint32_t>(*p) << 16);
}

// Four consecutive elements with one load; `p` is aligned to four elements where the caller checks it.
__device__ __forceinline__ float4 atlas_q4_load4(const float* p) { return *reinterpret_cast<const float4*>(p); }
__device__ __forceinline__ float4 atlas_q4_load4(const uint16_t* p) {
    const uint2 words = *reinterpret_cast<const uint2*>(p);
    return make_float4(__uint_as_float(words.x << 16), __uint_as_float(words.x & 0xFFFF0000u),
                       __uint_as_float(words.y << 16), __uint_as_float(words.y & 0xFFFF0000u));
}

// Stores a value that is exact in the element type, as every value these kernels round is.
__device__ __forceinline__ void atlas_q4_store(float* p, float value) { *p = value; }
__device__ __forceinline__ void atlas_q4_store(uint16_t* p, float value) {
    *p = static_cast<uint16_t>(__float_as_uint(value) >> 16);
}

// Stores a value the caller projected. These kernels do not round it, so a 2-byte row raises the fault word when
// storing would lose bits.
__device__ __forceinline__ void atlas_q4_store_exact(float* p, float value, uint32_t*) { *p = value; }
__device__ __forceinline__ void atlas_q4_store_exact(uint16_t* p, float value, uint32_t* fault) {
    if ((__float_as_uint(value) & 0xFFFFu) != 0u) atlas_flow_raise(fault, kStoredFaultInexact);
    atlas_q4_store(p, value);
}

// Bytes of one stored element.
inline uint64_t atlas_q4_stored_bytes(uint32_t bf16_rounding) { return bf16_rounding != 0u ? 2u : 4u; }

// Calls `launch` with a value of the element type stored rows have under `bf16_rounding`.
template <class Launch>
inline int32_t atlas_q4_with_stored(uint32_t bf16_rounding, Launch&& launch) {
    return bf16_rounding != 0u ? launch(uint16_t{}) : launch(float{});
}

#endif
