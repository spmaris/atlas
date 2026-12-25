#ifndef ATLAS_QWEN4_COMMON_H
#define ATLAS_QWEN4_COMMON_H

#include "atlas_hip_bf16.h"
#include "atlas_hip_helpers.h"
#include "atlas_hip_launch.h"
#include "atlas_hip_math.h"
#include <hip/hip_runtime.h>
#include <cmath>
#include <limits>

// Qwen4 kernels follow the CPU reference in crates/backends/cpu/src/qwen4: every sum adds its terms
// plainly left to right from zero, each product is rounded to F32 first, and nothing is fused.
// Each translation unit includes this header after `#pragma clang fp contract(off)` semantics are
// guaranteed by the global -ffp-contract=off flag in build.rs.

constexpr uint32_t atlas_q4_threads = 256u;

// `__shfl_xor(value, Mask, 32)`, for a mask of 1, 2, 4, 8 or 16 that is constant once its loop is unrolled: a DPP move
// (row_xmask) below 16 and, across the two rows of 16 lanes, `v_permlanex16` with the identity select. Every lane of the
// wave must be active.
namespace {
__device__ __forceinline__ uint32_t lane_xor(uint32_t value, uint32_t mask) {
    switch (mask) {
#if defined(__GFX11__)
        case 1u: return __builtin_amdgcn_update_dpp(0u, value, 0x161, 0xF, 0xF, true);
        case 2u: return __builtin_amdgcn_update_dpp(0u, value, 0x162, 0xF, 0xF, true);
        case 4u: return __builtin_amdgcn_update_dpp(0u, value, 0x164, 0xF, 0xF, true);
        case 8u: return __builtin_amdgcn_update_dpp(0u, value, 0x168, 0xF, 0xF, true);
        case 16u: return __builtin_amdgcn_permlanex16(value, value, 0x76543210u, 0xFEDCBA98u, false, false);
#endif
        default: return static_cast<uint32_t>(__shfl_xor(static_cast<int>(value), static_cast<int>(mask), 32));
    }
}
__device__ __forceinline__ float lane_xor(float value, uint32_t mask) {
    return __uint_as_float(lane_xor(__float_as_uint(value), mask));
}
}  // namespace

// A weight load. In a translation unit that defines ATLAS_Q4_NT_WEIGHTS it is non-temporal (on gfx11 `slc`: stream
// policy in the GPU caches), otherwise, or with `Stream` false, a plain load.
#ifndef ATLAS_Q4_NT_WEIGHTS
#define ATLAS_Q4_NT_WEIGHTS 0
#endif
namespace {
template <bool Stream = true, class T>
__device__ __forceinline__ T weight_load(const T* p) {
#if ATLAS_Q4_NT_WEIGHTS
    if constexpr (!Stream) {
        return *p;
    } else if constexpr (sizeof(T) == 1u) {
        return __builtin_nontemporal_load(p);
    } else {
        typedef unsigned int Words __attribute__((ext_vector_type(sizeof(T) / 4u)));
        return __builtin_bit_cast(T, __builtin_nontemporal_load(reinterpret_cast<const Words*>(p)));
    }
#else
    return *p;
#endif
}
}  // namespace

// Activation rounding at a PyTorch bf16 tensor boundary, or the identity under F32 activations.
__device__ inline float atlas_q4_round(float x, uint32_t bf16) { return bf16 != 0u ? atlas_bf16_round(x) : x; }

__device__ inline float atlas_q4_sigmoid(float x) {
    return __fdiv_rn(1.0f, __fadd_rn(1.0f, atlas_exp_rounded(-x)));
}

__device__ inline float atlas_q4_silu(float x) { return __fmul_rn(x, atlas_q4_sigmoid(x)); }

// `rounded_glu` of one gate and up element.
__device__ inline float glu_value(float gate, float up, uint32_t bf16) {
    return atlas_q4_round(__fmul_rn(atlas_q4_round(atlas_q4_silu(gate), bf16), up), bf16);
}

// `rounded_gated_add` of one element with the sigmoid gate already rounded.
__device__ inline float gated_add_value(float base, float gate, float gated, uint32_t bf16) {
    return atlas_q4_round(__fadd_rn(base, atlas_q4_round(__fmul_rn(gate, gated), bf16)), bf16);
}

// Bytes per stored element of weight dtype `dtype`: 1 F32, 2 BF16, 3 int8 codes (scaled per row).
__host__ __device__ constexpr uint64_t atlas_q4_element(uint32_t dtype) {
    return dtype == 3u ? 1u : (dtype == 2u ? 2u : 4u);
}

// Element `index` of a stored tensor; `dtype` is 1 for F32, 2 for BF16 and 3 for int8 codes.
__device__ inline float atlas_q4_weight(const unsigned char* weights, uint64_t index, uint32_t dtype) {
    if (dtype == 3u) return static_cast<float>(reinterpret_cast<const int8_t*>(weights)[index]);
    if (dtype == 2u) {
        return __uint_as_float(static_cast<uint32_t>(reinterpret_cast<const uint16_t*>(weights)[index]) << 16);
    }
    return reinterpret_cast<const float*>(weights)[index];
}

// Adds one 16-byte chunk of a stored row (8 BF16 or 4 F32 weights) to `acc` in column order.
template <uint32_t Dtype>
__device__ inline float atlas_q4_chunk_dot(float acc, uint4 chunk, const float* x) {
    const uint32_t words[4] = {chunk.x, chunk.y, chunk.z, chunk.w};
    if constexpr (Dtype == 2u) {
        for (uint32_t i = 0; i < 4u; ++i) {
            acc = __fadd_rn(acc, __fmul_rn(__uint_as_float(words[i] << 16), x[2u * i]));
            acc = __fadd_rn(acc, __fmul_rn(__uint_as_float(words[i] & 0xFFFF0000u), x[2u * i + 1u]));
        }
    } else {
        for (uint32_t i = 0; i < 4u; ++i) acc = __fadd_rn(acc, __fmul_rn(__uint_as_float(words[i]), x[i]));
    }
    return acc;
}

// Adds 8 int8 codes (one 8-byte group) times x[0..8) to `acc` in column order, one fused multiply-add per code
// (a single rounding of `acc + code * x`; the CPU references use `f32::mul_add` in the same order).
__device__ inline float atlas_q4_i8_dot8(float acc, uint2 codes, const float* x) {
    const uint32_t words[2] = {codes.x, codes.y};
#pragma unroll
    for (uint32_t i = 0; i < 2u; ++i) {
#pragma unroll
        for (uint32_t b = 0; b < 4u; ++b) {
            const float q = static_cast<float>(static_cast<int32_t>(words[i] << (24u - 8u * b)) >> 24);
            acc = __fmaf_rn(q, x[4u * i + b], acc);
        }
    }
    return acc;
}

// Plain left-to-right dot product of one stored row with `x`, by the calling thread alone. With
// `vector` the row is 16-byte aligned and a whole number of chunks, read through a ring of `Window`
// chunks: each chunk's slot is refilled `Window` chunks ahead right after it is added, which keeps
// the reads in flight without reordering the sum.
template <uint32_t Dtype, uint32_t Window>
__device__ inline float atlas_q4_row_dot(const unsigned char* row, uint64_t columns, const float* x, bool vector) {
    float acc = 0.0f;
    if (!vector) {
        for (uint64_t c = 0; c < columns; ++c) acc = __fadd_rn(acc, __fmul_rn(atlas_q4_weight(row, c, Dtype), x[c]));
        return acc;
    }
    constexpr uint32_t per = Dtype == 2u ? 8u : 4u;
    const uint4* chunks = reinterpret_cast<const uint4*>(row);
    const uint64_t count = columns / per;
    uint64_t chunk = 0;
    if (count >= Window) {
        uint4 ring[Window];
        float xs[Window][per];
#pragma unroll
        for (uint32_t w = 0; w < Window; ++w) {
            ring[w] = chunks[w];
#pragma unroll
            for (uint32_t i = 0; i < per; ++i) xs[w][i] = x[w * per + i];
        }
        for (; chunk + 2u * Window <= count; chunk += Window) {
#pragma unroll
            for (uint32_t w = 0; w < Window; ++w) {
                acc = atlas_q4_chunk_dot<Dtype>(acc, ring[w], xs[w]);
                ring[w] = chunks[chunk + Window + w];
#pragma unroll
                for (uint32_t i = 0; i < per; ++i) xs[w][i] = x[(chunk + Window + w) * per + i];
            }
        }
#pragma unroll
        for (uint32_t w = 0; w < Window; ++w) acc = atlas_q4_chunk_dot<Dtype>(acc, ring[w], xs[w]);
        chunk += Window;
    }
    for (; chunk < count; ++chunk) acc = atlas_q4_chunk_dot<Dtype>(acc, chunks[chunk], x + chunk * per);
    return acc;
}

// Whether rows of `columns` elements starting at `p` can be read as aligned 16-byte chunks.
inline bool atlas_q4_vector_rows(const void* p, uint64_t columns, uint64_t element) {
    return reinterpret_cast<uintptr_t>(p) % 16u == 0u && (columns * element) % 16u == 0u;
}

inline bool atlas_q4_valid_span(const void* p, uint64_t offset, uint64_t count, uint64_t element) {
    const uint64_t max = static_cast<uint64_t>(std::numeric_limits<size_t>::max());
    return p != nullptr && count != 0u && offset <= max && count <= (max - offset) / element;
}

inline uint32_t atlas_q4_grid(uint64_t items, uint32_t threads) {
    const uint64_t blocks = atlas_ceil_div(items, threads);
    return static_cast<uint32_t>(blocks < atlas_max_grid ? blocks : atlas_max_grid);
}

// Int8 weights (dtype 3) need `rows` F32 row scales; other dtypes take none.
inline bool atlas_q4_valid_scales(uint32_t dtype, const void* scales, uint64_t offset, uint64_t rows) {
    return dtype == 3u ? atlas_q4_valid_span(scales, offset, rows, 4u) : scales == nullptr;
}

inline int32_t atlas_q4_invalid() { return static_cast<int32_t>(hipErrorInvalidValue); }

#endif
