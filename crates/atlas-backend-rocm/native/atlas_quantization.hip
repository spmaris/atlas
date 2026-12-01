#include "atlas_hip_bf16.h"
#include "atlas_hip_bridge.h"
#include <hip/hip_runtime.h>
#include <limits>

// Upstream QAT activation numerics: per-block FP8 (E4M3) quantization with a
// power-of-two UE8M0 scale, the quantize-dequantize used for the KV non-RoPE
// features, and BF16 round-to-nearest-even. Every operation is either integer
// arithmetic or a single correctly rounded F32 operation (no contraction), so
// the results are bit-identical to the CPU reference. NaN-ignoring maxima use
// fmaxf, as `f32::max` does.
#pragma clang fp contract(off)

namespace {
constexpr float kFp8Max = 448.0f;
constexpr float kAmaxFloor = 1e-4f;
// 1 / 448 rounded to f32 (0x3b124925), the constant the quantization kernel multiplies by.
constexpr uint32_t kFp8MaxInvBits = 0x3b124925u;

__device__ float decode_e4m3(unsigned code) {
    if ((code & 0x7fu) == 0x7fu) return __uint_as_float(0x7fc00000u);
    const unsigned exponent = (code >> 3u) & 15u;
    const unsigned mantissa = code & 7u;
    const unsigned sign = (code & 0x80u) << 24u;
    if (exponent == 0u) {
        const float magnitude = __fmul_rn(static_cast<float>(mantissa), __uint_as_float(0x3b000000u));
        return __uint_as_float(__float_as_uint(magnitude) | sign);
    }
    return __uint_as_float(sign | ((exponent + 120u) << 23u) | (mantissa << 20u));
}

// Round-to-nearest-even with saturation to +-448; NaN is 0x7f; the sign is kept.
__device__ unsigned encode_e4m3(float x) {
    if (x != x) return 0x7fu;
    const unsigned sign = (__float_as_uint(x) >> 31u) != 0u ? 0x80u : 0x00u;
    const float magnitude = fabsf(x);
    if (magnitude >= kFp8Max) return 0x7eu | sign;
    if (magnitude < 0.015625f) {
        // Subnormals are multiples of 2^-9: scale exactly by 2^9, round to nearest, ties to even.
        const float scaled = __fmul_rn(magnitude, 512.0f);
        unsigned code = static_cast<unsigned>(scaled);
        const float remainder = __fsub_rn(scaled, static_cast<float>(code));
        if (remainder > 0.5f || (remainder == 0.5f && (code & 1u) != 0u)) code += 1u;
        return code | sign;
    }
    const uint32_t bits = __float_as_uint(magnitude);
    int exponent = static_cast<int>((bits >> 23u) & 0xffu) - 127;
    const uint32_t mantissa = bits & 0x007fffffu;
    uint32_t top = mantissa >> 20u;
    const uint32_t rest = mantissa & 0x000fffffu;
    if (rest > 0x00080000u || (rest == 0x00080000u && (top & 1u) != 0u)) {
        top += 1u;
        if (top == 8u) {
            top = 0u;
            exponent += 1;
        }
    }
    unsigned code = (static_cast<unsigned>(exponent + 7) << 3u) | top;
    if (code > 0x7eu) code = 0x7eu;
    return code | sign;
}

// The smallest power of two not below amax / 448, from the IEEE exponent bits.
__device__ float fast_round_scale(float amax) {
    const float scaled = __fmul_rn(amax, __uint_as_float(kFp8MaxInvBits));
    const uint32_t bits = __float_as_uint(scaled);
    const int exponent = static_cast<int>((bits >> 23u) & 0xffu);
    const uint32_t mantissa = bits & 0x007fffffu;
    const int log2_ceil = exponent - 127 + (mantissa != 0u ? 1 : 0);
    return __uint_as_float(static_cast<uint32_t>(log2_ceil + 127) << 23u);
}

__device__ float block_scale(const float* x, uint64_t block) {
    float amax = 0.0f;
    for (uint64_t i = 0; i < block; ++i) amax = fmaxf(amax, fabsf(x[i]));
    return fast_round_scale(fmaxf(amax, kAmaxFloor));
}

// (x / scale) clamped to +-448, encoded and decoded again (NaN passes through the clamp).
__device__ float quantise(float x, float scale) {
    float v = __fdiv_rn(x, scale);
    if (v < -kFp8Max) {
        v = -kFp8Max;
    } else if (v > kFp8Max) {
        v = kFp8Max;
    }
    return decode_e4m3(encode_e4m3(v));
}

__global__ void activation_quant(const float* x, uint64_t elements, uint64_t block, float* y) {
    const uint64_t index = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t blocks = elements / block;
    if (index >= blocks) return;
    const float* source = x + index * block;
    const float scale = block_scale(source, block);
    y[elements + index] = scale;
    for (uint64_t i = 0; i < block; ++i) y[index * block + i] = quantise(source[i], scale);
}

__global__ void kv_fake_quant(float* x, uint64_t elements, uint64_t block) {
    const uint64_t index = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= elements / block) return;
    float* span = x + index * block;
    const float scale = block_scale(span, block);
    for (uint64_t i = 0; i < block; ++i) {
        span[i] = atlas_bf16_round(__fmul_rn(quantise(span[i], scale), scale));
    }
}

__global__ void bf16_round(float* x, uint64_t elements) {
    const uint64_t index = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index < elements) x[index] = atlas_bf16_round(x[index]);
}

bool valid_span(const void* p, uint64_t offset, uint64_t count) {
    const uint64_t max = static_cast<uint64_t>(std::numeric_limits<size_t>::max());
    return p != nullptr && count != 0u && offset <= max && count <= (max - offset) / 4u;
}
bool valid_blocks(uint64_t elements, uint64_t block) {
    return elements != 0u && block != 0u && elements % block == 0u;
}
bool grid_of(uint64_t items, uint32_t threads, uint32_t* grid) {
    const uint64_t blocks = items / threads + (items % threads != 0u);
    if (blocks > UINT32_MAX) return false;
    *grid = static_cast<uint32_t>(blocks);
    return true;
}
float* float_at(void* p, uint64_t offset) {
    return reinterpret_cast<float*>(static_cast<unsigned char*>(p) + offset);
}
}  // namespace

extern "C" int32_t atlas_hip_activation_quant_v1(const void* input, uint64_t input_offset, uint64_t elements,
                                                 uint64_t block, void* output, uint64_t output_offset) {
    if (!valid_blocks(elements, block) || elements > UINT64_MAX / 2u) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    if (!valid_span(input, input_offset, elements) ||
        !valid_span(output, output_offset, elements + elements / block)) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    constexpr uint32_t threads = 64u;
    uint32_t grid = 0u;
    if (!grid_of(elements / block, threads, &grid)) return static_cast<int32_t>(hipErrorInvalidConfiguration);
    hipLaunchKernelGGL(activation_quant, dim3(grid), dim3(threads), 0, nullptr,
                       reinterpret_cast<const float*>(static_cast<const unsigned char*>(input) + input_offset),
                       elements, block, float_at(output, output_offset));
    return static_cast<int32_t>(hipGetLastError());
}

extern "C" int32_t atlas_hip_kv_fake_quant_v1(void* span, uint64_t offset, uint64_t elements, uint64_t block) {
    if (!valid_blocks(elements, block) || !valid_span(span, offset, elements)) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    constexpr uint32_t threads = 64u;
    uint32_t grid = 0u;
    if (!grid_of(elements / block, threads, &grid)) return static_cast<int32_t>(hipErrorInvalidConfiguration);
    hipLaunchKernelGGL(kv_fake_quant, dim3(grid), dim3(threads), 0, nullptr, float_at(span, offset), elements,
                       block);
    return static_cast<int32_t>(hipGetLastError());
}

extern "C" int32_t atlas_hip_bf16_round_v1(void* span, uint64_t offset, uint64_t elements) {
    if (!valid_span(span, offset, elements)) return static_cast<int32_t>(hipErrorInvalidValue);
    constexpr uint32_t threads = 256u;
    uint32_t grid = 0u;
    if (!grid_of(elements, threads, &grid)) return static_cast<int32_t>(hipErrorInvalidConfiguration);
    hipLaunchKernelGGL(bf16_round, dim3(grid), dim3(threads), 0, nullptr, float_at(span, offset), elements);
    return static_cast<int32_t>(hipGetLastError());
}
