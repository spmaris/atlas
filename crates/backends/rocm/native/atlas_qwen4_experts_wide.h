#ifndef ATLAS_QWEN4_EXPERTS_WIDE_H
#define ATLAS_QWEN4_EXPERTS_WIDE_H

#include "atlas_qwen4_e2m1.h"

#pragma clang fp contract(off)

namespace {

// Wide read path of the same two products, used when every code row is 16-byte aligned and a row holds
// 128 * Bpt columns. Eight threads own one matrix row and thread c reads the Bpt blocks
// [c * Bpt, (c + 1) * Bpt) as contiguous 16-byte loads, so the arithmetic is the definition's: each
// block product p is the left-to-right sum, v = s_eff * p goes to shared memory, and lane l then adds
// v[l], v[l + 8], ... in increasing order from +0 before the shuffle tree. Only the thread that holds
// each value changed, not any operation or its order.
constexpr uint32_t kWideThreads = 256u;
constexpr uint32_t kWideRows = 4u;   // down rows per wave pass: a wave holds four rows of eight threads
constexpr uint32_t kWidePasses = 4u;  // wave passes per down block: 16 rows

template <uint32_t Bpt>
struct WideShape {
    static constexpr uint32_t blocks = 8u * Bpt;      // blocks of one row
    static constexpr uint32_t segment = 16u * Bpt;    // columns read by one thread
    static constexpr uint32_t input_stride = segment + 4u;  // padded: eight segments hit distinct banks
    static constexpr uint32_t sum_stride = blocks + 8u;     // padded: four rows hit distinct banks
};

// Copies `count` floats of `src` into `dst`, leaving four floats of padding after every segment.
template <uint32_t Bpt>
__device__ inline void stage_input(float* dst, const float* src, uint32_t count, uint32_t first, uint32_t step,
                                   bool vector_input) {
    for (uint32_t q = first; q < count / 4u; q += step) {
        const uint32_t f = 4u * q;
        const float4 v = vector_input ? reinterpret_cast<const float4*>(src)[q]
                                      : make_float4(src[f], src[f + 1u], src[f + 2u], src[f + 3u]);
        *reinterpret_cast<float4*>(dst + f + 4u * (f / WideShape<Bpt>::segment)) = v;
    }
}

// One thread's share of one row: the Bpt block products scaled by s_eff, into `sums`.
template <uint32_t Bpt>
__device__ inline void row_block_sums(const uint4 (&code)[Bpt / 2u], const uint32_t (&scale)[Bpt / 4u], float ts,
                                      const float* input, float* sums) {
#pragma unroll
    for (uint32_t j = 0; j < Bpt; ++j) {
        const uint4 chunk = code[j / 2u];
        const uint2 words = (j & 1u) != 0u ? make_uint2(chunk.z, chunk.w) : make_uint2(chunk.x, chunk.y);
        const float p = block_product_shared(words, input + 16u * j);
        const float s_eff = __fmul_rn(e4m3_value((scale[j / 4u] >> (8u * (j % 4u))) & 0xFFu), ts);
        sums[j] = __fmul_rn(s_eff, p);
    }
}

// The Bpt scale bytes of a thread, as words when the row's scales are 4-byte aligned.
template <uint32_t Bpt>
__device__ inline void load_scales(const unsigned char* p, bool words, uint32_t (&scale)[Bpt / 4u]) {
#pragma unroll
    for (uint32_t q = 0; q < Bpt / 4u; ++q) {
        if (words) {
            scale[q] = reinterpret_cast<const uint32_t*>(p)[q];
        } else {
            scale[q] = static_cast<uint32_t>(p[4u * q]) | (static_cast<uint32_t>(p[4u * q + 1u]) << 8) |
                       (static_cast<uint32_t>(p[4u * q + 2u]) << 16) | (static_cast<uint32_t>(p[4u * q + 3u]) << 24);
        }
    }
}

// Lane `c` of a row: v[c], v[c + 8], ... added in order from +0, then the tree over the eight threads.
template <uint32_t Bpt>
__device__ inline float lane_row_sum(const float* sums, uint32_t c) {
    float acc = 0.0f;
#pragma unroll
    for (uint32_t k = 0; k < Bpt; ++k) acc = __fadd_rn(acc, sums[c + 8u * k]);
    return e2m1_row_sum(acc);
}
// Block (blockIdx.x, expert) of the gate-up launch: 256 threads = 16 (gate, up) row pairs of one expert,
// `activation` already pointing at that expert's slice. `shared` is the dynamic shared memory.
template <uint32_t Bpt>
__device__ inline void gate_up_wide_body(float* shared, const float* input, const unsigned char* gate_up_codes,
                                         const unsigned char* gate_up_scales, const float* tensor_scale,
                                         uint64_t hidden, uint64_t intermediate, uint32_t bf16, uint32_t scale_words,
                                         uint32_t vector_input, float* activation) {
    float* staged = shared;
    float* sums = shared + 8u * WideShape<Bpt>::input_stride;
    const uint32_t c = threadIdx.x & 7u;
    const uint32_t slot = threadIdx.x >> 3;  // row slot: even gate, odd up
    const bool up = (slot & 1u) != 0u;
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * (kWideThreads / 16u) + (slot >> 1);
    const bool row_ok = i < intermediate;
    const uint64_t row = (row_ok ? i : 0u) + (up ? intermediate : 0u);
    const unsigned char* codes = gate_up_codes + row * (hidden / 2u) + c * (8u * Bpt);
    uint4 code[Bpt / 2u];
#pragma unroll
    for (uint32_t q = 0; q < Bpt / 2u; ++q) code[q] = reinterpret_cast<const uint4*>(codes)[q];
    uint32_t scale[Bpt / 4u];
    load_scales<Bpt>(gate_up_scales + row * WideShape<Bpt>::blocks + c * Bpt, scale_words != 0u, scale);
    const float ts = tensor_scale[0];
    stage_input<Bpt>(staged, input, static_cast<uint32_t>(hidden), threadIdx.x, kWideThreads, vector_input != 0u);
    __syncthreads();
    float* row_sums = sums + slot * WideShape<Bpt>::sum_stride;
    row_block_sums<Bpt>(code, scale, ts, staged + c * WideShape<Bpt>::input_stride, row_sums + c * Bpt);
    __syncthreads();
    const float value = atlas_q4_round(lane_row_sum<Bpt>(row_sums, c), bf16);
    const float up_value = __shfl_down(value, 8, 32);
    if (!up && c == 0u && row_ok) {
        activation[i] = atlas_q4_round(__fmul_rn(atlas_q4_round(atlas_q4_silu(value), bf16), up_value), bf16);
    }
}

// Block blockIdx.x of the down launch, one wave per expert: the wave's expert has the given pointers and
// router weight, `activation` is the first expert's slice and `output` the token's row.
template <uint32_t Bpt>
__device__ inline void down_wide_body(float* shared, const float* activation, const unsigned char* codes,
                                      const unsigned char* scales, const float* tensor_scale, float weight,
                                      uint32_t experts, uint64_t hidden, uint64_t intermediate, uint32_t bf16,
                                      uint32_t scale_words, uint32_t vector_input, float* output) {
    constexpr uint32_t rows = kWideRows * kWidePasses;
    constexpr uint32_t input_floats = 8u * WideShape<Bpt>::input_stride;
    constexpr uint32_t sums_floats = rows * WideShape<Bpt>::sum_stride;
    const uint32_t expert = __builtin_amdgcn_readfirstlane(threadIdx.x / 32u);
    float* staged = shared + expert * input_floats;
    float* sums = shared + experts * input_floats + expert * sums_floats;
    float* contribution = shared + experts * (input_floats + sums_floats);
    const uint32_t lane = threadIdx.x % 32u;
    const uint32_t c = lane & 7u;
    const uint32_t slot = lane >> 3;
    uint4 code[kWidePasses][Bpt / 2u];
    uint32_t scale[kWidePasses][Bpt / 4u];
#pragma unroll
    for (uint32_t pass = 0; pass < kWidePasses; ++pass) {
        const uint64_t i = static_cast<uint64_t>(blockIdx.x) * rows + pass * kWideRows + slot;
        const uint64_t row = i < hidden ? i : 0u;
#pragma unroll
        for (uint32_t q = 0; q < Bpt / 2u; ++q) {
            code[pass][q] = reinterpret_cast<const uint4*>(codes + row * (intermediate / 2u) + c * (8u * Bpt))[q];
        }
        load_scales<Bpt>(scales + row * WideShape<Bpt>::blocks + c * Bpt, scale_words != 0u, scale[pass]);
    }
    const float ts = tensor_scale[0];
    stage_input<Bpt>(staged, activation + static_cast<uint64_t>(expert) * intermediate,
                     static_cast<uint32_t>(intermediate), lane, 32u, vector_input != 0u);
    __syncthreads();
#pragma unroll
    for (uint32_t pass = 0; pass < kWidePasses; ++pass) {
        row_block_sums<Bpt>(code[pass], scale[pass], ts, staged + c * WideShape<Bpt>::input_stride,
                            sums + (pass * kWideRows + slot) * WideShape<Bpt>::sum_stride + c * Bpt);
    }
    __syncthreads();
#pragma unroll
    for (uint32_t pass = 0; pass < kWidePasses; ++pass) {
        const uint32_t local = pass * kWideRows + slot;
        const float row_value = lane_row_sum<Bpt>(sums + local * WideShape<Bpt>::sum_stride, c);
        if (c == 0u) {
            const float contributed = atlas_q4_round(row_value, bf16);
            contribution[expert * rows + local] = atlas_q4_round(__fmul_rn(contributed, weight), bf16);
        }
    }
    __syncthreads();
    if (threadIdx.x < rows) {
        float accumulator = 0.0f;
        for (uint32_t e = 0; e < experts; ++e) {
            accumulator = atlas_q4_round(__fadd_rn(accumulator, contribution[e * rows + threadIdx.x]), bf16);
        }
        const uint64_t i = static_cast<uint64_t>(blockIdx.x) * rows + threadIdx.x;
        if (i < hidden) output[i] = accumulator;
    }
}
}  // namespace

#endif
