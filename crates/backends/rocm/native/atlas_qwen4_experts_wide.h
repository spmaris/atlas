#ifndef ATLAS_QWEN4_EXPERTS_WIDE_H
#define ATLAS_QWEN4_EXPERTS_WIDE_H

#include "atlas_qwen4_e2m1.h"

#pragma clang fp contract(off)

namespace {

// Wide read path of the same two products, used when every code row is 16-byte aligned and a row holds
// 128 * Bpt columns. Eight threads own one matrix row and thread c owns the blocks c, c + 8, c + 16, ...:
// it reads each as one 8-byte load and keeps the definition's lane accumulator in a register, adding
// s_eff * p for its blocks in increasing order from +0 before the shuffle tree. Each block product p is
// the left-to-right sum. Only the thread that holds each value changed, not any operation or its order.
constexpr uint32_t kWideThreads = 256u;
constexpr uint32_t kWideRows = 4u;   // down rows per wave pass: a wave holds four rows of eight threads
constexpr uint32_t kWidePasses = 2u;  // wave passes per down block: 8 rows
constexpr uint32_t kStagedStride = kBlock + 4u;  // staged input: four floats of padding after every block

template <uint32_t Bpt>
struct WideShape {
    static constexpr uint32_t blocks = 8u * Bpt;                // blocks of one row
    static constexpr uint32_t staged = blocks * kStagedStride;  // floats of one staged input row
};

// Copies `count` floats of `src` into `dst`, leaving four floats of padding after every block, so the
// eight threads of a row read eight distinct bank groups.
__device__ inline void stage_input(float* dst, const float* src, uint32_t count, uint32_t first, uint32_t step,
                                   bool vector_input) {
    for (uint32_t q = first; q < count / 4u; q += step) {
        const uint32_t f = 4u * q;
        const float4 v = vector_input ? reinterpret_cast<const float4*>(src)[q]
                                      : make_float4(src[f], src[f + 1u], src[f + 2u], src[f + 3u]);
        *reinterpret_cast<float4*>(dst + f + 4u * (f / kBlock)) = v;
    }
}

// Thread c's blocks of one row: codes and scale bytes of blocks c + 8 * k.
template <uint32_t Bpt>
__device__ inline void load_lane_blocks(const unsigned char* codes, const unsigned char* scales, uint32_t c,
                                        uint2 (&code)[Bpt], uint32_t (&scale)[Bpt]) {
#pragma unroll
    for (uint32_t k = 0; k < Bpt; ++k) code[k] = weight_load(reinterpret_cast<const uint2*>(codes) + (c + 8u * k));
#pragma unroll
    for (uint32_t k = 0; k < Bpt; ++k) scale[k] = weight_load(scales + (c + 8u * k));
}

// Lane c's accumulator over its blocks, then the tree over the eight threads of the row. `s_eff_of(byte)`
// gives E4M3(byte) * ts.
template <uint32_t Bpt, typename Scale>
__device__ inline float lane_row_value(const uint2 (&code)[Bpt], const uint32_t (&scale)[Bpt], const float* staged,
                                       uint32_t c, Scale s_eff_of) {
    float acc = 0.0f;
#pragma unroll
    for (uint32_t k = 0; k < Bpt; ++k) {
        const float p = block_product_shared(code[k], staged + kStagedStride * (c + 8u * k));
        acc = __fadd_rn(acc, __fmul_rn(s_eff_of(scale[k]), p));
    }
    return e2m1_row_sum(acc);
}

template <uint32_t Bpt>
constexpr size_t gate_up_shared() {
    return (WideShape<Bpt>::staged + 256u) * 4u;
}

template <uint32_t Bpt>
constexpr size_t down_shared(uint32_t width) {
    return (static_cast<size_t>(width) * (WideShape<Bpt>::staged + kWideRows * kWidePasses)) * 4u;
}

// Block (blockIdx.x, expert) of the gate-up launch: 256 threads = 16 (gate, up) row pairs of one expert,
// `activation` already pointing at that expert's slice. `shared` is the dynamic shared memory: the staged
// input, then the 256 values E4M3(b) * ts.
// `Tr`: the row tile is blockIdx.y instead of blockIdx.x.
template <uint32_t Bpt, bool Tr = false>
__device__ inline void gate_up_wide_body(float* shared, const float* input, const unsigned char* gate_up_codes,
                                         const unsigned char* gate_up_scales, const float* tensor_scale,
                                         uint64_t hidden, uint64_t intermediate, uint32_t bf16, uint32_t scale_words,
                                         uint32_t vector_input, float* activation) {
    (void)scale_words;
    const uint32_t tile = Tr ? blockIdx.y : blockIdx.x;
    float* staged = shared;
    float* s_eff = shared + WideShape<Bpt>::staged;
    const uint32_t c = threadIdx.x & 7u;
    const uint32_t slot = threadIdx.x >> 3;  // row slot: even gate, odd up
    const bool up = (slot & 1u) != 0u;
    const uint64_t i = static_cast<uint64_t>(tile) * (kWideThreads / 16u) + (slot >> 1);
    const bool row_ok = i < intermediate;
    const uint64_t row = (row_ok ? i : 0u) + (up ? intermediate : 0u);
    uint2 code[Bpt];
    uint32_t scale[Bpt];
    load_lane_blocks<Bpt>(gate_up_codes + row * (hidden / 2u), gate_up_scales + row * WideShape<Bpt>::blocks, c, code,
                          scale);
    const float ts = tensor_scale[0];
    stage_input(staged, input, static_cast<uint32_t>(hidden), threadIdx.x, kWideThreads, vector_input != 0u);
    s_eff[threadIdx.x] = __fmul_rn(e4m3_value(threadIdx.x), ts);
    __syncthreads();
    const float value =
        atlas_q4_round(lane_row_value<Bpt>(code, scale, staged, c, [&](uint32_t b) { return s_eff[b]; }), bf16);
    const float up_value = __shfl_down(value, 8, 32);
    if (!up && c == 0u && row_ok) {
        activation[i] = atlas_q4_round(__fmul_rn(atlas_q4_round(atlas_q4_silu(value), bf16), up_value), bf16);
    }
}

// Split form of the same gate-up rows for Bpt <= 16: sixteen threads own one matrix row, eight row pairs per
// 256-thread block. Thread (h, c), h = bit 3 of the lane, owns the blocks c + 8 * (2j + h) and computes their
// terms r(s_eff * p); the two halves swap terms with one shuffle, and both then add all of the row's terms of
// lane c in the stock order (blocks c, c + 8, c + 16, ...) and run the same tree. Every operation and its order
// is the one of the eight-thread form, so the bits are identical; the split halves the registers that hold codes
// and the arithmetic chain per thread. The input is staged first and the weight loads are issued after it, so
// the barrier waits only for the shared-memory stores and each term waits only for its own loads.
template <uint32_t Bpt>
constexpr bool kSplitGateUp = Bpt <= 16u;
template <uint32_t Bpt, bool Split>
constexpr uint32_t gate_up_pairs() {
    return Split && kSplitGateUp<Bpt> ? kWideThreads / 32u : kWideThreads / 16u;
}

template <uint32_t Bpt, bool Tr>
__device__ inline void gate_up_split_body(float* shared, const float* input, const unsigned char* gate_up_codes,
                                          const unsigned char* gate_up_scales, const float* tensor_scale,
                                          uint64_t hidden, uint64_t intermediate, uint32_t bf16,
                                          uint32_t vector_input, float* activation) {
    static_assert(kSplitGateUp<Bpt>, "the split gate-up form holds Bpt / 2 code words per thread");
    constexpr uint32_t Half = Bpt / 2u;
    const uint32_t tile = Tr ? blockIdx.y : blockIdx.x;
    float* staged = shared;
    float* s_eff = shared + WideShape<Bpt>::staged;
    const uint32_t c = threadIdx.x & 7u;
    const uint32_t h = (threadIdx.x >> 3) & 1u;
    const uint32_t slot = threadIdx.x >> 4;  // row slot: even gate, odd up
    const bool up = (slot & 1u) != 0u;
    const uint64_t i = static_cast<uint64_t>(tile) * (kWideThreads / 32u) + (slot >> 1);
    const bool row_ok = i < intermediate;
    const uint64_t row = (row_ok ? i : 0u) + (up ? intermediate : 0u);
    const unsigned char* codes = gate_up_codes + row * (hidden / 2u);
    const unsigned char* scales = gate_up_scales + row * WideShape<Bpt>::blocks;
    const float ts = tensor_scale[0];
    stage_input(staged, input, static_cast<uint32_t>(hidden), threadIdx.x, kWideThreads, vector_input != 0u);
    s_eff[threadIdx.x] = __fmul_rn(e4m3_value(threadIdx.x), ts);
    // Keep the weight loads below the staging: issued above it they hold 2 x Bpt registers across the copy.
    __builtin_amdgcn_sched_barrier(0);
    uint2 code[Half];
    uint32_t scale[Half];
#pragma unroll
    for (uint32_t j = 0; j < Half; ++j) code[j] = weight_load(reinterpret_cast<const uint2*>(codes) + (c + 8u * (2u * j + h)));
#pragma unroll
    for (uint32_t j = 0; j < Half; ++j) scale[j] = weight_load(scales + (c + 8u * (2u * j + h)));
    // A barrier that waits for this thread's shared-memory stores only (lgkmcnt), not for the weight loads
    // (vmcnt) still in flight; __syncthreads would wait for both.
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
    float mine[Half];
#pragma unroll
    for (uint32_t j = 0; j < Half; ++j) {
        const float p = block_product_shared(code[j], staged + kStagedStride * (c + 8u * (2u * j + h)));
        mine[j] = __fmul_rn(s_eff[scale[j]], p);
    }
    float acc = 0.0f;
#pragma unroll
    for (uint32_t j = 0; j < Half; ++j) {
        const float other = __shfl_xor(mine[j], 8, 32);
        acc = __fadd_rn(acc, h == 0u ? mine[j] : other);  // block c + 8 * 2j
        acc = __fadd_rn(acc, h == 0u ? other : mine[j]);  // block c + 8 * (2j + 1)
    }
    const float value = atlas_q4_round(e2m1_row_sum(acc), bf16);
    const float up_value = __shfl_down(value, 16, 32);
    if (!up && h == 0u && c == 0u && row_ok) {
        activation[i] = atlas_q4_round(__fmul_rn(atlas_q4_round(atlas_q4_silu(value), bf16), up_value), bf16);
    }
}

// The eight-thread form for Bpt > 16, the split form otherwise.
template <uint32_t Bpt, bool Tr = false>
__device__ inline void gate_up_any_body(float* shared, const float* input, const unsigned char* gate_up_codes,
                                        const unsigned char* gate_up_scales, const float* tensor_scale,
                                        uint64_t hidden, uint64_t intermediate, uint32_t bf16, uint32_t scale_words,
                                        uint32_t vector_input, float* activation) {
    if constexpr (kSplitGateUp<Bpt>) {
        gate_up_split_body<Bpt, Tr>(shared, input, gate_up_codes, gate_up_scales, tensor_scale, hidden,
                                    intermediate, bf16, vector_input, activation);
    } else {
        gate_up_wide_body<Bpt, Tr>(shared, input, gate_up_codes, gate_up_scales, tensor_scale, hidden, intermediate,
                                   bf16, scale_words, vector_input, activation);
    }
}

// The down products of one wave's expert for the block's kWideRows * kWidePasses rows; lane 0 of a row
// leaves r(r(c) * weight) in `contribution`. `staged` must already hold the expert's activation.
template <uint32_t Bpt>
__device__ inline void down_lane_rows(const uint2 (&code)[kWidePasses][Bpt], const uint32_t (&scale)[kWidePasses][Bpt],
                                      float ts, const float* staged, float weight, uint32_t bf16, uint32_t c,
                                      uint32_t slot, float* contribution) {
#pragma unroll
    for (uint32_t pass = 0; pass < kWidePasses; ++pass) {
        const float row_value = lane_row_value<Bpt>(code[pass], scale[pass], staged, c,
                                                    [&](uint32_t b) { return __fmul_rn(e4m3_value(b), ts); });
        if (c == 0u) {
            const float contributed = atlas_q4_round(row_value, bf16);
            contribution[pass * kWideRows + slot] = atlas_q4_round(__fmul_rn(contributed, weight), bf16);
        }
    }
}

// Codes and scales of one wave's expert for the block's rows (rows past `hidden` read row 0).
// `Tr`: the row tile is blockIdx.y instead of blockIdx.x.
template <uint32_t Bpt, bool Tr = false>
__device__ inline void load_down_rows(const unsigned char* codes, const unsigned char* scales, uint64_t hidden,
                                      uint64_t intermediate, uint32_t c, uint32_t slot,
                                      uint2 (&code)[kWidePasses][Bpt], uint32_t (&scale)[kWidePasses][Bpt]) {
    const uint32_t tile = Tr ? blockIdx.y : blockIdx.x;
#pragma unroll
    for (uint32_t pass = 0; pass < kWidePasses; ++pass) {
        const uint64_t i = static_cast<uint64_t>(tile) * (kWideRows * kWidePasses) + pass * kWideRows + slot;
        const uint64_t row = i < hidden ? i : 0u;
        load_lane_blocks<Bpt>(codes + row * (intermediate / 2u), scales + row * WideShape<Bpt>::blocks, c, code[pass],
                              scale[pass]);
    }
}

// Block blockIdx.x of the down launch, one wave per expert: the wave's expert has the given pointers and
// router weight, `activation` is the first expert's slice and `output` the token's row.
template <uint32_t Bpt>
__device__ inline void down_wide_body(float* shared, const float* activation, const unsigned char* codes,
                                      const unsigned char* scales, const float* tensor_scale, float weight,
                                      uint32_t experts, uint64_t hidden, uint64_t intermediate, uint32_t bf16,
                                      uint32_t scale_words, uint32_t vector_input, float* output) {
    (void)scale_words;
    constexpr uint32_t rows = kWideRows * kWidePasses;
    const uint32_t expert = __builtin_amdgcn_readfirstlane(threadIdx.x / 32u);
    float* staged = shared + expert * WideShape<Bpt>::staged;
    float* contribution = shared + experts * WideShape<Bpt>::staged;
    const uint32_t lane = threadIdx.x % 32u;
    const uint32_t c = lane & 7u;
    const uint32_t slot = lane >> 3;
    uint2 code[kWidePasses][Bpt];
    uint32_t scale[kWidePasses][Bpt];
    load_down_rows<Bpt>(codes, scales, hidden, intermediate, c, slot, code, scale);
    const float ts = tensor_scale[0];
    stage_input(staged, activation + static_cast<uint64_t>(expert) * intermediate, static_cast<uint32_t>(intermediate),
                lane, 32u, vector_input != 0u);
    __syncthreads();
    down_lane_rows<Bpt>(code, scale, ts, staged, weight, bf16, c, slot, contribution + expert * rows);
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
