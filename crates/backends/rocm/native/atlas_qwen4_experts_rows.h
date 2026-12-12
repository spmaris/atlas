#ifndef ATLAS_QWEN4_EXPERTS_ROWS_H
#define ATLAS_QWEN4_EXPERTS_ROWS_H

#include "atlas_hip_bridge.h"
#include "atlas_qwen4_experts_wide.h"

#pragma clang fp contract(off)

// The routed experts of several tokens in two launches: every (token, expert) slot runs the wide kernels'
// arithmetic of atlas_qwen4_experts.hip unchanged, and each token adds its own experts in its own order,
// so every output is bit-equal to atlas_hip_packed_routed_experts_v1 on that token alone.
namespace {
constexpr uint32_t kSlotsMax = 128u;
constexpr uint32_t kRowsMax = 16u;
constexpr uint32_t kExpertsMax = 16u;
constexpr uint32_t kDownRows = kWideRows * kWidePasses;
constexpr size_t kSharedLimit = 48u * 1024u;

// The six device pointers of one expert, as `atlas_hip_qwen4_expert_table_v1` stores them.
struct ExpertPointers {
    const unsigned char* gate_up_codes;
    const unsigned char* gate_up_scales;
    const float* gate_up_tensor_scale;
    const unsigned char* down_codes;
    const unsigned char* down_scales;
    const float* down_tensor_scale;
};

// With Dev, slot s runs expert `ids[s]` of `experts` with weight `weights[s]`, all in device memory.
struct SlotTable {
    const unsigned char* gate_up_codes[kSlotsMax];
    const unsigned char* gate_up_scales[kSlotsMax];
    const float* gate_up_tensor_scale[kSlotsMax];
    const unsigned char* down_codes[kSlotsMax];
    const unsigned char* down_scales[kSlotsMax];
    const float* down_tensor_scale[kSlotsMax];
    float* activation[kSlotsMax];
    float weight[kSlotsMax];
    uint32_t row_of[kSlotsMax];
    const float* input[kRowsMax];
    float* output[kRowsMax];
    uint32_t first[kRowsMax];
    uint32_t count[kRowsMax];
    const uint32_t* ids;
    const float* weights;
    const ExpertPointers* experts;
};

template <bool Dev>
__device__ inline ExpertPointers slot_expert(const SlotTable& table, uint32_t s) {
    if constexpr (Dev) return table.experts[table.ids[s]];
    return {table.gate_up_codes[s], table.gate_up_scales[s], table.gate_up_tensor_scale[s],
            table.down_codes[s],    table.down_scales[s],    table.down_tensor_scale[s]};
}

// Grid (ceil(intermediate / 16), slots): `packed_experts_gate_up_wide` for the slot's expert and token.
template <uint32_t Bpt, bool Dev>
__global__ __launch_bounds__(kWideThreads) void rows_gate_up_wide(FlowGate gate, SlotTable table,
                                                                  uint64_t hidden, uint64_t intermediate,
                                                                  uint32_t bf16, uint32_t scale_words) {
    atlas_flow_wait(gate);
    extern __shared__ __attribute__((aligned(16))) float shared[];
    float* staged = shared;
    float* sums = shared + 8u * WideShape<Bpt>::input_stride;
    const uint32_t s = blockIdx.y;
    const ExpertPointers x = slot_expert<Dev>(table, s);
    const float* input = table.input[table.row_of[s]];
    const uint32_t c = threadIdx.x & 7u;
    const uint32_t slot = threadIdx.x >> 3;
    const bool up = (slot & 1u) != 0u;
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * (kWideThreads / 16u) + (slot >> 1);
    const bool row_ok = i < intermediate;
    const uint64_t row = (row_ok ? i : 0u) + (up ? intermediate : 0u);
    const unsigned char* codes = x.gate_up_codes + row * (hidden / 2u) + c * (8u * Bpt);
    uint4 code[Bpt / 2u];
#pragma unroll
    for (uint32_t q = 0; q < Bpt / 2u; ++q) code[q] = reinterpret_cast<const uint4*>(codes)[q];
    uint32_t scale[Bpt / 4u];
    load_scales<Bpt>(x.gate_up_scales + row * WideShape<Bpt>::blocks + c * Bpt, scale_words != 0u, scale);
    const float ts = x.gate_up_tensor_scale[0];
    stage_input<Bpt>(staged, input, static_cast<uint32_t>(hidden), threadIdx.x, kWideThreads,
                     reinterpret_cast<uintptr_t>(input) % 16u == 0u);
    __syncthreads();
    float* row_sums = sums + slot * WideShape<Bpt>::sum_stride;
    row_block_sums<Bpt>(code, scale, ts, staged + c * WideShape<Bpt>::input_stride, row_sums + c * Bpt);
    __syncthreads();
    const float value = atlas_q4_round(lane_row_sum<Bpt>(row_sums, c), bf16);
    const float up_value = __shfl_down(value, 8, 32);
    if (!up && c == 0u && row_ok) {
        table.activation[s][i] = atlas_q4_round(__fmul_rn(atlas_q4_round(atlas_q4_silu(value), bf16), up_value), bf16);
    }
    atlas_flow_done(gate);
}

// Grid (ceil(hidden / 16), tokens), one wave per expert of the widest token: `packed_experts_down_wide`
// for token blockIdx.y, whose waves past its own expert count only keep the barriers.
template <uint32_t Bpt, bool Dev>
__global__ __launch_bounds__(512) void rows_down_wide(FlowGate gate, SlotTable table, uint32_t width,
                                                      uint64_t hidden, uint64_t intermediate, uint32_t bf16,
                                                      uint32_t scale_words) {
    atlas_flow_wait(gate);
    extern __shared__ __attribute__((aligned(16))) float shared[];
    constexpr uint32_t input_floats = 8u * WideShape<Bpt>::input_stride;
    constexpr uint32_t sums_floats = kDownRows * WideShape<Bpt>::sum_stride;
    const uint32_t r = blockIdx.y;
    const uint32_t count = table.count[r];
    const uint32_t expert = __builtin_amdgcn_readfirstlane(threadIdx.x / 32u);
    const bool active = expert < count;
    const uint32_t s = table.first[r] + (active ? expert : 0u);
    float* staged = shared + expert * input_floats;
    float* sums = shared + width * input_floats + expert * sums_floats;
    float* contribution = shared + width * (input_floats + sums_floats);
    const uint32_t lane = threadIdx.x % 32u;
    const uint32_t c = lane & 7u;
    const uint32_t slot = lane >> 3;
    uint4 code[kWidePasses][Bpt / 2u];
    uint32_t scale[kWidePasses][Bpt / 4u];
    float ts = 0.0f;
    if (active) {
        const ExpertPointers x = slot_expert<Dev>(table, s);
        const unsigned char* codes = x.down_codes;
        const unsigned char* scales = x.down_scales;
#pragma unroll
        for (uint32_t pass = 0; pass < kWidePasses; ++pass) {
            const uint64_t i = static_cast<uint64_t>(blockIdx.x) * kDownRows + pass * kWideRows + slot;
            const uint64_t row = i < hidden ? i : 0u;
#pragma unroll
            for (uint32_t q = 0; q < Bpt / 2u; ++q) {
                code[pass][q] = reinterpret_cast<const uint4*>(codes + row * (intermediate / 2u) + c * (8u * Bpt))[q];
            }
            load_scales<Bpt>(scales + row * WideShape<Bpt>::blocks + c * Bpt, scale_words != 0u, scale[pass]);
        }
        ts = x.down_tensor_scale[0];
        const float* act = table.activation[s];
        stage_input<Bpt>(staged, act, static_cast<uint32_t>(intermediate), lane, 32u,
                         reinterpret_cast<uintptr_t>(act) % 16u == 0u);
    }
    __syncthreads();
    if (active) {
#pragma unroll
        for (uint32_t pass = 0; pass < kWidePasses; ++pass) {
            row_block_sums<Bpt>(code[pass], scale[pass], ts, staged + c * WideShape<Bpt>::input_stride,
                                sums + (pass * kWideRows + slot) * WideShape<Bpt>::sum_stride + c * Bpt);
        }
    }
    __syncthreads();
    if (active) {
#pragma unroll
        for (uint32_t pass = 0; pass < kWidePasses; ++pass) {
            const uint32_t local = pass * kWideRows + slot;
            const float row_value = lane_row_sum<Bpt>(sums + local * WideShape<Bpt>::sum_stride, c);
            if (c == 0u) {
                const float contributed = atlas_q4_round(row_value, bf16);
                const float weight = Dev ? table.weights[s] : table.weight[s];
                contribution[expert * kDownRows + local] = atlas_q4_round(__fmul_rn(contributed, weight), bf16);
            }
        }
    }
    __syncthreads();
    if (threadIdx.x < kDownRows) {
        float accumulator = 0.0f;
        for (uint32_t e = 0; e < count; ++e) {
            accumulator = atlas_q4_round(__fadd_rn(accumulator, contribution[e * kDownRows + threadIdx.x]), bf16);
        }
        const uint64_t i = static_cast<uint64_t>(blockIdx.x) * kDownRows + threadIdx.x;
        if (i < hidden) table.output[r][i] = accumulator;
    }
    atlas_flow_done(gate);
}

template <uint32_t Bpt>
size_t gate_up_shared() {
    return (8u * WideShape<Bpt>::input_stride + kWideThreads / 8u * WideShape<Bpt>::sum_stride) * 4u;
}

template <uint32_t Bpt>
size_t down_shared(uint32_t width) {
    return (width * (8u * WideShape<Bpt>::input_stride + kDownRows * WideShape<Bpt>::sum_stride) + width * kDownRows) *
           4u;
}

// Shared bytes of the wide kernel for `columns`, or 0 when it does not apply.
size_t wide_shared(uint64_t columns, bool down, uint32_t width) {
    if (columns % 128u != 0u) return 0u;
    switch (columns / 128u) {
        case 4u: return down ? down_shared<4u>(width) : gate_up_shared<4u>();
        case 8u: return down ? down_shared<8u>(width) : gate_up_shared<8u>();
        case 16u: return down ? down_shared<16u>(width) : gate_up_shared<16u>();
        case 32u: return down ? down_shared<32u>(width) : gate_up_shared<32u>();
        default: return 0u;
    }
}

template <uint32_t Bpt, bool Dev>
int32_t launch_gate_up(const SlotTable& table, uint32_t slots, uint64_t hidden, uint64_t intermediate, uint32_t bf16,
                       uint32_t scale_words) {
    return ATLAS_HIP_FLOW((rows_gate_up_wide<Bpt, Dev>),
                            dim3(static_cast<uint32_t>(atlas_ceil_div(intermediate, kWideThreads / 16u)), slots),
                            dim3(kWideThreads), gate_up_shared<Bpt>(), nullptr, table, hidden, intermediate, bf16,
                            scale_words);
}

template <uint32_t Bpt, bool Dev>
int32_t launch_down(const SlotTable& table, uint32_t rows, uint32_t width, uint64_t hidden, uint64_t intermediate,
                    uint32_t bf16, uint32_t scale_words) {
    return ATLAS_HIP_FLOW((rows_down_wide<Bpt, Dev>),
                            dim3(static_cast<uint32_t>(atlas_ceil_div(hidden, kDownRows)), rows),
                            dim3(32u * width), down_shared<Bpt>(width), nullptr, table, width, hidden, intermediate,
                            bf16, scale_words);
}

template <bool Dev>
int32_t launch_chunk(const SlotTable& table, uint32_t slots, uint32_t rows, uint32_t width, uint64_t hidden,
                     uint64_t intermediate, uint32_t bf16, uint32_t gate_up_words, uint32_t down_words) {
    int32_t status = 0;
    switch (hidden / 128u) {
        case 4u: status = launch_gate_up<4u, Dev>(table, slots, hidden, intermediate, bf16, gate_up_words); break;
        case 8u: status = launch_gate_up<8u, Dev>(table, slots, hidden, intermediate, bf16, gate_up_words); break;
        case 16u: status = launch_gate_up<16u, Dev>(table, slots, hidden, intermediate, bf16, gate_up_words); break;
        default: status = launch_gate_up<32u, Dev>(table, slots, hidden, intermediate, bf16, gate_up_words); break;
    }
    if (status != 0) return status;
    switch (intermediate / 128u) {
        case 4u: return launch_down<4u, Dev>(table, rows, width, hidden, intermediate, bf16, down_words);
        case 8u: return launch_down<8u, Dev>(table, rows, width, hidden, intermediate, bf16, down_words);
        case 16u: return launch_down<16u, Dev>(table, rows, width, hidden, intermediate, bf16, down_words);
        default: return launch_down<32u, Dev>(table, rows, width, hidden, intermediate, bf16, down_words);
    }
}

// Whether one expert's spans are as atlas_hip_packed_routed_experts_v1 validates them.
inline bool valid_expert(const AtlasHipPackedExpertV1& x, uint64_t hidden, uint64_t intermediate) {
    return atlas_q4_valid_span(x.gate_up.codes, x.gate_up.codes_offset, 2u * intermediate * (hidden / 2u), 1u) &&
           atlas_q4_valid_span(x.gate_up.scales, x.gate_up.scales_offset, 2u * intermediate * (hidden / kBlock), 1u) &&
           atlas_q4_valid_span(x.gate_up.tensor_scale, x.gate_up.tensor_scale_offset, 1u, 4u) &&
           atlas_q4_valid_span(x.down.codes, x.down.codes_offset, hidden * (intermediate / 2u), 1u) &&
           atlas_q4_valid_span(x.down.scales, x.down.scales_offset, hidden * (intermediate / kBlock), 1u) &&
           atlas_q4_valid_span(x.down.tensor_scale, x.down.tensor_scale_offset, 1u, 4u);
}

inline ExpertPointers expert_pointers(const AtlasHipPackedExpertV1& x) {
    return {atlas_bytes_at(x.gate_up.codes, x.gate_up.codes_offset),
            atlas_bytes_at(x.gate_up.scales, x.gate_up.scales_offset),
            atlas_input_at(x.gate_up.tensor_scale, x.gate_up.tensor_scale_offset),
            atlas_bytes_at(x.down.codes, x.down.codes_offset),
            atlas_bytes_at(x.down.scales, x.down.scales_offset),
            atlas_input_at(x.down.tensor_scale, x.down.tensor_scale_offset)};
}

// The geometry both rows entries accept.
bool valid_rows_geometry(uint64_t hidden, uint64_t intermediate) {
    return hidden != 0u && intermediate != 0u && hidden % kBlock == 0u && intermediate % kBlock == 0u &&
           hidden <= UINT64_MAX / (2u * intermediate) && intermediate <= UINT64_MAX / kExpertsMax &&
           atlas_ceil_div(hidden, kDownRows) <= UINT32_MAX &&
           atlas_ceil_div(intermediate, kWideThreads / 16u) <= UINT32_MAX;
}
}  // namespace

#endif
