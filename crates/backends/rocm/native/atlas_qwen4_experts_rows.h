#ifndef ATLAS_QWEN4_EXPERTS_ROWS_H
#define ATLAS_QWEN4_EXPERTS_ROWS_H

#include <type_traits>

#include "atlas_hip_bridge.h"
#include "atlas_qwen4_common.h"
#include "atlas_qwen4_experts_wide.h"

#pragma clang fp contract(off)

// The routed experts of several tokens in two launches: every (token, expert) slot runs the wide kernels'
// arithmetic of atlas_qwen4_experts.hip unchanged, and each token adds its own experts in its own order,
// so every output is bit-equal to atlas_hip_packed_routed_experts_v1 on that token alone.
namespace {
constexpr uint32_t kHostRows = 16u;     // most rows and slots of a launch whose experts the host chose
constexpr uint32_t kHostSlots = 128u;
constexpr uint32_t kRoutedRows = 32u;   // the same where the device chose them
constexpr uint32_t kRoutedSlots = 256u;
constexpr uint32_t kExpertsMax = 16u;
constexpr uint32_t kDownRows = kWideRows * kWidePasses;
constexpr uint32_t kSplitSlots = 48u;  // split gate-up form up to here: gains to six rows, flat at seven and eight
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

// Where each row and slot of a launch reads and writes. The tables are kernel arguments, copied at every launch however
// few rows it has, so each form holds only what its kernels read.
template <uint32_t Rows, uint32_t Slots>
struct SlotRows {
    float* activation[Slots];
    uint32_t row_of[Slots];
    const float* input[Rows];
    float* output[Rows];
    uint32_t first[Rows];
    uint32_t count[Rows];
};

// Experts and weights chosen by the host.
struct HostSlotTable : SlotRows<kHostRows, kHostSlots> {
    const unsigned char* gate_up_codes[kHostSlots];
    const unsigned char* gate_up_scales[kHostSlots];
    const float* gate_up_tensor_scale[kHostSlots];
    const unsigned char* down_codes[kHostSlots];
    const unsigned char* down_scales[kHostSlots];
    const float* down_tensor_scale[kHostSlots];
    float weight[kHostSlots];
};

// Slot s runs expert `ids[s]` of the `candidates` in `experts` with weight `weights[s]`, all in device memory.
struct RoutedSlotTable : SlotRows<kRoutedRows, kRoutedSlots> {
    const uint32_t* ids;
    const float* weights;
    const ExpertPointers* experts;
    uint32_t candidates;
};

template <bool Dev>
using SlotTable = std::conditional_t<Dev, RoutedSlotTable, HostSlotTable>;

template <bool Dev>
__device__ inline ExpertPointers slot_expert(const SlotTable<Dev>& table, uint32_t s) {
    if constexpr (Dev) {
        // After a flow wait has hit its bound the ids may not be written yet. The step is reported as failed, but its
        // blocks still run, so an id must never lead outside the table.
        const uint32_t id = table.ids[s];
        return table.experts[id < table.candidates ? id : 0u];
    } else {
        return {table.gate_up_codes[s], table.gate_up_scales[s], table.gate_up_tensor_scale[s],
                table.down_codes[s],    table.down_scales[s],    table.down_tensor_scale[s]};
    }
}

template <bool Dev>
__device__ inline float slot_weight(const SlotTable<Dev>& table, uint32_t s) {
    if constexpr (Dev) {
        return table.weights[s];
    } else {
        return table.weight[s];
    }
}

// Grid (slots, ceil(intermediate / 16)): `packed_experts_gate_up_wide` for the slot's expert and token. Slots run
// along x so that the slots of one row tile are resident together and slots that share an expert read its rows from
// the cache.
template <uint32_t Bpt, bool Dev, bool Split>
__global__ __launch_bounds__(kWideThreads) void rows_gate_up_wide(FlowGate gate, SlotTable<Dev> table,
                                                                  uint64_t hidden, uint64_t intermediate,
                                                                  uint32_t bf16, uint32_t scale_words) {
    atlas_flow_wait(gate);
    extern __shared__ __attribute__((aligned(16))) float shared[];
    const uint32_t s = blockIdx.x;
    const ExpertPointers x = slot_expert<Dev>(table, s);
    const float* input = table.input[table.row_of[s]];
    const uint32_t vector_input = reinterpret_cast<uintptr_t>(input) % 16u == 0u ? 1u : 0u;
    if constexpr (Split) {
        gate_up_any_body<Bpt, true>(shared, input, x.gate_up_codes, x.gate_up_scales, x.gate_up_tensor_scale,
                                    hidden, intermediate, bf16, scale_words, vector_input, table.activation[s]);
    } else {
        gate_up_wide_body<Bpt, true>(shared, input, x.gate_up_codes, x.gate_up_scales, x.gate_up_tensor_scale,
                                     hidden, intermediate, bf16, scale_words, vector_input, table.activation[s]);
    }
    atlas_flow_done(gate);
}

// Grid (tokens, ceil(hidden / kDownRows)), one wave per expert of the widest token: `packed_experts_down_wide`
// for token blockIdx.x (tokens along x for the same reason as the gate-up grid), whose waves past its own expert
// count only keep the barriers.
template <uint32_t Bpt, bool Dev, class Store>
__device__ __forceinline__ void rows_down_wide_body(float* shared, const SlotTable<Dev>& table, uint32_t width,
                                                      uint64_t hidden, uint64_t intermediate, uint32_t bf16,
                                                      Store&& store) {
    const uint32_t r = blockIdx.x;
    const uint32_t tile = blockIdx.y;
    const uint32_t count = table.count[r];
    const uint32_t expert = __builtin_amdgcn_readfirstlane(threadIdx.x / 32u);
    const bool active = expert < count;
    const uint32_t s = table.first[r] + (active ? expert : 0u);
    float* staged = shared + expert * WideShape<Bpt>::staged;
    float* contribution = shared + width * WideShape<Bpt>::staged;
    const uint32_t lane = threadIdx.x % 32u;
    const uint32_t c = lane & 7u;
    const uint32_t slot = lane >> 3;
    uint2 code[kWidePasses][Bpt];
    uint32_t scale[kWidePasses][Bpt];
    float ts = 0.0f;
    if (active) {
        const ExpertPointers x = slot_expert<Dev>(table, s);
        load_down_rows<Bpt, true>(x.down_codes, x.down_scales, hidden, intermediate, c, slot, code, scale);
        ts = x.down_tensor_scale[0];
        const float* act = table.activation[s];
        stage_input(staged, act, static_cast<uint32_t>(intermediate), lane, 32u,
                    reinterpret_cast<uintptr_t>(act) % 16u == 0u);
    }
    __syncthreads();
    if (active) {
        const float weight = slot_weight<Dev>(table, s);
        down_lane_rows<Bpt>(code, scale, ts, staged, weight, bf16, c, slot, contribution + expert * kDownRows);
    }
    __syncthreads();
    if (threadIdx.x < kDownRows) {
        float accumulator = 0.0f;
        for (uint32_t e = 0; e < count; ++e) {
            accumulator = atlas_q4_round(__fadd_rn(accumulator, contribution[e * kDownRows + threadIdx.x]), bf16);
        }
        const uint64_t i = static_cast<uint64_t>(tile) * kDownRows + threadIdx.x;
        if (i < hidden) store(r, i, accumulator);
    }
}

template <uint32_t Bpt, bool Dev>
__global__ __launch_bounds__(512) void rows_down_wide(FlowGate gate, SlotTable<Dev> table, uint32_t width,
                                                      uint64_t hidden, uint64_t intermediate, uint32_t bf16,
                                                      uint32_t scale_words) {
    (void)scale_words;
    atlas_flow_wait(gate);
    extern __shared__ __attribute__((aligned(16))) float shared[];
    rows_down_wide_body<Bpt, Dev>(shared, table, width, hidden, intermediate, bf16,
                                  [&](uint32_t r, uint64_t i, float sum) { table.output[r][i] = sum; });
    atlas_flow_done(gate);
}

// The shared expert's gated add folded in: `output` holds its rounded down product and receives the row's result.
constexpr uint32_t kSharedAddRows = 8u;
struct SharedAdd {
    float* output[kSharedAddRows];
    const float* logit[kSharedAddRows];
};
template <uint32_t Bpt, bool Dev>
__global__ __launch_bounds__(512) void rows_down_wide_add(FlowJoin gate, SlotTable<Dev> table, SharedAdd add, uint32_t width,
                                                          uint64_t hidden, uint64_t intermediate, uint32_t bf16) {
    atlas_flow_wait(gate);
    extern __shared__ __attribute__((aligned(16))) float shared[];
    rows_down_wide_body<Bpt, Dev>(shared, table, width, hidden, intermediate, bf16,
                                  [&](uint32_t r, uint64_t i, float sum) {
                                      const float g = atlas_q4_round(atlas_q4_sigmoid(add.logit[r][0]), bf16);
                                      add.output[r][i] = gated_add_value(sum, g, add.output[r][i], bf16);
                                  });
    atlas_flow_done(gate);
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
int32_t launch_gate_up(const SlotTable<Dev>& table, uint32_t slots, uint64_t hidden, uint64_t intermediate, uint32_t bf16,
                       uint32_t scale_words) {
    // The split form up to kSplitSlots slots (six rows of eight experts); past that the eight-thread form,
    // whose larger tiles keep more slots of one expert resident together.
    if (slots <= kSplitSlots) {
        const uint32_t tiles = static_cast<uint32_t>(atlas_ceil_div(intermediate, gate_up_pairs<Bpt, true>()));
        return ATLAS_HIP_FLOW((rows_gate_up_wide<Bpt, Dev, true>), dim3(slots, tiles), dim3(kWideThreads),
                              gate_up_shared<Bpt>(), nullptr, table, hidden, intermediate, bf16, scale_words);
    }
    const uint32_t tiles = static_cast<uint32_t>(atlas_ceil_div(intermediate, kWideThreads / 16u));
    return ATLAS_HIP_FLOW((rows_gate_up_wide<Bpt, Dev, false>), dim3(slots, tiles), dim3(kWideThreads),
                          gate_up_shared<Bpt>(), nullptr, table, hidden, intermediate, bf16, scale_words);
}

template <uint32_t Bpt, bool Dev>
int32_t launch_down(const SlotTable<Dev>& table, uint32_t rows, uint32_t width, uint64_t hidden, uint64_t intermediate,
                    uint32_t bf16, uint32_t scale_words) {
    const uint32_t tiles = static_cast<uint32_t>(atlas_ceil_div(hidden, kDownRows));
    return ATLAS_HIP_FLOW((rows_down_wide<Bpt, Dev>), dim3(rows, tiles), dim3(32u * width), down_shared<Bpt>(width),
                          nullptr, table, width, hidden, intermediate, bf16, scale_words);
}

template <bool Dev>
int32_t launch_chunk_gate_up(const SlotTable<Dev>& table, uint32_t slots, uint64_t hidden, uint64_t intermediate,
                             uint32_t bf16, uint32_t scale_words) {
    switch (hidden / 128u) {
        case 4u: return launch_gate_up<4u, Dev>(table, slots, hidden, intermediate, bf16, scale_words);
        case 8u: return launch_gate_up<8u, Dev>(table, slots, hidden, intermediate, bf16, scale_words);
        case 16u: return launch_gate_up<16u, Dev>(table, slots, hidden, intermediate, bf16, scale_words);
        default: return launch_gate_up<32u, Dev>(table, slots, hidden, intermediate, bf16, scale_words);
    }
}

template <uint32_t Bpt, bool Dev>
int32_t launch_down_add(const SlotTable<Dev>& table, const SharedAdd& add, uint32_t rows, uint32_t width, uint64_t hidden,
                        uint64_t intermediate, uint32_t bf16) {
    const uint32_t tiles = static_cast<uint32_t>(atlas_ceil_div(hidden, kDownRows));
    return ATLAS_HIP_FLOW_JOIN((rows_down_wide_add<Bpt, Dev>), dim3(rows, tiles), dim3(32u * width),
                          down_shared<Bpt>(width), nullptr, table, add, width, hidden, intermediate, bf16);
}

// The down products of one chunk with the shared expert's gated add folded in.
template <bool Dev>
int32_t launch_chunk_down_add(const SlotTable<Dev>& table, const SharedAdd& add, uint32_t rows, uint32_t width,
                              uint64_t hidden, uint64_t intermediate, uint32_t bf16) {
    switch (intermediate / 128u) {
        case 4u: return launch_down_add<4u, Dev>(table, add, rows, width, hidden, intermediate, bf16);
        case 8u: return launch_down_add<8u, Dev>(table, add, rows, width, hidden, intermediate, bf16);
        case 16u: return launch_down_add<16u, Dev>(table, add, rows, width, hidden, intermediate, bf16);
        default: return launch_down_add<32u, Dev>(table, add, rows, width, hidden, intermediate, bf16);
    }
}

template <bool Dev>
int32_t launch_chunk(const SlotTable<Dev>& table, uint32_t slots, uint32_t rows, uint32_t width, uint64_t hidden,
                     uint64_t intermediate, uint32_t bf16, uint32_t gate_up_words, uint32_t down_words) {
    const int32_t status = launch_chunk_gate_up<Dev>(table, slots, hidden, intermediate, bf16, gate_up_words);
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
