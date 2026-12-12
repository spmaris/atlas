#include "atlas_hip_bridge.h"
#include "atlas_qwen4_experts_wide.h"

#pragma clang fp contract(off)

// The routed experts of one token in two launches, bit-equal to the unfused sequence per expert e of
// gate and up products, rounded_glu, down product and rounded_weighted_accumulate (see the doc of
// PackedRoutedExpertsBackend). Every product is the definition of atlas_qwen4_e2m1.h; the expert
// tables travel by value as kernel arguments, so no device-side table is uploaded.
namespace {
constexpr uint32_t kMaxExperts = 16u;
constexpr uint32_t kRowsPerBlock = kThreads / kLanes;

struct ExpertTable {
    const unsigned char* gate_up_codes[kMaxExperts];
    const unsigned char* gate_up_scales[kMaxExperts];
    const float* gate_up_tensor_scale[kMaxExperts];
    const unsigned char* down_codes[kMaxExperts];
    const unsigned char* down_scales[kMaxExperts];
    const float* down_tensor_scale[kMaxExperts];
    float weight[kMaxExperts];
};

// Launch 1: grid (ceil(intermediate / 16), experts). Eight threads own one activation row i: they
// compute the gate row i and the up row intermediate + i of the expert's gate-up matrix over the same
// input, each finished by the lane tree, and lane 0 writes r(r(silu(gate)) * up).
__global__ __launch_bounds__(kThreads) void packed_experts_gate_up(
    const float* __restrict__ input, ExpertTable table, uint64_t hidden, uint64_t intermediate, uint32_t bf16,
    float* __restrict__ activation) {
    const uint32_t expert = blockIdx.y;
    const uint32_t lane = threadIdx.x % kLanes;
    const uint64_t row = static_cast<uint64_t>(blockIdx.x) * kRowsPerBlock + threadIdx.x / kLanes;
    const bool row_ok = row < intermediate;
    const uint64_t blocks = hidden / kBlock;
    const unsigned char* codes = table.gate_up_codes[expert];
    const unsigned char* scales = table.gate_up_scales[expert];
    const bool vector_codes = reinterpret_cast<uintptr_t>(codes) % 8u == 0u;
    const bool vector_input = reinterpret_cast<uintptr_t>(input) % 16u == 0u;
    const float ts = table.gate_up_tensor_scale[expert][0];
    const uint64_t gate_row = row_ok ? row : 0u;
    const uint64_t up_row = gate_row + intermediate;
    const float gate_partial = e2m1_lane_partial(input, codes + gate_row * (hidden / 2u), scales + gate_row * blocks,
                                                 ts, blocks, lane, vector_codes, vector_input);
    const float up_partial = e2m1_lane_partial(input, codes + up_row * (hidden / 2u), scales + up_row * blocks, ts,
                                               blocks, lane, vector_codes, vector_input);
    const float gate = atlas_q4_round(e2m1_row_sum(gate_partial), bf16);
    const float up = atlas_q4_round(e2m1_row_sum(up_partial), bf16);
    if (lane == 0u && row_ok) {
        activation[static_cast<uint64_t>(expert) * intermediate + row] =
            atlas_q4_round(__fmul_rn(atlas_q4_round(atlas_q4_silu(gate), bf16), up), bf16);
    }
}

// Launch 2: grid ceil(hidden / 16). Eight threads own one output row j; for each expert in order they
// compute the down row j over that expert's activation, and add r(c * w) into the row's accumulator
// (kept in registers, from +0.0), which every thread of the row holds identically; lane 0 writes it.
__global__ __launch_bounds__(kThreads) void packed_experts_down_accumulate(
    const float* __restrict__ activation, ExpertTable table, uint32_t experts, uint64_t hidden,
    uint64_t intermediate, uint32_t bf16, float* __restrict__ output) {
    const uint32_t lane = threadIdx.x % kLanes;
    const uint64_t row = static_cast<uint64_t>(blockIdx.x) * kRowsPerBlock + threadIdx.x / kLanes;
    const bool row_ok = row < hidden;
    const uint64_t blocks = intermediate / kBlock;
    const uint64_t safe_row = row_ok ? row : 0u;
    float accumulator = 0.0f;
    for (uint32_t expert = 0; expert < experts; ++expert) {
        const unsigned char* codes = table.down_codes[expert];
        const float* x = activation + static_cast<uint64_t>(expert) * intermediate;
        const float partial = e2m1_lane_partial(
            x, codes + safe_row * (intermediate / 2u), table.down_scales[expert] + safe_row * blocks,
            table.down_tensor_scale[expert][0], blocks, lane, reinterpret_cast<uintptr_t>(codes) % 8u == 0u,
            reinterpret_cast<uintptr_t>(x) % 16u == 0u);
        const float contribution = atlas_q4_round(e2m1_row_sum(partial), bf16);
        const float scaled = atlas_q4_round(__fmul_rn(contribution, table.weight[expert]), bf16);
        accumulator = atlas_q4_round(__fadd_rn(accumulator, scaled), bf16);
    }
    if (lane == 0u && row_ok) output[row] = accumulator;
}

// Launch 1 (wide): grid (ceil(intermediate / 16), experts), 256 threads = 16 (gate, up) row pairs.
template <uint32_t Bpt>
__global__ __launch_bounds__(kWideThreads) void packed_experts_gate_up_wide(
    const float* __restrict__ input, ExpertTable table, uint64_t hidden, uint64_t intermediate, uint32_t bf16,
    uint32_t scale_words, uint32_t vector_input, float* __restrict__ activation) {
    extern __shared__ __attribute__((aligned(16))) float shared[];
    const uint32_t expert = blockIdx.y;
    gate_up_wide_body<Bpt>(shared, input, table.gate_up_codes[expert], table.gate_up_scales[expert],
                           table.gate_up_tensor_scale[expert], hidden, intermediate, bf16, scale_words, vector_input,
                           activation + static_cast<uint64_t>(expert) * intermediate);
}

// Launch 2 (wide): grid ceil(hidden / (4 * kWidePasses)), one wave of four rows per expert. Each wave
// computes its expert's products for the block's rows, lane 0 of a row leaves r(r(c) * w) in shared
// memory, and one thread per row then adds the experts in order from +0.
template <uint32_t Bpt>
__global__ __launch_bounds__(512) void packed_experts_down_wide(
    const float* __restrict__ activation, ExpertTable table, uint32_t experts, uint64_t hidden,
    uint64_t intermediate, uint32_t bf16, uint32_t scale_words, uint32_t vector_input, float* __restrict__ output) {
    extern __shared__ __attribute__((aligned(16))) float shared[];
    const uint32_t expert = __builtin_amdgcn_readfirstlane(threadIdx.x / 32u);
    down_wide_body<Bpt>(shared, activation, table.down_codes[expert], table.down_scales[expert],
                        table.down_tensor_scale[expert], table.weight[expert], experts, hidden, intermediate, bf16,
                        scale_words, vector_input, output);
}

constexpr size_t kWideSharedLimit = 48u * 1024u;

// Smallest alignment (16, 4 or 1) shared by every pointer of one kind.
template <typename Select>
bool all_aligned(const ExpertTable& table, uint32_t experts, uint32_t alignment, Select select) {
    for (uint32_t e = 0; e < experts; ++e) {
        if (reinterpret_cast<uintptr_t>(select(table, e)) % alignment != 0u) return false;
    }
    return true;
}

template <uint32_t Bpt>
int32_t launch_gate_up_wide(const float* input, const ExpertTable& table, uint32_t experts, uint64_t hidden,
                            uint64_t intermediate, uint32_t bf16, float* activation) {
    const size_t shared = (8u * WideShape<Bpt>::input_stride + kWideThreads / 8u * WideShape<Bpt>::sum_stride) * 4u;
    if (shared > kWideSharedLimit) return -1;
    if (!all_aligned(table, experts, 16u, [](const ExpertTable& t, uint32_t e) { return t.gate_up_codes[e]; })) return -1;
    const uint32_t scale_words =
        all_aligned(table, experts, 4u, [](const ExpertTable& t, uint32_t e) { return t.gate_up_scales[e]; }) ? 1u : 0u;
    const uint32_t vector_input = reinterpret_cast<uintptr_t>(input) % 16u == 0u ? 1u : 0u;
    return ATLAS_HIP_LAUNCH(packed_experts_gate_up_wide<Bpt>,
                            dim3(static_cast<uint32_t>(atlas_ceil_div(intermediate, kWideThreads / 16u)), experts),
                            dim3(kWideThreads), shared, nullptr, input, table, hidden, intermediate, bf16,
                            scale_words, vector_input, activation);
}

template <uint32_t Bpt>
int32_t launch_down_wide(const float* activation, const ExpertTable& table, uint32_t experts, uint64_t hidden,
                         uint64_t intermediate, uint32_t bf16, float* output) {
    constexpr uint32_t rows = kWideRows * kWidePasses;
    const size_t shared =
        (experts * (8u * WideShape<Bpt>::input_stride + rows * WideShape<Bpt>::sum_stride) + experts * rows) * 4u;
    if (shared > kWideSharedLimit) return -1;
    if (!all_aligned(table, experts, 16u, [](const ExpertTable& t, uint32_t e) { return t.down_codes[e]; })) return -1;
    const uint32_t scale_words =
        all_aligned(table, experts, 4u, [](const ExpertTable& t, uint32_t e) { return t.down_scales[e]; }) ? 1u : 0u;
    const uint32_t vector_input = reinterpret_cast<uintptr_t>(activation) % 16u == 0u ? 1u : 0u;
    return ATLAS_HIP_LAUNCH(packed_experts_down_wide<Bpt>, dim3(static_cast<uint32_t>(atlas_ceil_div(hidden, rows))),
                            dim3(32u * experts), shared, nullptr, activation, table, experts, hidden, intermediate,
                            bf16, scale_words, vector_input, output);
}

// -1 means the wide path does not apply and the lane-per-thread kernels run instead.
int32_t launch_gate_up(const float* input, const ExpertTable& table, uint32_t experts, uint64_t hidden,
                       uint64_t intermediate, uint32_t bf16, float* activation) {
    int32_t status = -1;
    if (hidden % 128u == 0u) {
        switch (hidden / 128u) {
            case 4u: status = launch_gate_up_wide<4u>(input, table, experts, hidden, intermediate, bf16, activation); break;
            case 8u: status = launch_gate_up_wide<8u>(input, table, experts, hidden, intermediate, bf16, activation); break;
            case 16u: status = launch_gate_up_wide<16u>(input, table, experts, hidden, intermediate, bf16, activation); break;
            case 32u: status = launch_gate_up_wide<32u>(input, table, experts, hidden, intermediate, bf16, activation); break;
            default: break;
        }
    }
    if (status != -1) return status;
    return ATLAS_HIP_LAUNCH(packed_experts_gate_up,
                            dim3(static_cast<uint32_t>(atlas_ceil_div(intermediate, kRowsPerBlock)), experts),
                            dim3(kThreads), 0, nullptr, input, table, hidden, intermediate, bf16, activation);
}

int32_t launch_down(const float* activation, const ExpertTable& table, uint32_t experts, uint64_t hidden,
                    uint64_t intermediate, uint32_t bf16, float* output) {
    int32_t status = -1;
    if (intermediate % 128u == 0u) {
        switch (intermediate / 128u) {
            case 4u: status = launch_down_wide<4u>(activation, table, experts, hidden, intermediate, bf16, output); break;
            case 8u: status = launch_down_wide<8u>(activation, table, experts, hidden, intermediate, bf16, output); break;
            case 16u: status = launch_down_wide<16u>(activation, table, experts, hidden, intermediate, bf16, output); break;
            case 32u: status = launch_down_wide<32u>(activation, table, experts, hidden, intermediate, bf16, output); break;
            default: break;
        }
    }
    if (status != -1) return status;
    return ATLAS_HIP_LAUNCH(packed_experts_down_accumulate,
                            dim3(static_cast<uint32_t>(atlas_ceil_div(hidden, kRowsPerBlock))), dim3(kThreads), 0,
                            nullptr, activation, table, experts, hidden, intermediate, bf16, output);
}
}  // namespace

extern "C" int32_t atlas_hip_packed_routed_experts_v1(const void* input, uint64_t input_offset,
                                                      const AtlasHipPackedExpertV1* experts, const float* weights,
                                                      uint32_t expert_count, uint64_t hidden, uint64_t intermediate,
                                                      uint32_t bf16_rounding, void* activation,
                                                      uint64_t activation_offset, void* output,
                                                      uint64_t output_offset) {
    if (bf16_rounding > 1u || experts == nullptr || weights == nullptr || expert_count == 0u ||
        expert_count > kMaxExperts || hidden == 0u || intermediate == 0u || hidden % kBlock != 0u ||
        intermediate % kBlock != 0u || hidden > UINT64_MAX / (2u * intermediate) ||
        intermediate > UINT64_MAX / expert_count || !atlas_q4_valid_span(input, input_offset, hidden, 4u) ||
        !atlas_q4_valid_span(activation, activation_offset, intermediate * expert_count, 4u) ||
        !atlas_q4_valid_span(output, output_offset, hidden, 4u)) {
        return atlas_q4_invalid();
    }
    ExpertTable table = {};
    for (uint32_t e = 0; e < expert_count; ++e) {
        const AtlasHipPackedExpertV1& x = experts[e];
        if (!std::isfinite(weights[e]) ||
            !atlas_q4_valid_span(x.gate_up.codes, x.gate_up.codes_offset, 2u * intermediate * (hidden / 2u), 1u) ||
            !atlas_q4_valid_span(x.gate_up.scales, x.gate_up.scales_offset, 2u * intermediate * (hidden / kBlock),
                                 1u) ||
            !atlas_q4_valid_span(x.gate_up.tensor_scale, x.gate_up.tensor_scale_offset, 1u, 4u) ||
            !atlas_q4_valid_span(x.down.codes, x.down.codes_offset, hidden * (intermediate / 2u), 1u) ||
            !atlas_q4_valid_span(x.down.scales, x.down.scales_offset, hidden * (intermediate / kBlock), 1u) ||
            !atlas_q4_valid_span(x.down.tensor_scale, x.down.tensor_scale_offset, 1u, 4u)) {
            return atlas_q4_invalid();
        }
        table.gate_up_codes[e] = atlas_bytes_at(x.gate_up.codes, x.gate_up.codes_offset);
        table.gate_up_scales[e] = atlas_bytes_at(x.gate_up.scales, x.gate_up.scales_offset);
        table.gate_up_tensor_scale[e] = atlas_input_at(x.gate_up.tensor_scale, x.gate_up.tensor_scale_offset);
        table.down_codes[e] = atlas_bytes_at(x.down.codes, x.down.codes_offset);
        table.down_scales[e] = atlas_bytes_at(x.down.scales, x.down.scales_offset);
        table.down_tensor_scale[e] = atlas_input_at(x.down.tensor_scale, x.down.tensor_scale_offset);
        table.weight[e] = weights[e];
    }
    if (atlas_ceil_div(intermediate, kRowsPerBlock) > UINT32_MAX || atlas_ceil_div(hidden, kRowsPerBlock) > UINT32_MAX) {
        return atlas_q4_invalid();
    }
    float* act = atlas_output_at(activation, activation_offset);
    const float* in = atlas_input_at(input, input_offset);
    const int32_t first = launch_gate_up(in, table, expert_count, hidden, intermediate, bf16_rounding, act);
    if (first != 0) return first;
    return launch_down(act, table, expert_count, hidden, intermediate, bf16_rounding,
                       atlas_output_at(output, output_offset));
}
