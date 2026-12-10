#include "atlas_hip_bridge.h"
#include "atlas_qwen4_e2m1.h"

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

// Launch 1 (wide): grid (ceil(intermediate / 16), experts), 256 threads = 16 (gate, up) row pairs.
template <uint32_t Bpt>
__global__ __launch_bounds__(kWideThreads) void packed_experts_gate_up_wide(
    const float* __restrict__ input, ExpertTable table, uint64_t hidden, uint64_t intermediate, uint32_t bf16,
    uint32_t scale_words, uint32_t vector_input, float* __restrict__ activation) {
    extern __shared__ __attribute__((aligned(16))) float shared[];
    float* staged = shared;
    float* sums = shared + 8u * WideShape<Bpt>::input_stride;
    const uint32_t expert = blockIdx.y;
    const uint32_t c = threadIdx.x & 7u;
    const uint32_t slot = threadIdx.x >> 3;  // row slot: even gate, odd up
    const bool up = (slot & 1u) != 0u;
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * (kWideThreads / 16u) + (slot >> 1);
    const bool row_ok = i < intermediate;
    const uint64_t row = (row_ok ? i : 0u) + (up ? intermediate : 0u);
    const unsigned char* codes = table.gate_up_codes[expert] + row * (hidden / 2u) + c * (8u * Bpt);
    uint4 code[Bpt / 2u];
#pragma unroll
    for (uint32_t q = 0; q < Bpt / 2u; ++q) code[q] = reinterpret_cast<const uint4*>(codes)[q];
    uint32_t scale[Bpt / 4u];
    load_scales<Bpt>(table.gate_up_scales[expert] + row * WideShape<Bpt>::blocks + c * Bpt, scale_words != 0u, scale);
    const float ts = table.gate_up_tensor_scale[expert][0];
    stage_input<Bpt>(staged, input, static_cast<uint32_t>(hidden), threadIdx.x, kWideThreads, vector_input != 0u);
    __syncthreads();
    float* row_sums = sums + slot * WideShape<Bpt>::sum_stride;
    row_block_sums<Bpt>(code, scale, ts, staged + c * WideShape<Bpt>::input_stride, row_sums + c * Bpt);
    __syncthreads();
    const float value = atlas_q4_round(lane_row_sum<Bpt>(row_sums, c), bf16);
    const float up_value = __shfl_down(value, 8, 32);
    if (!up && c == 0u && row_ok) {
        activation[static_cast<uint64_t>(expert) * intermediate + i] =
            atlas_q4_round(__fmul_rn(atlas_q4_round(atlas_q4_silu(value), bf16), up_value), bf16);
    }
}

// Launch 2 (wide): grid ceil(hidden / (4 * kWidePasses)), one wave of four rows per expert. Each wave
// computes its expert's products for the block's rows, lane 0 of a row leaves r(r(c) * w) in shared
// memory, and one thread per row then adds the experts in order from +0.
template <uint32_t Bpt>
__global__ __launch_bounds__(512) void packed_experts_down_wide(
    const float* __restrict__ activation, ExpertTable table, uint32_t experts, uint64_t hidden,
    uint64_t intermediate, uint32_t bf16, uint32_t scale_words, uint32_t vector_input, float* __restrict__ output) {
    constexpr uint32_t rows = kWideRows * kWidePasses;
    extern __shared__ __attribute__((aligned(16))) float shared[];
    constexpr uint32_t input_floats = 8u * WideShape<Bpt>::input_stride;
    constexpr uint32_t sums_floats = rows * WideShape<Bpt>::sum_stride;
    const uint32_t expert = __builtin_amdgcn_readfirstlane(threadIdx.x / 32u);
    float* staged = shared + expert * input_floats;
    float* sums = shared + experts * input_floats + expert * sums_floats;
    float* contribution = shared + experts * (input_floats + sums_floats);
    const uint32_t lane = threadIdx.x % 32u;
    const uint32_t c = lane & 7u;
    const uint32_t slot = lane >> 3;
    const unsigned char* codes = table.down_codes[expert];
    const unsigned char* scales = table.down_scales[expert];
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
    const float ts = table.down_tensor_scale[expert][0];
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
            contribution[expert * rows + local] = atlas_q4_round(__fmul_rn(contributed, table.weight[expert]), bf16);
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
