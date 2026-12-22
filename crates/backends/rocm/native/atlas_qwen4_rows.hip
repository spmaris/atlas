#define ATLAS_Q4_NT_WEIGHTS 1
#include "atlas_hip_bridge.h"
#include "atlas_hip_block_dot.h"
#include "atlas_qwen4_common.h"
#include "atlas_qwen4_parallel.h"

#pragma clang fp contract(off)

// Many independent calls of one Qwen4 operation in one gated launch. Each call keeps the arithmetic and order of
// its single-call kernel (`rms` with BF16 rounding, `rounded_add`, `rounded_glu`, `rounded_weighted_accumulate`
// and `parallel_linear`), so every output is bit-equal to the call it stands for. Tables travel as kernel
// arguments; the entries split longer lists into several launches.
namespace {
constexpr uint32_t kRmsItems = 64u;
constexpr uint32_t kBinaryItems = 64u;
constexpr uint32_t kAccItems = 16u;
constexpr uint32_t kAccParts = 96u;
constexpr uint32_t kPairItems = 40u;
constexpr uint32_t kPairTeams = kParallelBlock / kSummationLanes;

struct RmsItem { const float* x; const unsigned char* w; float* y; };
struct RmsTable { RmsItem items[kRmsItems]; };
struct BinaryItem { const float* a; const float* b; float* y; };
struct BinaryTable { BinaryItem items[kBinaryItems]; };
struct AccItem { float* acc; uint32_t first; uint32_t count; };
struct AccPart { const float* c; float weight; };
struct AccTable { AccItem items[kAccItems]; AccPart parts[kAccParts]; };
struct PairItem {
    const float* input; const unsigned char* weights; const float* scales; float* output;
    uint64_t rows; uint32_t first_block; uint32_t vector;
};
struct PairTable { PairItem items[kPairItems]; uint32_t count; };

// `rms` of block `blockIdx.x`'s item, rounded to BF16 when `bf16` is set (the separate `bf16_round` pass).
__global__ void rms_rows(FlowGate gate, RmsTable table, uint64_t n, uint32_t dtype, float epsilon, uint32_t bf16) {
    atlas_flow_wait(gate);
    const RmsItem item = table.items[blockIdx.x];
    const float* x = item.x;
    const float sum = atlas_block_dot(n, [&](uint64_t k) { return __fmul_rn(x[k], x[k]); });
    const float scale = 1.0f / sqrtf(sum / static_cast<float>(n) + epsilon);
    for (uint64_t i = threadIdx.x; i < n; i += blockDim.x) {
        const float weight = dtype == 1u ? reinterpret_cast<const float*>(item.w)[i]
            : __uint_as_float(static_cast<uint32_t>(reinterpret_cast<const uint16_t*>(item.w)[i]) << 16u);
        item.y[i] = atlas_q4_round(__fmul_rn(__fmul_rn(x[i], scale), weight), bf16);
    }
    atlas_flow_done(gate);
}

// `rounded_add` (Glu = false) or `rounded_glu` (Glu = true) of item `blockIdx.y`.
template <bool Glu>
__global__ void rounded_rows(FlowGate gate, BinaryTable table, uint64_t n, uint32_t bf16) {
    atlas_flow_wait(gate);
    const BinaryItem item = table.items[blockIdx.y];
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
        item.y[i] = Glu ? glu_value(item.a[i], item.b[i], bf16) : atlas_q4_round(__fadd_rn(item.a[i], item.b[i]), bf16);
    }
    atlas_flow_done(gate);
}

// The `rounded_weighted_accumulate` calls of accumulator `blockIdx.y`, in table order, each element kept in a
// register between calls.
__global__ void weighted_accumulate_rows(FlowGate gate, AccTable table, uint64_t n, uint32_t bf16) {
    atlas_flow_wait(gate);
    const AccItem item = table.items[blockIdx.y];
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
        float acc = item.acc[i];
        for (uint32_t p = item.first; p < item.first + item.count; ++p) {
            const float scaled = atlas_q4_round(__fmul_rn(table.parts[p].c[i], table.parts[p].weight), bf16);
            acc = atlas_q4_round(__fadd_rn(acc, scaled), bf16);
        }
        item.acc[i] = acc;
    }
    atlas_flow_done(gate);
}

// `parallel_linear` of every item: the item's blocks start at `first_block`, and each team sums one row exactly
// as `parallel_linear` does, so a row's sum does not depend on which block forms it.
template <uint32_t Dtype>
__global__ __launch_bounds__(kParallelBlock) void parallel_linear_pairs(FlowGate gate, PairTable table,
                                                                         uint64_t columns, uint32_t bf16) {
    atlas_flow_wait(gate);
    uint32_t k = 0u;
    while (k + 1u < table.count && blockIdx.x >= table.items[k + 1u].first_block) ++k;
    const PairItem item = table.items[k];
    const uint32_t end = k + 1u < table.count ? table.items[k + 1u].first_block : gridDim.x;
    const uint64_t row_bytes = columns * atlas_q4_element(Dtype);
    parallel_rows_from<Dtype, kSummationLanes, kParallelBlock, kWindowOf<Dtype>>(
        PlainInput{item.input}, columns, item.rows, static_cast<uint64_t>(blockIdx.x - item.first_block) * kPairTeams,
        static_cast<uint64_t>(end - item.first_block) * kPairTeams, item.vector != 0u,
        [=](uint64_t row) { return item.weights + row * row_bytes; },
        [=](uint64_t row, float sum) { item.output[row] = atlas_q4_round(atlas_q4_scaled<Dtype>(sum, item.scales, row), bf16); });
    atlas_flow_done(gate);
}

bool present(const void* const* pointers, uint32_t count) {
    for (uint32_t i = 0; i < count; ++i) {
        if (pointers[i] == nullptr) return false;
    }
    return true;
}
}  // namespace

extern "C" int32_t atlas_hip_rms_rows_v1(const void* const* inputs, const uint64_t* input_offsets,
                                         const void* const* weights, const uint64_t* weight_offsets,
                                         void* const* outputs, const uint64_t* output_offsets, uint32_t count,
                                         uint64_t features, uint32_t dtype, float epsilon, uint32_t bf16_rounding) {
    if (inputs == nullptr || input_offsets == nullptr || weights == nullptr || weight_offsets == nullptr ||
        outputs == nullptr || output_offsets == nullptr || count == 0u || features == 0u || dtype < 1u ||
        dtype > 2u || bf16_rounding > 1u || !present(inputs, count) || !present(weights, count) ||
        !present(outputs, count)) {
        return atlas_q4_invalid();
    }
    for (uint32_t at = 0; at < count; at += kRmsItems) {
        const uint32_t used = count - at < kRmsItems ? count - at : kRmsItems;
        RmsTable table{};
        for (uint32_t i = 0; i < used; ++i) {
            table.items[i] = RmsItem{atlas_input_at(inputs[at + i], input_offsets[at + i]),
                                     atlas_bytes_at(weights[at + i], weight_offsets[at + i]),
                                     atlas_output_at(outputs[at + i], output_offsets[at + i])};
        }
        const int32_t status = ATLAS_HIP_FLOW(rms_rows, dim3(used), dim3(ATLAS_DOT_THREADS), 0, nullptr, table,
                                              features, dtype, epsilon, bf16_rounding);
        if (status != 0) return status;
    }
    return 0;
}

// `glu` 0 adds, 1 takes the GLU of each pair.
extern "C" int32_t atlas_hip_rounded_binary_rows_v1(uint32_t glu, const void* const* lefts,
                                                    const uint64_t* left_offsets, const void* const* rights,
                                                    const uint64_t* right_offsets, void* const* outputs,
                                                    const uint64_t* output_offsets, uint32_t count, uint64_t features,
                                                    uint32_t bf16_rounding) {
    if (glu > 1u || lefts == nullptr || left_offsets == nullptr || rights == nullptr || right_offsets == nullptr ||
        outputs == nullptr || output_offsets == nullptr || count == 0u || features == 0u || bf16_rounding > 1u ||
        !present(lefts, count) || !present(rights, count) || !present(outputs, count)) {
        return atlas_q4_invalid();
    }
    for (uint32_t at = 0; at < count; at += kBinaryItems) {
        const uint32_t used = count - at < kBinaryItems ? count - at : kBinaryItems;
        BinaryTable table{};
        for (uint32_t i = 0; i < used; ++i) {
            table.items[i] = BinaryItem{atlas_input_at(lefts[at + i], left_offsets[at + i]),
                                        atlas_input_at(rights[at + i], right_offsets[at + i]),
                                        atlas_output_at(outputs[at + i], output_offsets[at + i])};
        }
        const dim3 grid(atlas_q4_grid(features, atlas_q4_threads), used);
        const int32_t status = glu != 0u
            ? ATLAS_HIP_FLOW(rounded_rows<true>, grid, dim3(atlas_q4_threads), 0, nullptr, table, features, bf16_rounding)
            : ATLAS_HIP_FLOW(rounded_rows<false>, grid, dim3(atlas_q4_threads), 0, nullptr, table, features, bf16_rounding);
        if (status != 0) return status;
    }
    return 0;
}

// Accumulator `a` takes the next `counts[a]` contributions and weights in order.
extern "C" int32_t atlas_hip_rounded_weighted_accumulate_rows_v1(
    const void* const* contributions, const uint64_t* contribution_offsets, const float* weights,
    const uint32_t* counts, void* const* accumulators, const uint64_t* accumulator_offsets, uint32_t accumulator_count,
    uint64_t features, uint32_t bf16_rounding) {
    if (contributions == nullptr || contribution_offsets == nullptr || weights == nullptr || counts == nullptr ||
        accumulators == nullptr || accumulator_offsets == nullptr || accumulator_count == 0u || features == 0u ||
        bf16_rounding > 1u || !present(accumulators, accumulator_count)) {
        return atlas_q4_invalid();
    }
    uint64_t total = 0;
    for (uint32_t a = 0; a < accumulator_count; ++a) total += counts[a];
    for (uint64_t p = 0; p < total; ++p) {
        if (contributions[p] == nullptr || !std::isfinite(weights[p])) return atlas_q4_invalid();
    }
    AccTable table{};
    uint32_t items = 0, parts = 0;
    auto flush = [&]() -> int32_t {
        if (items == 0u) return 0;
        const int32_t status = ATLAS_HIP_FLOW(weighted_accumulate_rows, dim3(atlas_q4_grid(features, atlas_q4_threads), items),
                                              dim3(atlas_q4_threads), 0, nullptr, table, features, bf16_rounding);
        items = 0u;
        parts = 0u;
        return status;
    };
    uint64_t next = 0;
    for (uint32_t a = 0; a < accumulator_count; ++a) {
        float* acc = atlas_output_at(accumulators[a], accumulator_offsets[a]);
        uint32_t left = counts[a];
        while (left != 0u) {
            if (items == kAccItems || parts == kAccParts) {
                const int32_t status = flush();
                if (status != 0) return status;
            }
            const uint32_t take = left < kAccParts - parts ? left : kAccParts - parts;
            table.items[items++] = AccItem{acc, parts, take};
            for (uint32_t i = 0; i < take; ++i, ++next) {
                table.parts[parts++] = AccPart{atlas_input_at(contributions[next], contribution_offsets[next]), weights[next]};
            }
            left -= take;
            // A split accumulator's later calls must follow its earlier ones, so they start a new launch.
            if (left != 0u) {
                const int32_t status = flush();
                if (status != 0) return status;
            }
        }
    }
    return flush();
}

// The parallel-summation `atlas_hip_sequential_linear_v1` of every pair; the caller takes the sequential order
// (parallel = 0 with F32 or BF16 weights) one call at a time instead.
extern "C" int32_t atlas_hip_sequential_linear_pairs_v1(const void* const* inputs, const uint64_t* input_offsets,
                                                        const void* const* weights, const uint64_t* weight_offsets,
                                                        const void* const* scales, const uint64_t* scales_offsets,
                                                        const uint64_t* rows, void* const* outputs,
                                                        const uint64_t* output_offsets, uint32_t count,
                                                        uint64_t columns, uint32_t dtype, uint32_t bf16_rounding) {
    if (inputs == nullptr || input_offsets == nullptr || weights == nullptr || weight_offsets == nullptr ||
        scales == nullptr || scales_offsets == nullptr || rows == nullptr || outputs == nullptr ||
        output_offsets == nullptr || count == 0u || columns == 0u || dtype < 1u || dtype > 3u ||
        bf16_rounding > 1u || !present(inputs, count) || !present(weights, count) || !present(outputs, count)) {
        return atlas_q4_invalid();
    }
    const uint64_t element = atlas_q4_element(dtype);
    for (uint32_t at = 0; at < count;) {
        PairTable table{};
        uint64_t blocks = 0;
        uint32_t used = 0;
        while (at + used < count && used < kPairItems) {
            const uint32_t i = at + used;
            if (rows[i] == 0u || (dtype == 3u && scales[i] == nullptr)) return atlas_q4_invalid();
            const uint64_t need = atlas_ceil_div(rows[i], kPairTeams);
            if (blocks + need > atlas_max_grid) break;
            const unsigned char* w = atlas_bytes_at(weights[i], weight_offsets[i]);
            table.items[used] = PairItem{atlas_input_at(inputs[i], input_offsets[i]), w,
                                         dtype == 3u ? atlas_input_at(scales[i], scales_offsets[i]) : nullptr,
                                         atlas_output_at(outputs[i], output_offsets[i]), rows[i],
                                         static_cast<uint32_t>(blocks), atlas_q4_vector_rows(w, columns, element) ? 1u : 0u};
            blocks += need;
            ++used;
        }
        if (used == 0u) return atlas_q4_invalid();
        table.count = used;
        const dim3 grid(static_cast<uint32_t>(blocks));
        int32_t status = 0;
        if (dtype == 3u) {
            status = ATLAS_HIP_FLOW(parallel_linear_pairs<3u>, grid, dim3(kParallelBlock), 0, nullptr, table, columns, bf16_rounding);
        } else if (dtype == 2u) {
            status = ATLAS_HIP_FLOW(parallel_linear_pairs<2u>, grid, dim3(kParallelBlock), 0, nullptr, table, columns, bf16_rounding);
        } else {
            status = ATLAS_HIP_FLOW(parallel_linear_pairs<1u>, grid, dim3(kParallelBlock), 0, nullptr, table, columns, bf16_rounding);
        }
        if (status != 0) return status;
        at += used;
    }
    return 0;
}
