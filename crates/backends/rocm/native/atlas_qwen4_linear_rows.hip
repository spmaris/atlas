#define ATLAS_Q4_NT_WEIGHTS 1
#include "atlas_hip_bridge.h"
#include "atlas_qwen4_common.h"
#include "atlas_qwen4_parallel.h"
#include "atlas_qwen4_tiled.h"
#include "atlas_qwen4_wave_rows.h"
#include "atlas_qwen4_lane_rows.h"

#pragma clang fp contract(off)

// Compiled twice: once for up to 8 rows per launch and, with ATLAS_Q4_ROWS_WIDE set, once for up to 16 rows under
// entry names ending in `_wide`. The 8-row entries hand calls with more rows to the wide ones, so 8 or fewer rows
// keep the smaller kernels and more rows take one launch per 16.
#ifndef ATLAS_Q4_ROWS_WIDE
#define ATLAS_Q4_ROWS_WIDE 0
#endif
#if ATLAS_Q4_ROWS_WIDE
#define ATLAS_Q4_ROWS_ENTRY(name) name##_wide
#else
#define ATLAS_Q4_ROWS_ENTRY(name) name
extern "C" int32_t atlas_hip_sequential_linear_group_rows_v1_wide(const AtlasHipLinearSegmentV1* segments,
                                                                  uint32_t count, const void* const* inputs,
                                                                  const uint64_t* input_offsets, uint32_t used,
                                                                  uint64_t columns, uint32_t dtype,
                                                                  uint32_t bf16_rounding, uint32_t parallel);
extern "C" int32_t atlas_hip_glu_linear_gated_add_rows_v1_wide(
    const void* const* gates, const uint64_t* gate_offsets, const void* const* ups, const uint64_t* up_offsets,
    const void* weights, uint64_t weight_offset, const void* scales, uint64_t scales_offset, uint64_t columns,
    uint64_t rows, uint32_t dtype, uint32_t bf16_rounding, const void* const* bases, const uint64_t* base_offsets, const void* const* logits,
    const uint64_t* logit_offsets, void* const* outputs, const uint64_t* output_offsets, uint32_t used,
    void* scratch, uint64_t scratch_bytes, uint32_t parallel);
#endif

// A grouped linear for up to kRowsMax input vectors: each weight is read once per launch and every output is
// the same chain as `atlas_hip_sequential_linear_group_v1` on that input alone.
namespace {
constexpr uint32_t kRowsMax = ATLAS_Q4_ROWS_WIDE ? 16u : 8u;
constexpr uint32_t kRowSegments = 8u;
// The most inputs the team kernels that read each weight once serve; more go to the wave kernels. BF16 rows take
// them up to kFewMax inputs; int8 rows up to kFewInt8Max (out_proj measured slower on them than on the wave kernel
// at eight inputs).
constexpr uint32_t kFewMax = 8u;
static_assert(kFewMax == 8u, "the few-input dispatch has kernels for 2 to 8 inputs");
constexpr uint32_t kFewInt8Max = 6u;
static_assert(kFewInt8Max <= kFewMax, "int8 rows take a subset of the few kernels");
constexpr uint32_t kTeams = kParallelBlock / kSummationLanes;

struct RowsSegment {
    const unsigned char* weights;
    const float* scales;
    float* outputs[kRowsMax];
    uint64_t rows;
    uint64_t first_block;
};

struct RowsTable {
    RowsSegment items[kRowSegments];
    const float* inputs[kRowsMax];
    uint32_t count;
    uint32_t used;
};

__device__ inline uint32_t segment_of(const RowsTable& table) {
    uint32_t index = 0u;
    for (uint32_t i = 1u; i < table.count; ++i) {
        if (blockIdx.x >= table.items[i].first_block) index = i;
    }
    return index;
}

// `team_partial` of an F32 vector row against `used` inputs at once, one accumulator per input.
template <uint32_t Dtype, uint32_t L, uint32_t U>
__device__ inline void team_partial_rows(const unsigned char* row, uint64_t columns, const float* const* inputs,
                                         uint32_t used, uint32_t lane, float (&acc)[kRowsMax]) {
    constexpr uint32_t per = Dtype == 2u ? 8u : 4u;
    constexpr uint32_t cpg = kSummationGroup / per;
    const uint64_t groups = (columns + kSummationGroup - 1u) / kSummationGroup;
    const Chunk* chunks = reinterpret_cast<const Chunk*>(row);
    const uint64_t count = columns / per;
#pragma unroll
    for (uint32_t n = 0; n < kRowsMax; ++n) acc[n] = 0.0f;
    for (uint64_t g = lane; g < groups; g += static_cast<uint64_t>(L) * U) {
        Chunk w[U][cpg];
#pragma unroll
        for (uint32_t u = 0; u < U; ++u) {
#pragma unroll
            for (uint32_t q = 0; q < cpg; ++q) {
                const uint64_t chunk = (g + static_cast<uint64_t>(u) * L) * cpg + q;
                w[u][q] = weight_load(chunks + (chunk < count ? chunk : count - 1u));
            }
        }
#pragma unroll
        for (uint32_t n = 0; n < kRowsMax; ++n) {
            if (n >= used) continue;
            const float* input = inputs[n];
            float x[U][kSummationGroup];
#pragma unroll
            for (uint32_t u = 0; u < U; ++u) {
#pragma unroll
                for (uint32_t q = 0; q < cpg; ++q) {
                    const uint64_t chunk = (g + static_cast<uint64_t>(u) * L) * cpg + q;
#pragma unroll
                    for (uint32_t i = 0; i < per; ++i) {
                        const uint64_t col = chunk * per + i;
                        x[u][q * per + i] = input[col < columns ? col : columns - 1u];
                    }
                }
            }
#pragma unroll
            for (uint32_t u = 0; u < U; ++u) {
#pragma unroll
                for (uint32_t q = 0; q < cpg; ++q) {
                    if ((g + static_cast<uint64_t>(u) * L) * cpg + q < count) {
                        acc[n] = atlas_q4_chunk_dot<Dtype>(acc[n], as_uint4(w[u][q]), x[u] + q * per);
                    }
                }
            }
        }
    }
}

template <uint32_t Dtype>
__device__ __forceinline__ void parallel_linear_group_rows_body(const RowsTable& table, uint64_t columns,
                                                                uint32_t bf16) {
    const RowsSegment& segment = table.items[segment_of(table)];
    const uint64_t row_bytes = columns * atlas_q4_element(Dtype);
    const uint32_t team = threadIdx.x / kSummationLanes;
    const uint32_t lane = threadIdx.x % kSummationLanes;
    const uint64_t step = static_cast<uint64_t>(gridDim.x) * kTeams;
    for (uint64_t row0 = (blockIdx.x - segment.first_block) * kTeams; row0 < segment.rows; row0 += step) {
        const uint64_t row = row0 + team;
        float acc[kRowsMax];
        team_partial_rows<Dtype, kSummationLanes, kParallelWindow>(
            segment.weights + (row < segment.rows ? row : segment.rows - 1u) * row_bytes, columns, table.inputs,
            table.used, lane, acc);
#pragma unroll
        for (uint32_t n = 0; n < kRowsMax; ++n) {
            if (n >= table.used) continue;
            const float sum = team_sum<kSummationLanes, kParallelBlock>(acc[n]);
            if (lane == 0u && row < segment.rows) {
                segment.outputs[n][row] = atlas_q4_round(atlas_q4_scaled<Dtype>(sum, segment.scales, row), bf16);
            }
        }
    }
}

template <uint32_t Dtype>
__global__ __launch_bounds__(kParallelBlock) void parallel_linear_group_rows(FlowGate gate, RowsTable table,
                                                                             uint64_t columns, uint32_t bf16) {
    atlas_flow_wait(gate);
    parallel_linear_group_rows_body<Dtype>(table, columns, bf16);
    atlas_flow_done(gate);
}

// `parallel_linear_group_rows` for int8 or BF16 vector rows against N (2 to kFewMax) inputs: the single-row team
// kernel shape (kTeams rows per block, a team of kSummationLanes per row) with the weights read once for all.
template <uint32_t Dtype, uint32_t N>
__global__ __launch_bounds__(kParallelBlock) void parallel_linear_group_few(FlowGate gate, RowsTable table,
                                                                            uint64_t columns, uint32_t bf16) {
    atlas_flow_wait(gate);
    const RowsSegment& segment = table.items[segment_of(table)];
    const uint64_t row_bytes = columns * atlas_q4_element(Dtype);
    parallel_rows_few<Dtype, kSummationLanes, kParallelBlock, kWindowOf<Dtype>, N>(
        table.inputs, columns, segment.rows, (blockIdx.x - segment.first_block) * kTeams,
        static_cast<uint64_t>(gridDim.x) * kTeams, [&](uint64_t row) { return segment.weights + row * row_bytes; },
        [&](uint32_t n, uint64_t row, float sum) {
            segment.outputs[n][row] = atlas_q4_round(atlas_q4_scaled<Dtype>(sum, segment.scales, row), bf16);
        });
    atlas_flow_done(gate);
}

// `parallel_linear_group_rows` for int8 or BF16 vector rows, a wave per kWaveRows rows.
template <uint32_t Dtype>
__device__ __forceinline__ void wave_linear_group_rows_body(const RowsTable& table, uint64_t columns, uint32_t bf16) {
    const RowsSegment& segment = table.items[segment_of(table)];
    const uint64_t row_bytes = columns * atlas_q4_element(Dtype);
    constexpr uint64_t rows = kWaveBlockRows<kRowsMax>;
    wave_rows_from<Dtype, kRowsMax>(
        table.inputs, table.used, columns, segment.rows, (blockIdx.x - segment.first_block) * rows,
        static_cast<uint64_t>(gridDim.x) * rows, [&](uint64_t row) { return segment.weights + row * row_bytes; },
        [&](uint32_t n, uint64_t row, float sum) {
            segment.outputs[n][row] = atlas_q4_round(atlas_q4_scaled<Dtype>(sum, segment.scales, row), bf16);
        });
}

template <uint32_t Dtype>
__global__ __launch_bounds__(kWaveBlock) void wave_linear_group_rows(FlowGate gate, RowsTable table, uint64_t columns,
                                                                     uint32_t bf16) {
    atlas_flow_wait(gate);
    wave_linear_group_rows_body<Dtype>(table, columns, bf16);
    atlas_flow_done(gate);
}

// `lane_rows_from` over the segment table for int8 rows of 512 CH columns: N inputs (the first `table.used` of them
// are stored), S waves and 32 rows per block. Takes a `FlowJoin` because the launch can open an overlapping lane.
template <uint32_t N, uint32_t S, uint32_t J, uint32_t CH>
__global__ __launch_bounds__(kLaneBlock<S>) void lane_linear_group_rows(FlowJoin gate, RowsTable table,
                                                                      uint64_t columns, uint32_t bf16) {
    atlas_flow_wait(gate);
    const RowsSegment& segment = table.items[segment_of(table)];
    lane_rows_from<3u, N, S, J, CH>(
        table.inputs, table.used, segment.rows, (blockIdx.x - segment.first_block) * 32ull,
        static_cast<uint64_t>(gridDim.x) * 32ull, [&](uint64_t row) { return segment.weights + row * columns; },
        [&](uint32_t n, uint64_t row, float sum) {
            segment.outputs[n][row] = atlas_q4_round(atlas_q4_scaled<3u>(sum, segment.scales, row), bf16);
        });
    atlas_flow_done(gate);
}

// `lane_linear_group_rows` for more than N inputs: block pairs 2b, 2b + 1 take the same 32 rows, the first for
// inputs 0..N-1 and the second for inputs N..used-1, so the second reads the weights from the cache.
// The weight loads are therefore plain ones: a non-temporal load asks the caches not to keep the line.
template <uint32_t N, uint32_t S, uint32_t J, uint32_t CH>
__global__ __launch_bounds__(kLaneBlock<S>) void lane_linear_group_rows_split(FlowGate gate, RowsTable table,
                                                                            uint64_t columns, uint32_t bf16) {
    atlas_flow_wait(gate);
    const uint32_t half = blockIdx.x & 1u;
    const uint32_t block = blockIdx.x >> 1u;
    uint32_t index = 0u;
    for (uint32_t i = 1u; i < table.count; ++i) {
        if (block >= table.items[i].first_block) index = i;
    }
    const RowsSegment& segment = table.items[index];
    const uint32_t base = half * N;
    const uint32_t used = half != 0u ? table.used - N : N;
    lane_rows_from<3u, N, S, J, CH, false>(
        table.inputs + base, used, segment.rows, (block - segment.first_block) * 32ull,
        static_cast<uint64_t>(gridDim.x >> 1u) * 32ull, [&](uint64_t row) { return segment.weights + row * columns; },
        [&](uint32_t n, uint64_t row, float sum) {
            segment.outputs[base + n][row] = atlas_q4_round(atlas_q4_scaled<3u>(sum, segment.scales, row), bf16);
        });
    atlas_flow_done(gate);
}

// `tiled_rows_from` for BF16 rows with R x kRowsMax summing threads: thread r + R n sums row r against input n.
// `input_at(n, column)` is column `column` of input n and `epilogue(n, row, sum)` takes a finished in-range sum.
template <uint32_t R, uint32_t H, uint32_t T, class InputAt, class Epilogue>
__device__ inline void tiled_rows_multi(const unsigned char* weights, uint64_t rows, uint64_t first_row,
                                        uint32_t used, uint64_t columns, InputAt input_at, Epilogue epilogue) {
    constexpr uint32_t per = 8u;
    constexpr uint32_t cpr = T / per;
    constexpr uint32_t threads = R * H;
    constexpr uint32_t cpt = cpr / H;
    constexpr uint32_t row_bytes = cpr * 16u + 16u;
    constexpr uint32_t xpt = (T * kRowsMax + threads - 1u) / threads;
    static_assert(cpr % H == 0u && cpr % kGroup == 0u && R * kRowsMax <= threads, "tile geometry");
    __shared__ __align__(16) unsigned char tile[2][R * row_bytes];
    __shared__ __align__(16) float xtile[2][kRowsMax * T];
    const uint64_t per_row = columns / per;
    const uint32_t tiles = static_cast<uint32_t>((per_row + cpr - 1u) / cpr);
    const uint32_t tid = threadIdx.x;
    const uint32_t mine_row = tid % R;
    const uint32_t mine_input = tid / R;
    const bool sums = mine_input < used;
    const Chunk* chunks = reinterpret_cast<const Chunk*>(weights);
    const uint64_t step = static_cast<uint64_t>(gridDim.x) * R;
    for (uint64_t row0 = first_row; row0 < rows; row0 += step) {
        const Chunk* row_base[cpt];
#pragma unroll
        for (uint32_t i = 0; i < cpt; ++i) {
            const uint64_t row = row0 + (tid + i * threads) / cpr;
            row_base[i] = chunks + (row < rows ? row : rows - 1u) * per_row;
        }
        Chunk staged[cpt];
        float xstaged[xpt];
        auto load = [&](uint32_t t) {
#pragma unroll
            for (uint32_t i = 0; i < xpt; ++i) {
                const uint32_t slot = (tid + i * threads) % (T * kRowsMax);
                const uint32_t n = slot / T;
                const uint64_t col = static_cast<uint64_t>(t) * T + slot % T;
                xstaged[i] = input_at(n < used ? n : 0u, col < columns ? col : columns - 1u);
            }
#pragma unroll
            for (uint32_t i = 0; i < cpt; ++i) {
                const uint64_t col = static_cast<uint64_t>(t) * cpr + (tid + i * threads) % cpr;
                staged[i] = weight_load(row_base[i] + (col < per_row ? col : per_row - 1u));
            }
        };
        float acc = 0.0f;
        load(0u);
        for (uint32_t t = 0; t < tiles; ++t) {
            const uint32_t buffer = t & 1u;
#pragma unroll
            for (uint32_t i = 0; i < xpt; ++i) xtile[buffer][(tid + i * threads) % (T * kRowsMax)] = xstaged[i];
#pragma unroll
            for (uint32_t i = 0; i < cpt; ++i) {
                const uint32_t q = tid + i * threads;
                *reinterpret_cast<Chunk*>(&tile[buffer][(q / cpr) * row_bytes + (q % cpr) * 16u]) = staged[i];
            }
            load(t + 1u < tiles ? t + 1u : t);
            lds_barrier();
            if (sums) {
                const uint64_t left = per_row - static_cast<uint64_t>(t) * cpr;
                const unsigned char* mine = &tile[buffer][mine_row * row_bytes];
                const float* x = &xtile[buffer][mine_input * T];
                const uint32_t end = left >= cpr ? cpr : static_cast<uint32_t>(left);
                for (uint32_t c = 0; c < end; ++c) {
                    acc = atlas_q4_chunk_dot<2u>(acc, as_uint4(*reinterpret_cast<const Chunk*>(mine + c * 16u)),
                                                 x + c * per);
                }
            }
        }
        if (sums && row0 + mine_row < rows) epilogue(mine_input, row0 + mine_row, acc);
        __syncthreads();
    }
}

template <uint32_t R, uint32_t H, uint32_t T>
__device__ __forceinline__ void tiled_linear_group_rows_body(const RowsTable& table, uint64_t columns, uint32_t bf16) {
    const RowsSegment& segment = table.items[segment_of(table)];
    tiled_rows_multi<R, H, T>(
        segment.weights, segment.rows, (blockIdx.x - segment.first_block) * R, table.used, columns,
        [&](uint32_t n, uint64_t col) { return table.inputs[n][col]; },
        [&](uint32_t n, uint64_t row, float sum) { segment.outputs[n][row] = atlas_q4_round(sum, bf16); });
}

template <uint32_t R, uint32_t H, uint32_t T>
__global__ __launch_bounds__(R* H) void tiled_linear_group_rows(FlowGate gate, RowsTable table, uint64_t columns,
                                                                uint32_t bf16) {
    atlas_flow_wait(gate);
    tiled_linear_group_rows_body<R, H, T>(table, columns, bf16);
    atlas_flow_done(gate);
}
}  // namespace

#include "atlas_qwen4_glu_rows.inc"
#if ATLAS_Q4_ROWS_WIDE
#include "atlas_qwen4_linear_rows_chunk.inc"
#endif

namespace {
// `parallel_linear_group_few` for `used` inputs: 2 to kFewMax of BF16 rows, 2 to kFewInt8Max of int8 rows.
template <uint32_t Dtype>
int32_t launch_group_few(uint32_t used, dim3 grid, const RowsTable& table, uint64_t columns, uint32_t bf16) {
    switch (used) {
        case 2u:
            return ATLAS_HIP_FLOW((parallel_linear_group_few<Dtype, 2u>), grid, dim3(kParallelBlock), 0, nullptr, table,
                                  columns, bf16);
        case 3u:
            return ATLAS_HIP_FLOW((parallel_linear_group_few<Dtype, 3u>), grid, dim3(kParallelBlock), 0, nullptr, table,
                                  columns, bf16);
        case 4u:
            return ATLAS_HIP_FLOW((parallel_linear_group_few<Dtype, 4u>), grid, dim3(kParallelBlock), 0, nullptr, table,
                                  columns, bf16);
        case 5u:
            return ATLAS_HIP_FLOW((parallel_linear_group_few<Dtype, 5u>), grid, dim3(kParallelBlock), 0, nullptr, table,
                                  columns, bf16);
        case 6u:
            return ATLAS_HIP_FLOW((parallel_linear_group_few<Dtype, 6u>), grid, dim3(kParallelBlock), 0, nullptr, table,
                                  columns, bf16);
        default:
            break;
    }
    // Int8 rows stop at kFewInt8Max inputs, so the seven- and eight-input forms exist for BF16 rows only.
    if constexpr (Dtype == 3u) {
        static_assert(kFewInt8Max == 6u, "int8 rows have team kernels for 2 to 6 inputs");
        return atlas_q4_invalid();
    } else {
        if (used == 7u) {
            return ATLAS_HIP_FLOW((parallel_linear_group_few<Dtype, 7u>), grid, dim3(kParallelBlock), 0, nullptr, table,
                                  columns, bf16);
        }
        return ATLAS_HIP_FLOW((parallel_linear_group_few<Dtype, 8u>), grid, dim3(kParallelBlock), 0, nullptr, table,
                              columns, bf16);
    }
}

int32_t linear_group_rows_batch(const AtlasHipLinearSegmentV1* segments, uint32_t count, const void* const* inputs,
                                const uint64_t* input_offsets, uint32_t used, uint64_t columns, uint32_t dtype,
                                uint32_t bf16_rounding, uint32_t parallel) {
    const uint64_t element = atlas_q4_element(dtype);
    if (dtype < 1u || dtype > 3u || bf16_rounding > 1u || parallel > 1u || columns == 0u ||
        segments == nullptr || inputs == nullptr || input_offsets == nullptr || count == 0u || used == 0u) {
        return atlas_q4_invalid();
    }
    if (dtype == 3u) parallel = 1u;
    bool grouped = used <= kRowsMax && count <= kRowSegments && (parallel != 0u || dtype == 2u);
    RowsTable table = {};
    table.count = count;
    table.used = used;
    uint64_t blocks = 0u;
    const bool wave = parallel != 0u && dtype != 1u;
    // Two to kFewMax inputs of BF16 rows and two to kFewInt8Max of int8 rows take the team kernel, which is cheaper
    // than the wave one for so few inputs (at four to eight inputs the small BF16 router and gate matrices ran 1.6 to
    // 2.6 times slower on the wave kernel, which leaves them one to eight blocks).
    // Three or more inputs of int8 rows of 2048 columns take the lane kernel, which loads each weight once for all
    // inputs and reads the inputs as scalars.
    // Inside an overlap region two inputs take it too: it has the `FlowJoin` without which the launch that opens the
    // side lane goes out ordered and waits for the main lane. Outside a region two inputs stay on the team kernel,
    // which is faster there for large matrices.
    const uint32_t lane_inputs = atlas_flow_region().open ? 2u : 3u;
    const bool split = ATLAS_Q4_ROWS_WIDE && used > 8u;
    // More than eight inputs of int8 rows of 4096 columns take the split lane kernel too: the wave kernel leaves
    // the card short of blocks there.
    const bool lane = wave && dtype == 3u && used >= lane_inputs &&
                      (((used <= 8u || split) && columns == 2048u) || (split && columns == 4096u));
    const bool pair = used >= 2u && used <= (dtype == 3u ? kFewInt8Max : kFewMax) && wave && !lane;
    const uint64_t rows_per_block =
        lane ? 32u : (pair ? kTeams : (wave ? kWaveBlockRows<kRowsMax> : (parallel != 0u ? kTeams : 16u)));
    for (uint32_t n = 0; n < used && grouped; ++n) {
        if (!atlas_q4_valid_span(inputs[n], input_offsets[n], columns, 4u)) return atlas_q4_invalid();
        table.inputs[n] = atlas_input_at(inputs[n], input_offsets[n]);
    }
    for (uint32_t i = 0; i < count && grouped; ++i) {
        const AtlasHipLinearSegmentV1& s = segments[i];
        if (s.rows == 0u || s.rows > UINT64_MAX / columns ||
            !atlas_q4_valid_span(s.weights, s.weights_offset, s.rows * columns, element) ||
            !atlas_q4_valid_scales(dtype, s.scales, s.scales_offset, s.rows)) {
            return atlas_q4_invalid();
        }
        const unsigned char* w = atlas_bytes_at(s.weights, s.weights_offset);
        grouped = atlas_q4_vector_rows(w, columns, element);
        table.items[i] = {w, dtype == 3u ? atlas_input_at(s.scales, s.scales_offset) : nullptr, {}, s.rows, blocks};
        for (uint32_t n = 0; n < used && grouped; ++n) {
            const AtlasHipLinearSegmentV1& o = segments[n * count + i];
            if (o.weights != s.weights || o.weights_offset != s.weights_offset || o.rows != s.rows ||
                o.scales != s.scales || o.scales_offset != s.scales_offset ||
                !atlas_q4_valid_span(o.output, o.output_offset, s.rows, 4u)) {
                return atlas_q4_invalid();
            }
            table.items[i].outputs[n] = atlas_output_at(o.output, o.output_offset);
        }
        blocks += atlas_ceil_div(s.rows, rows_per_block);
    }
    // One parallel segment strides over its rows, so its grid may stop at the limit.
    const bool strided = parallel != 0u && count == 1u;
    if (!grouped || (blocks > atlas_max_grid && !strided)) {
        // One grouped launch per input, as the per-row calls would.
        for (uint32_t n = 0; n < used; ++n) {
            const int32_t status =
                atlas_hip_sequential_linear_group_v1(inputs[n], input_offsets[n], segments + n * count, count, columns,
                                                     dtype, bf16_rounding, parallel);
            if (status != 0) return status;
        }
        return 0;
    }
    const dim3 grid(static_cast<uint32_t>(blocks < atlas_max_grid ? blocks : atlas_max_grid));
    if (lane) {
        if (used <= 4u) {
            return ATLAS_HIP_FLOW_JOIN((lane_linear_group_rows<4u, 32u, 2u, 4u>), grid, dim3(kLaneBlock<32u>), 0,
                                       nullptr, table, columns, bf16_rounding);
        }
        if (used <= 8u) {
            return ATLAS_HIP_FLOW_JOIN((lane_linear_group_rows<8u, 32u, 2u, 4u>), grid, dim3(kLaneBlock<32u>), 0,
                                       nullptr, table, columns, bf16_rounding);
        }
        const uint64_t pairs = blocks < atlas_max_grid / 2u ? blocks : atlas_max_grid / 2u;
        if (columns == 4096u) {
            return ATLAS_HIP_FLOW((lane_linear_group_rows_split<8u, 32u, 2u, 8u>),
                                  dim3(static_cast<uint32_t>(2u * pairs)), dim3(kLaneBlock<32u>), 0, nullptr, table,
                                  columns, bf16_rounding);
        }
        return ATLAS_HIP_FLOW((lane_linear_group_rows_split<8u, 32u, 2u, 4u>), dim3(static_cast<uint32_t>(2u * pairs)),
                              dim3(kLaneBlock<32u>), 0, nullptr, table, columns, bf16_rounding);
    }
    if (pair) {
        return dtype == 3u ? launch_group_few<3u>(used, grid, table, columns, bf16_rounding)
                           : launch_group_few<2u>(used, grid, table, columns, bf16_rounding);
    }
    if (wave && dtype == 3u) {
        return ATLAS_HIP_FLOW(wave_linear_group_rows<3u>, grid, dim3(kWaveBlock), 0, nullptr, table, columns,
                                bf16_rounding);
    }
    if (wave) {
        return ATLAS_HIP_FLOW(wave_linear_group_rows<2u>, grid, dim3(kWaveBlock), 0, nullptr, table, columns,
                                bf16_rounding);
    }
    if (parallel != 0u) {
        return ATLAS_HIP_FLOW(parallel_linear_group_rows<1u>, grid, dim3(kParallelBlock), 0, nullptr, table, columns,
                                bf16_rounding);
    }
    return ATLAS_HIP_FLOW((tiled_linear_group_rows<16, 16, 256>), grid, dim3(256), 0, nullptr, table, columns,
                            bf16_rounding);
}
}  // namespace

extern "C" int32_t ATLAS_Q4_ROWS_ENTRY(atlas_hip_sequential_linear_group_rows_v1)(
    const AtlasHipLinearSegmentV1* segments, uint32_t count, const void* const* inputs, const uint64_t* input_offsets,
    uint32_t used, uint64_t columns, uint32_t dtype, uint32_t bf16_rounding, uint32_t parallel) {
    if (segments == nullptr || inputs == nullptr || input_offsets == nullptr || used == 0u) return atlas_q4_invalid();
#if !ATLAS_Q4_ROWS_WIDE
    if (used > kRowsMax) {
        return atlas_hip_sequential_linear_group_rows_v1_wide(segments, count, inputs, input_offsets, used, columns,
                                                              dtype, bf16_rounding, parallel);
    }
#endif
    for (uint32_t start = 0, batch = 0; start < used; start += batch) {
#if ATLAS_Q4_ROWS_WIDE
        int32_t taken = 0;
        batch = launch_linear_group_chunk(segments + static_cast<uint64_t>(start) * count, count, inputs + start,
                                          input_offsets + start, used - start, columns, dtype, bf16_rounding, parallel,
                                          taken);
        if (taken != 0) return taken;
        if (batch != 0u) continue;
#endif
        batch = used - start < kRowsMax ? used - start : kRowsMax;
        const int32_t status =
            linear_group_rows_batch(segments + static_cast<uint64_t>(start) * count, count, inputs + start,
                                    input_offsets + start, batch, columns, dtype, bf16_rounding, parallel);
        if (status != 0) return status;
    }
    return 0;
}
