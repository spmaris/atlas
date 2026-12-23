#include "atlas_hip_bridge.h"
#include "atlas_qwen4_common.h"
#include "atlas_qwen4_parallel.h"
#include "atlas_qwen4_tiled.h"

#pragma clang fp contract(off)

namespace {
constexpr uint32_t kMixThreads = 64u;
constexpr uint32_t kMixWindow = 8u;
constexpr uint64_t kMaxStreams = 16u;
constexpr uint32_t kMixRowsMax = 16u;

// Per-row pointers of a parallel mix over up to kMixRowsMax bundles; block row `blockIdx.y` serves row y.
struct MixRows {
    const float* x[kMixRowsMax];
    float* hn[kMixRowsMax];
    float* bottleneck[kMixRowsMax];
    float* inject[kMixRowsMax];
    float* mixed[kMixRowsMax];
    // A combine still to run into `x[0]` before the mix reads it (null `combine_x` means none; one row only).
    const float* combine_x;
    const float* combine_block;
    const float* combine_inject;
    uint32_t combine_bf16;
};
// Tile shape of the down launch (rows per block x threads per row x columns per tile), as swept for `tiled_linear`.
template <uint32_t Dtype>
constexpr uint32_t kMixTileRows = Dtype == 2u ? 16u : 32u;
template <uint32_t Dtype>
constexpr uint32_t kMixTileThreads = Dtype == 2u ? 256u : 128u;
template <uint32_t Dtype>
constexpr uint32_t kMixTileColumns = Dtype == 2u ? 512u : 128u;

// The mix runs as two launches (three on the unaligned fallback) sharing a device scratch laid out as
// `hn[width]` (the normed bundle, later the gated products' source) then `bottleneck[rank]`. Every chain
// is the CPU reference's plain left-to-right sum, one thread per chain.

// Each block forms every stream's inverse RMS (one thread per stream), then writes its slice of hn.
__global__ void mix_norm(const float* __restrict__ x, const unsigned char* __restrict__ norm, uint64_t streams,
                         uint64_t hidden, float epsilon, uint32_t dtype, uint32_t bf16, uint32_t vector,
                         float* __restrict__ hn) {
    __shared__ float inverse[kMaxStreams];
    if (threadIdx.x < streams) {
        const float* group = x + threadIdx.x * hidden;
        const float sum =
            atlas_q4_row_dot<1u, kMixWindow>(reinterpret_cast<const unsigned char*>(group), hidden, group, vector != 0u);
        inverse[threadIdx.x] = __fdiv_rn(1.0f, sqrtf(__fadd_rn(__fdiv_rn(sum, static_cast<float>(hidden)), epsilon)));
    }
    __syncthreads();
    const uint64_t width = streams * hidden;
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < width) {
        const float scaled = __fmul_rn(x[i], inverse[i / hidden]);
        hn[i] = atlas_q4_round(__fmul_rn(scaled, __fadd_rn(1.0f, atlas_q4_weight(norm, i, dtype))), bf16);
    }
}

// Rows `[0, rank)` are the down projection into the bottleneck, rows `[rank, rank + streams)` the
// optional inject projection. This one-thread-per-row form serves rows that are not 16-byte aligned.
template <uint32_t Dtype>
__global__ void mix_down_plain(const float* __restrict__ hn, const unsigned char* __restrict__ down,
                         const unsigned char* __restrict__ inject_weights, uint64_t streams, uint64_t width,
                         uint64_t rank, uint32_t bf16, uint32_t vector, float* __restrict__ bottleneck,
                         float* __restrict__ inject_out) {
    const uint64_t row = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t row_bytes = width * (Dtype == 2u ? 2u : 4u);
    const float count = static_cast<float>(streams);
    if (row < rank) {
        const float sum = atlas_q4_row_dot<Dtype, kMixWindow>(down + row * row_bytes, width, hn, vector != 0u);
        const float scaled = atlas_q4_round(__fdiv_rn(atlas_q4_round(sum, bf16), count), bf16);
        bottleneck[row] = atlas_q4_round(atlas_q4_silu(scaled), bf16);
    } else if (inject_weights != nullptr && row < rank + streams) {
        const uint64_t s = row - rank;
        const float sum = atlas_q4_row_dot<Dtype, kMixWindow>(inject_weights + s * row_bytes, width, hn, vector != 0u);
        const float scaled = atlas_q4_round(__fdiv_rn(atlas_q4_round(sum, bf16), count), bf16);
        inject_out[s] = atlas_q4_round(__fmul_rn(2.0f, atlas_q4_round(atlas_q4_sigmoid(scaled), bf16)), bf16);
    }
}

// The same rows through the tiled scheme: one launch walks the down rows, then the inject rows. Each block
// first forms every stream's inverse RMS exactly as `mix_norm` does and feeds the tiles the normed bundle
// `hn[c]` computed on load; the blocks also write their disjoint slices of hn to the scratch for `mix_up`.
template <uint32_t Dtype>
__global__ __launch_bounds__(kMixTileThreads<Dtype>) void mix_down(
    const float* __restrict__ x, const unsigned char* __restrict__ norm, const unsigned char* __restrict__ down,
    const unsigned char* __restrict__ inject_weights, uint64_t streams, uint64_t hidden, uint64_t rank, float epsilon,
    uint32_t bf16, uint32_t vector, float* __restrict__ hn, float* __restrict__ bottleneck,
    float* __restrict__ inject_out, const MixRows rows, const float* __restrict__ down_scales, uint64_t int8_rank,
    uint32_t tile_blocks) {
    if (gridDim.y > 1u) {
        x = rows.x[blockIdx.y];
        hn = rows.hn[blockIdx.y];
        bottleneck = rows.bottleneck[blockIdx.y];
        inject_out = rows.inject[blockIdx.y];
    }
    __shared__ float inverse[kMaxStreams];
    if (threadIdx.x < streams) {
        const float* group = x + threadIdx.x * hidden;
        const float sum =
            atlas_q4_row_dot<1u, kMixWindow>(reinterpret_cast<const unsigned char*>(group), hidden, group, vector != 0u);
        inverse[threadIdx.x] = __fdiv_rn(1.0f, sqrtf(__fadd_rn(__fdiv_rn(sum, static_cast<float>(hidden)), epsilon)));
    }
    __syncthreads();
    const uint64_t width = streams * hidden;
    const float* inv = inverse;
    auto normed = [=](uint64_t i) {
        const float scaled = __fmul_rn(x[i], inv[i / hidden]);
        return atlas_q4_round(__fmul_rn(scaled, __fadd_rn(1.0f, atlas_q4_weight(norm, i, Dtype))), bf16);
    };
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < width; i += stride) {
        hn[i] = normed(i);
    }
    const float count = static_cast<float>(streams);
    if (blockIdx.x >= tile_blocks) {
        // Blocks past the tiles take the int8 down rows, one team each, in the parallel order over `normed`.
        constexpr uint32_t teams = kMixTileThreads<Dtype> / kSummationLanes;
        const uint32_t lane = threadIdx.x % kSummationLanes;
        const uint64_t row = static_cast<uint64_t>(blockIdx.x - tile_blocks) * teams + threadIdx.x / kSummationLanes;
        const uint64_t at = row < int8_rank ? row : int8_rank - 1u;
        const float sum = team_sum<kSummationLanes, kMixTileThreads<Dtype>>(
            team_partial<3u, kSummationLanes, 4u>(down + at * width, width, normed, lane, true));
        if (lane != 0u || row >= int8_rank) return;
        const float scaled =
            atlas_q4_round(__fdiv_rn(atlas_q4_round(atlas_q4_scaled<3u>(sum, down_scales, row), bf16), count), bf16);
        bottleneck[row] = atlas_q4_round(atlas_q4_silu(scaled), bf16);
        return;
    }
    const Chunk* down_chunks = reinterpret_cast<const Chunk*>(down);
    const Chunk* inject_chunks = reinterpret_cast<const Chunk*>(inject_weights);
    const uint64_t per_row = width / (Dtype == 2u ? 8u : 4u);
    tiled_rows_from<Dtype, kMixTileRows<Dtype>, kMixTileThreads<Dtype> / kMixTileRows<Dtype>, kMixTileColumns<Dtype>>(
        normed, width, rank + (inject_weights != nullptr ? streams : 0u),
        static_cast<uint64_t>(blockIdx.x) * kMixTileRows<Dtype>, static_cast<uint64_t>(gridDim.x) * kMixTileRows<Dtype>,
        [=](uint64_t row) { return row < rank ? down_chunks + row * per_row : inject_chunks + (row - rank) * per_row; },
        [=](uint64_t row, float sum) {
            const float scaled = atlas_q4_round(__fdiv_rn(atlas_q4_round(sum, bf16), count), bf16);
            if (row < rank) {
                bottleneck[row] = atlas_q4_round(atlas_q4_silu(scaled), bf16);
            } else {
                inject_out[row - rank] =
                    atlas_q4_round(__fmul_rn(2.0f, atlas_q4_round(atlas_q4_sigmoid(scaled), bf16)), bf16);
            }
        });
}

// Thread `j` gates column `j` of every stream (up row `s * hidden + j` against the bottleneck) and
// averages the gated products over the streams in stream order.
template <uint32_t Dtype>
__global__ void mix_up(const float* __restrict__ hn, const float* __restrict__ bottleneck,
                       const unsigned char* __restrict__ up, uint64_t streams, uint64_t hidden, uint64_t rank,
                       uint32_t bf16, uint32_t vector, float* __restrict__ mixed, const MixRows rows) {
    if (gridDim.y > 1u) {
        hn = rows.hn[blockIdx.y];
        bottleneck = rows.bottleneck[blockIdx.y];
        mixed = rows.mixed[blockIdx.y];
    }
    const uint64_t j = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (j >= hidden) return;
    const uint64_t row_bytes = rank * (Dtype == 2u ? 2u : 4u);
    float accumulator = 0.0f;
    for (uint64_t s = 0; s < streams; ++s) {
        const uint64_t row = s * hidden + j;
        const float sum = atlas_q4_row_dot<Dtype, kMixWindow>(up + row * row_bytes, rank, bottleneck, vector != 0u);
        const float gate = atlas_q4_round(atlas_q4_sigmoid(atlas_q4_round(sum, bf16)), bf16);
        accumulator = __fadd_rn(accumulator, atlas_q4_round(__fmul_rn(gate, hn[row]), bf16));
    }
    mixed[j] = atlas_q4_round(__fdiv_rn(accumulator, static_cast<float>(streams)), bf16);
}

#include "atlas_qwen4_hyper_parallel.inc"
#include "atlas_qwen4_hyper_plain.inc"
#include "atlas_qwen4_hyper_chunk.inc"

// `count` > 1 bundles share each launch through `rows` (grid row y serves bundle y); the vector path only.
// Int8 down and up matrices (`down_scales` given) always take the parallel order; the norm and inject stay plain.
template <uint32_t Dtype>
int32_t launch_mix(const MixRows& rows, uint32_t count, const unsigned char* norm, const unsigned char* down,
                   const unsigned char* up, const unsigned char* inject_weights, uint64_t streams, uint64_t hidden,
                   uint64_t rank, float epsilon, uint32_t bf16, const float* down_scales, const float* up_scales) {
    constexpr uint64_t element = Dtype == 2u ? 2u : 4u;
    const bool int8 = down_scales != nullptr;
    const float* x = rows.x[0];
    float* inject_out = rows.inject[0];
    float* scratch = rows.hn[0];
    float* mixed = rows.mixed[0];
    const uint64_t width = streams * hidden;
    float* hn = scratch;
    float* bottleneck = scratch + width;
    uint32_t x_vector = 1u;
    for (uint32_t r = 0; r < count; ++r) {
        if (!atlas_q4_vector_rows(rows.x[r], hidden, 4u)) x_vector = 0u;
    }
    const uint32_t down_vector = (int8 || atlas_q4_vector_rows(down, width, element)) &&
                                 (inject_weights == nullptr || atlas_q4_vector_rows(inject_weights, width, element));
    // On the int8 path these launches only form hn and the inject rows.
    const uint64_t plain_rank = int8 ? 0u : rank;
    const uint64_t down_rows = plain_rank + (inject_weights != nullptr ? streams : 0u);
    const uint64_t down_blocks = down_rows == 0u ? 1u : atlas_q4_grid(down_rows, kMixTileRows<Dtype>);
    // A single bundle's int8 down rows ride in extra blocks of the same launch (aligned code rows only).
    const bool fused = int8 && count == 1u && down_vector != 0u && rank > 0u && atlas_q4_vector_rows(down, width, 1u);
    const uint64_t int8_blocks = fused ? atlas_q4_grid(rank, kMixTileThreads<Dtype> / kSummationLanes) : 0u;
    int32_t status;
    if (down_vector != 0u) {
        status = ATLAS_HIP_LAUNCH(mix_down<Dtype>, dim3(static_cast<uint32_t>(down_blocks + int8_blocks), count),
                                  dim3(kMixTileThreads<Dtype>), 0, nullptr, x, norm, down, inject_weights, streams,
                                  hidden, plain_rank, epsilon, bf16, x_vector, hn, bottleneck, inject_out, rows,
                                  down_scales, fused ? rank : 0u, static_cast<uint32_t>(down_blocks));
    } else {
        if (count != 1u) return atlas_q4_invalid();
        // Unaligned weights: the norm and the one-thread-per-row down projection run separately.
        status = ATLAS_HIP_LAUNCH(mix_norm, dim3(atlas_q4_grid(width, atlas_q4_threads)), dim3(atlas_q4_threads), 0,
                                  nullptr, x, norm, streams, hidden, epsilon, Dtype, bf16, x_vector, hn);
        if (status != 0) return status;
        if (down_rows != 0u) {
            status = ATLAS_HIP_LAUNCH(mix_down_plain<Dtype>, dim3(atlas_q4_grid(down_rows, kMixThreads)),
                                      dim3(kMixThreads), 0, nullptr, hn, down, inject_weights, streams, width,
                                      plain_rank, bf16, 0u, bottleneck, inject_out);
        }
    }
    if (status != 0) return status;
    if (fused) return launch_mix_up_parallel<3u>(rows, count, up, up_scales, streams, hidden, rank, bf16);
    if (int8) {
        return launch_mix_tail_parallel<Dtype, 3u>(rows, count, down, down_scales, up, up_scales, nullptr, streams,
                                                   hidden, rank, bf16);
    }
    const uint32_t up_vector = atlas_q4_vector_rows(up, rank, element);
    return ATLAS_HIP_LAUNCH(mix_up<Dtype>, dim3(atlas_q4_grid(hidden, kMixThreads), count), dim3(kMixThreads), 0,
                            nullptr, hn, bottleneck, up, streams, hidden, rank, bf16, up_vector, mixed, rows);
}

}  // namespace

// The combine a one-row mix runs first into its input bundle.
struct PendingCombine {
    const float* x;
    const float* block;
    const float* inject;
    uint32_t bf16;
};

static int32_t mix_rows_impl(
    const void* const* streams_data, const uint64_t* streams_offsets, const void* norm, uint64_t norm_offset,
    const void* down, uint64_t down_offset, const void* up, uint64_t up_offset, const void* down_scales,
    uint64_t down_scales_offset, const void* up_scales, uint64_t up_scales_offset, const void* inject_weights,
    uint64_t inject_weights_offset, void* const* inject_outputs, const uint64_t* inject_output_offsets,
    void* const* mixed, const uint64_t* mixed_offsets, uint32_t used, uint64_t streams, uint64_t hidden,
    uint64_t rank, float epsilon, uint32_t dtype, uint32_t bf16_rounding, void* scratch, uint64_t scratch_bytes,
    uint32_t parallel, const PendingCombine* combine) {
    const uint64_t element = dtype == 2u ? 2u : 4u;
    // Int8 down and up come together: both scale vectors or neither.
    const bool int8 = down_scales != nullptr;
    const uint64_t matrix_element = int8 ? 1u : element;
    if ((dtype != 1u && dtype != 2u) || bf16_rounding > 1u || streams == 0u || streams > kMaxStreams ||
        hidden == 0u || rank == 0u || hidden > UINT64_MAX / streams || !atlas_positive_finite(epsilon) ||
        streams_data == nullptr || streams_offsets == nullptr || mixed == nullptr || mixed_offsets == nullptr ||
        (inject_weights == nullptr) != (inject_outputs == nullptr) || scratch == nullptr || parallel > 1u ||
        used == 0u || int8 != (up_scales != nullptr)) {
        return atlas_q4_invalid();
    }
    const uint64_t width = streams * hidden;
    // Parallel rows share launches, each row with its own scratch; sequential rows run one after another.
    const uint64_t rows_at_once = used < kMixRowsMax ? used : kMixRowsMax;
    if (width > UINT64_MAX / rank || width + rank > scratch_bytes / 4u / rows_at_once ||
        !atlas_q4_valid_span(norm, norm_offset, width, element) ||
        !atlas_q4_valid_span(down, down_offset, rank * width, matrix_element) ||
        !atlas_q4_valid_span(up, up_offset, rank * width, matrix_element) ||
        ((parallel != 0u || int8) && width > UINT32_MAX) ||
        (int8 && (!atlas_q4_valid_span(down_scales, down_scales_offset, rank, 4u) ||
                  !atlas_q4_valid_span(up_scales, up_scales_offset, width, 4u))) ||
        (inject_weights != nullptr &&
         !atlas_q4_valid_span(inject_weights, inject_weights_offset, streams * width, element))) {
        return atlas_q4_invalid();
    }
    const unsigned char* norm_bytes = atlas_bytes_at(norm, norm_offset);
    const unsigned char* down_bytes = atlas_bytes_at(down, down_offset);
    const unsigned char* up_bytes = atlas_bytes_at(up, up_offset);
    const unsigned char* inject_bytes =
        inject_weights != nullptr ? atlas_bytes_at(inject_weights, inject_weights_offset) : nullptr;
    const float* down_scale_values = int8 ? atlas_input_at(down_scales, down_scales_offset) : nullptr;
    const float* up_scale_values = int8 ? atlas_input_at(up_scales, up_scales_offset) : nullptr;
    const bool seq_vector = (int8 || atlas_q4_vector_rows(down_bytes, width, element)) &&
                            (inject_bytes == nullptr || atlas_q4_vector_rows(inject_bytes, width, element));
    if (parallel != 0u && int8 && combine == nullptr &&
        mix_chunk_taken(used, streams, hidden, rank, down_bytes, up_bytes)) {
        const uint32_t most = used < kMixChunkRows ? used : kMixChunkRows;
        if (width + rank > scratch_bytes / 4u / most) return atlas_q4_invalid();
        // Every bundle is checked before the first launch.
        for (uint32_t n = 0; n < used; ++n) {
            if (!atlas_q4_valid_span(streams_data[n], streams_offsets[n], width, 4u) ||
                !atlas_q4_valid_span(mixed[n], mixed_offsets[n], hidden, 4u) ||
                (inject_outputs != nullptr &&
                 !atlas_q4_valid_span(inject_outputs[n], inject_output_offsets[n], streams, 4u))) {
                return atlas_q4_invalid();
            }
        }
        for (uint32_t start = 0; start < used; start += kMixChunkRows) {
            const uint32_t count = used - start < kMixChunkRows ? used - start : kMixChunkRows;
            MixChunk table = {};
            for (uint32_t r = 0; r < count; ++r) {
                const uint32_t n = start + r;
                table.x[r] = atlas_input_at(streams_data[n], streams_offsets[n]);
                table.inject[r] = inject_outputs != nullptr
                                      ? atlas_output_at(inject_outputs[n], inject_output_offsets[n])
                                      : nullptr;
                table.mixed[r] = atlas_output_at(mixed[n], mixed_offsets[n]);
            }
            const int32_t status = launch_mix_chunk(table, count, norm_bytes, down_bytes, down_scale_values, up_bytes,
                                                    up_scale_values, inject_bytes, hidden, rank, epsilon, dtype,
                                                    bf16_rounding, static_cast<float*>(scratch));
            if (status != 0) return status;
        }
        return 0;
    }
    for (uint32_t start = 0; start < used; start += static_cast<uint32_t>(rows_at_once)) {
        const uint32_t count = used - start < rows_at_once ? used - start : static_cast<uint32_t>(rows_at_once);
        MixRows rows = {};
        for (uint32_t r = 0; r < count; ++r) {
            const uint32_t n = start + r;
            if (!atlas_q4_valid_span(streams_data[n], streams_offsets[n], width, 4u) ||
                !atlas_q4_valid_span(mixed[n], mixed_offsets[n], hidden, 4u) ||
                (inject_outputs != nullptr &&
                 !atlas_q4_valid_span(inject_outputs[n], inject_output_offsets[n], streams, 4u))) {
                return atlas_q4_invalid();
            }
            rows.x[r] = atlas_input_at(streams_data[n], streams_offsets[n]);
            rows.hn[r] = static_cast<float*>(scratch) + r * (width + rank);
            rows.bottleneck[r] = rows.hn[r] + width;
            rows.inject[r] = inject_outputs != nullptr ? atlas_output_at(inject_outputs[n], inject_output_offsets[n])
                                                       : nullptr;
            rows.mixed[r] = atlas_output_at(mixed[n], mixed_offsets[n]);
        }
        int32_t status = 0;
        if (combine != nullptr) {
            rows.combine_x = combine->x;
            rows.combine_block = combine->block;
            rows.combine_inject = combine->inject;
            rows.combine_bf16 = combine->bf16;
        }
        if (parallel == 0u) {
            bool chained = false;
            status = launch_mix_chain_plain_if_taken(rows, count, dtype, seq_vector, norm_bytes, down_bytes, up_bytes,
                                                     inject_bytes, streams, hidden, rank, epsilon, bf16_rounding,
                                                     down_scale_values, up_scale_values, chained);
            if (status != 0) return status;
            if (chained) continue;
            if (rows.combine_x != nullptr) {
                // Only the one-launch chains fold the combine in.
                status = launch_pending_combine(rows, hidden, width);
                if (status != 0) return status;
                rows.combine_x = nullptr;
            }
        }
        if (parallel != 0u) {
            status = dtype == 2u ? launch_mix_parallel<2u>(rows, count, norm_bytes, down_bytes, up_bytes,
                                                           inject_bytes, streams, hidden, rank, epsilon, bf16_rounding, down_scale_values, up_scale_values)
                                 : launch_mix_parallel<1u>(rows, count, norm_bytes, down_bytes, up_bytes,
                                                           inject_bytes, streams, hidden, rank, epsilon, bf16_rounding, down_scale_values, up_scale_values);
        } else if (!seq_vector) {
            // Unaligned weights: one bundle per launch sequence.
            for (uint32_t r = 0; r < count && status == 0; ++r) {
                MixRows one = {};
                one.x[0] = rows.x[r];
                one.hn[0] = rows.hn[r];
                one.bottleneck[0] = rows.bottleneck[r];
                one.inject[0] = rows.inject[r];
                one.mixed[0] = rows.mixed[r];
                status = dtype == 2u ? launch_mix<2u>(one, 1u, norm_bytes, down_bytes, up_bytes, inject_bytes, streams,
                                                      hidden, rank, epsilon, bf16_rounding, down_scale_values,
                                                      up_scale_values)
                                     : launch_mix<1u>(one, 1u, norm_bytes, down_bytes, up_bytes, inject_bytes, streams,
                                                      hidden, rank, epsilon, bf16_rounding, down_scale_values,
                                                      up_scale_values);
            }
        } else {
            status = dtype == 2u ? launch_mix<2u>(rows, count, norm_bytes, down_bytes, up_bytes, inject_bytes, streams,
                                                  hidden, rank, epsilon, bf16_rounding, down_scale_values,
                                                  up_scale_values)
                                 : launch_mix<1u>(rows, count, norm_bytes, down_bytes, up_bytes, inject_bytes, streams,
                                                  hidden, rank, epsilon, bf16_rounding, down_scale_values,
                                                  up_scale_values);
        }
        if (status != 0) return status;
    }
    return 0;
}

extern "C" int32_t atlas_hip_low_rank_hyper_mix_rows_v1(
    const void* const* streams_data, const uint64_t* streams_offsets, const void* norm, uint64_t norm_offset,
    const void* down, uint64_t down_offset, const void* up, uint64_t up_offset, const void* down_scales,
    uint64_t down_scales_offset, const void* up_scales, uint64_t up_scales_offset, const void* inject_weights,
    uint64_t inject_weights_offset, void* const* inject_outputs, const uint64_t* inject_output_offsets,
    void* const* mixed, const uint64_t* mixed_offsets, uint32_t used, uint64_t streams, uint64_t hidden,
    uint64_t rank, float epsilon, uint32_t dtype, uint32_t bf16_rounding, void* scratch, uint64_t scratch_bytes,
    uint32_t parallel) {
    return mix_rows_impl(streams_data, streams_offsets, norm, norm_offset, down, down_offset, up, up_offset,
                         down_scales, down_scales_offset, up_scales, up_scales_offset, inject_weights,
                         inject_weights_offset, inject_outputs, inject_output_offsets, mixed, mixed_offsets, used,
                         streams, hidden, rank, epsilon, dtype, bf16_rounding, scratch, scratch_bytes, parallel,
                         nullptr);
}

extern "C" int32_t atlas_hip_low_rank_hyper_mix_v1(
    const void* streams_data, uint64_t streams_offset, const void* norm, uint64_t norm_offset, const void* down,
    uint64_t down_offset, const void* up, uint64_t up_offset, const void* down_scales, uint64_t down_scales_offset,
    const void* up_scales, uint64_t up_scales_offset, const void* inject_weights,
    uint64_t inject_weights_offset, void* inject_output, uint64_t inject_output_offset, uint64_t streams,
    uint64_t hidden, uint64_t rank, float epsilon, uint32_t dtype, uint32_t bf16_rounding, void* scratch,
    uint64_t scratch_bytes, void* mixed, uint64_t mixed_offset, uint32_t parallel) {
    if ((inject_weights == nullptr) != (inject_output == nullptr)) return atlas_q4_invalid();
    return atlas_hip_low_rank_hyper_mix_rows_v1(
        &streams_data, &streams_offset, norm, norm_offset, down, down_offset, up, up_offset, down_scales,
        down_scales_offset, up_scales, up_scales_offset, inject_weights,
        inject_weights_offset, inject_output != nullptr ? &inject_output : nullptr, &inject_output_offset, &mixed,
        &mixed_offset, 1u, streams, hidden, rank, epsilon, dtype, bf16_rounding, scratch, scratch_bytes, parallel);
}

extern "C" int32_t atlas_hip_low_rank_hyper_combine_v1(const void* streams_data, uint64_t streams_offset,
                                                       const void* block, uint64_t block_offset, const void* inject,
                                                       uint64_t inject_offset, uint64_t streams, uint64_t hidden,
                                                       uint32_t bf16_rounding, void* output,
                                                       uint64_t output_offset) {
    if (bf16_rounding > 1u || streams == 0u || hidden == 0u || streams > UINT64_MAX / hidden) {
        return atlas_q4_invalid();
    }
    const uint64_t width = streams * hidden;
    if (!atlas_q4_valid_span(streams_data, streams_offset, width, 4u) ||
        !atlas_q4_valid_span(block, block_offset, hidden, 4u) ||
        !atlas_q4_valid_span(inject, inject_offset, streams, 4u) ||
        !atlas_q4_valid_span(output, output_offset, width, 4u)) {
        return atlas_q4_invalid();
    }
    return ATLAS_HIP_FLOW(low_rank_combine, dim3(atlas_q4_grid(width, atlas_q4_threads)), dim3(atlas_q4_threads), 0,
                            nullptr, atlas_input_at(streams_data, streams_offset), atlas_input_at(block, block_offset),
                            atlas_input_at(inject, inject_offset), hidden, width, bf16_rounding,
                            atlas_output_at(output, output_offset));
}

extern "C" int32_t atlas_hip_low_rank_hyper_combine_mix_v1(
    const void* streams_data, uint64_t streams_offset, const void* block, uint64_t block_offset, const void* inject,
    uint64_t inject_offset, uint32_t combine_bf16, void* combined, uint64_t combined_offset, const void* norm,
    uint64_t norm_offset, const void* down, uint64_t down_offset, const void* up, uint64_t up_offset,
    const void* down_scales, uint64_t down_scales_offset, const void* up_scales, uint64_t up_scales_offset,
    const void* inject_weights, uint64_t inject_weights_offset, void* inject_output, uint64_t inject_output_offset,
    uint64_t streams, uint64_t hidden, uint64_t rank, float epsilon, uint32_t dtype, uint32_t bf16_rounding,
    void* scratch, uint64_t scratch_bytes, void* mixed, uint64_t mixed_offset, uint32_t parallel) {
    if (combine_bf16 > 1u || streams == 0u || hidden == 0u || streams > UINT64_MAX / hidden ||
        (inject_weights == nullptr) != (inject_output == nullptr)) {
        return atlas_q4_invalid();
    }
    const uint64_t width = streams * hidden;
    // The combined bundle is the mix's streams input, so its span is validated for both by the mix.
    if (!atlas_q4_valid_span(streams_data, streams_offset, width, 4u) ||
        !atlas_q4_valid_span(block, block_offset, hidden, 4u) ||
        !atlas_q4_valid_span(inject, inject_offset, streams, 4u) ||
        !atlas_q4_valid_span(combined, combined_offset, width, 4u)) {
        return atlas_q4_invalid();
    }
    const PendingCombine combine = {atlas_input_at(streams_data, streams_offset), atlas_input_at(block, block_offset),
                                    atlas_input_at(inject, inject_offset), combine_bf16};
    return mix_rows_impl(&combined, &combined_offset, norm, norm_offset, down, down_offset, up, up_offset,
                         down_scales, down_scales_offset, up_scales, up_scales_offset, inject_weights,
                         inject_weights_offset, inject_output != nullptr ? &inject_output : nullptr,
                         &inject_output_offset, &mixed, &mixed_offset, 1u, streams, hidden, rank, epsilon, dtype,
                         bf16_rounding, scratch, scratch_bytes, parallel, &combine);
}

namespace {
constexpr uint32_t kCombineRowsMax = 64u;

struct CombineRows {
    const float* x[kCombineRowsMax];
    const float* block[kCombineRowsMax];
    const float* inject[kCombineRowsMax];
    float* output[kCombineRowsMax];
};

// `low_rank_combine` of token blockIdx.y.
__global__ void low_rank_combine_rows(FlowGate gate, CombineRows table, uint64_t hidden, uint64_t n, uint32_t bf16) {
    atlas_flow_wait(gate);
    const uint32_t r = blockIdx.y;
    const float* x = table.x[r];
    const float* block = table.block[r];
    const float* inject = table.inject[r];
    float* output = table.output[r];
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
        const float scaled = atlas_q4_round(__fmul_rn(block[i % hidden], inject[i / hidden]), bf16);
        output[i] = atlas_q4_round(__fadd_rn(x[i], scaled), bf16);
    }
    atlas_flow_done(gate);
}
}  // namespace

extern "C" int32_t atlas_hip_low_rank_hyper_combine_rows_v1(const void* const* streams_data,
                                                            const uint64_t* streams_offsets, const void* const* blocks,
                                                            const uint64_t* block_offsets, const void* const* injects,
                                                            const uint64_t* inject_offsets, uint32_t rows,
                                                            uint64_t streams, uint64_t hidden, uint32_t bf16_rounding,
                                                            void* const* outputs, const uint64_t* output_offsets) {
    if (streams_data == nullptr || streams_offsets == nullptr || blocks == nullptr || block_offsets == nullptr ||
        injects == nullptr || inject_offsets == nullptr || outputs == nullptr || output_offsets == nullptr ||
        rows == 0u || bf16_rounding > 1u || streams == 0u || hidden == 0u || streams > UINT64_MAX / hidden) {
        return atlas_q4_invalid();
    }
    const uint64_t width = streams * hidden;
    for (uint32_t start = 0; start < rows; start += kCombineRowsMax) {
        const uint32_t used = rows - start < kCombineRowsMax ? rows - start : kCombineRowsMax;
        CombineRows table = {};
        for (uint32_t u = 0; u < used; ++u) {
            const uint32_t r = start + u;
            if (!atlas_q4_valid_span(streams_data[r], streams_offsets[r], width, 4u) ||
                !atlas_q4_valid_span(blocks[r], block_offsets[r], hidden, 4u) ||
                !atlas_q4_valid_span(injects[r], inject_offsets[r], streams, 4u) ||
                !atlas_q4_valid_span(outputs[r], output_offsets[r], width, 4u)) {
                return atlas_q4_invalid();
            }
            table.x[u] = atlas_input_at(streams_data[r], streams_offsets[r]);
            table.block[u] = atlas_input_at(blocks[r], block_offsets[r]);
            table.inject[u] = atlas_input_at(injects[r], inject_offsets[r]);
            table.output[u] = atlas_output_at(outputs[r], output_offsets[r]);
        }
        const int32_t status =
            ATLAS_HIP_FLOW(low_rank_combine_rows, dim3(atlas_q4_grid(width, atlas_q4_threads), used),
                             dim3(atlas_q4_threads), 0, nullptr, table, hidden, width, bf16_rounding);
        if (status != 0) return status;
    }
    return 0;
}

#include "atlas_qwen4_fast_mix.inc"
