#include "atlas_hip_bridge.h"
#include "atlas_qwen4_common.h"
#include "atlas_qwen4_parallel.h"
#include "atlas_qwen4_tiled.h"

#pragma clang fp contract(off)

namespace {
constexpr uint32_t kMixThreads = 64u;
constexpr uint32_t kMixWindow = 8u;
constexpr uint64_t kMaxStreams = 16u;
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
    float* __restrict__ inject_out) {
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
    const Chunk* down_chunks = reinterpret_cast<const Chunk*>(down);
    const Chunk* inject_chunks = reinterpret_cast<const Chunk*>(inject_weights);
    const uint64_t per_row = width / (Dtype == 2u ? 8u : 4u);
    const float count = static_cast<float>(streams);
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
                       uint32_t bf16, uint32_t vector, float* __restrict__ mixed) {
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

template <uint32_t Dtype>
int32_t launch_mix(const float* x, const unsigned char* norm, const unsigned char* down, const unsigned char* up,
                   const unsigned char* inject_weights, float* inject_out, uint64_t streams, uint64_t hidden,
                   uint64_t rank, float epsilon, uint32_t bf16, float* scratch, float* mixed) {
    constexpr uint64_t element = Dtype == 2u ? 2u : 4u;
    const uint64_t width = streams * hidden;
    float* hn = scratch;
    float* bottleneck = scratch + width;
    const uint32_t x_vector = atlas_q4_vector_rows(x, hidden, 4u) ? 1u : 0u;
    const uint32_t down_vector = atlas_q4_vector_rows(down, width, element) &&
                                 (inject_weights == nullptr || atlas_q4_vector_rows(inject_weights, width, element));
    const uint64_t down_rows = rank + (inject_weights != nullptr ? streams : 0u);
    int32_t status;
    if (down_vector != 0u) {
        status = ATLAS_HIP_LAUNCH(mix_down<Dtype>, dim3(atlas_q4_grid(down_rows, kMixTileRows<Dtype>)),
                                  dim3(kMixTileThreads<Dtype>), 0, nullptr, x, norm, down, inject_weights, streams,
                                  hidden, rank, epsilon, bf16, x_vector, hn, bottleneck, inject_out);
    } else {
        // Unaligned weights: the norm and the one-thread-per-row down projection run separately.
        status = ATLAS_HIP_LAUNCH(mix_norm, dim3(atlas_q4_grid(width, atlas_q4_threads)), dim3(atlas_q4_threads), 0,
                                  nullptr, x, norm, streams, hidden, epsilon, Dtype, bf16, x_vector, hn);
        if (status != 0) return status;
        status = ATLAS_HIP_LAUNCH(mix_down_plain<Dtype>, dim3(atlas_q4_grid(down_rows, kMixThreads)),
                                  dim3(kMixThreads), 0, nullptr, hn, down, inject_weights, streams, width, rank, bf16,
                                  0u, bottleneck, inject_out);
    }
    if (status != 0) return status;
    const uint32_t up_vector = atlas_q4_vector_rows(up, rank, element);
    return ATLAS_HIP_LAUNCH(mix_up<Dtype>, dim3(atlas_q4_grid(hidden, kMixThreads)), dim3(kMixThreads), 0, nullptr,
                            hn, bottleneck, up, streams, hidden, rank, bf16, up_vector, mixed);
}

// ---- Parallel summation order. Every sum below is a row team's `team_partial` + `team_sum` (see
// atlas_qwen4_parallel.h); the 4-stream averages and everything elementwise stay as above.

constexpr uint32_t kMixTeams = kParallelBlock / kSummationLanes;
// The down launch gives every row its own block of one team and keeps more weight loads in flight per lane than the
// generic window: with 260 rows the lanes are the only parallelism there is to hide memory latency.
constexpr uint32_t kMixDownBlock = kSummationLanes;
constexpr uint32_t kMixDownWindow = 8u;
// Elements of the normed bundle one `mix_norm_parallel` block writes.
constexpr uint32_t kMixNormSlice = 256u;

// The normed bundle `hn` and, for the streams a block's slice touches, the inverse RMS (the sum of squares of a
// stream being one team's parallel sum of its values against themselves). Running it ahead of the down launch
// means the down rows read `hn` plainly instead of each recomputing it from `x` and the norm weights.
template <uint32_t Dtype>
__global__ __launch_bounds__(kParallelBlock) void mix_norm_parallel(
    const float* __restrict__ x, const unsigned char* __restrict__ norm, uint64_t streams, uint64_t hidden,
    float epsilon, uint32_t bf16, uint32_t x_vector, float* __restrict__ hn) {
    __shared__ float inverse[kMaxStreams];
    const uint64_t width = streams * hidden;
    const uint64_t begin = static_cast<uint64_t>(blockIdx.x) * kMixNormSlice;
    const uint64_t end = begin + kMixNormSlice < width ? begin + kMixNormSlice : width;
    const uint64_t first_stream = begin / hidden;
    const uint64_t last_stream = (end - 1u) / hidden;
    const uint32_t team = threadIdx.x / kSummationLanes;
    const uint32_t lane = threadIdx.x % kSummationLanes;
    for (uint64_t first = first_stream; first <= last_stream; first += kMixTeams) {
        const uint64_t s = first + team;
        const float* group = x + (s <= last_stream ? s : last_stream) * hidden;
        const float partial = team_partial<1u, kSummationLanes, kParallelWindow>(
            reinterpret_cast<const unsigned char*>(group), hidden, PlainInput{group}, lane, x_vector != 0u);
        const float sum = team_sum<kSummationLanes, kParallelBlock>(partial);
        if (lane == 0u && s <= last_stream) {
            inverse[s] = __fdiv_rn(1.0f, sqrtf(__fadd_rn(__fdiv_rn(sum, static_cast<float>(hidden)), epsilon)));
        }
    }
    __syncthreads();
    for (uint64_t i = begin + threadIdx.x; i < end; i += kParallelBlock) {
        const float scaled = __fmul_rn(x[i], inverse[i / hidden]);
        hn[i] = atlas_q4_round(__fmul_rn(scaled, __fadd_rn(1.0f, atlas_q4_weight(norm, i, Dtype))), bf16);
    }
}

// `mix_down` in the parallel order over the normed bundle `hn`: block `b` is one team that takes row `b` (a down
// row, then an inject row); `vector` says whether the down and inject rows are 16-byte aligned.
template <uint32_t Dtype>
__global__ __launch_bounds__(kMixDownBlock) void mix_down_parallel(
    const float* __restrict__ hn, const unsigned char* __restrict__ down,
    const unsigned char* __restrict__ inject_weights, uint64_t streams, uint64_t width, uint64_t rank, uint32_t bf16,
    uint32_t vector, float* __restrict__ bottleneck, float* __restrict__ inject_out) {
    const uint64_t row_bytes = width * (Dtype == 2u ? 2u : 4u);
    const float count = static_cast<float>(streams);
    parallel_rows_from<Dtype, kSummationLanes, kMixDownBlock, kMixDownWindow>(
        PlainInput{hn}, width, rank + (inject_weights != nullptr ? streams : 0u), blockIdx.x, gridDim.x, vector != 0u,
        [=](uint64_t row) { return row < rank ? down + row * row_bytes : inject_weights + (row - rank) * row_bytes; },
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

// `mix_up` in the parallel order, general shape: a team gates column `j` of every stream (one parallel sum per
// stream row) and averages the gated products over the streams in stream order.
template <uint32_t Dtype>
__global__ __launch_bounds__(kParallelBlock) void mix_up_parallel(
    const float* __restrict__ hn, const float* __restrict__ bottleneck, const unsigned char* __restrict__ up,
    uint64_t streams, uint64_t hidden, uint64_t rank, uint32_t bf16, uint32_t vector, float* __restrict__ mixed) {
    const uint32_t team = threadIdx.x / kSummationLanes;
    const uint32_t lane = threadIdx.x % kSummationLanes;
    const uint64_t row_bytes = rank * (Dtype == 2u ? 2u : 4u);
    const uint64_t step = static_cast<uint64_t>(gridDim.x) * kMixTeams;
    for (uint64_t first = static_cast<uint64_t>(blockIdx.x) * kMixTeams; first < hidden; first += step) {
        const uint64_t j = first + team;
        const uint64_t column = j < hidden ? j : hidden - 1u;
        float accumulator = 0.0f;
        for (uint64_t s = 0; s < streams; ++s) {
            const uint64_t row = s * hidden + column;
            const float partial = team_partial<Dtype, kSummationLanes, kParallelWindow>(
                up + row * row_bytes, rank, PlainInput{bottleneck}, lane, vector != 0u);
            const float sum = team_sum<kSummationLanes, kParallelBlock>(partial);
            const float gate = atlas_q4_round(atlas_q4_sigmoid(atlas_q4_round(sum, bf16)), bf16);
            accumulator = __fadd_rn(accumulator, atlas_q4_round(__fmul_rn(gate, hn[row]), bf16));
        }
        if (lane == 0u && j < hidden) mixed[j] = atlas_q4_round(__fdiv_rn(accumulator, static_cast<float>(streams)), bf16);
    }
}

// `mix_up` for rows of at most 32 groups (`rank` a multiple of 8 and at most 256, aligned rows). A row then
// reaches only the first 32 of the definition's 64 accumulators and the rest stay +0.0, which is never -0.0 and so
// leaves the tree's sums bit-for-bit unchanged: a 32-lane team (one wave) forms the same sum. Each wave gates one
// column, keeps its lane's bottleneck slice in registers across the streams, and issues the loads of
// `kUpStreamsInFlight` stream rows before it adds any of them.
constexpr uint32_t kUpStreamsInFlight = 4u;
constexpr uint32_t kUpBlock = 256u;

template <uint32_t Dtype>
__global__ __launch_bounds__(kUpBlock) void mix_up_short(const float* __restrict__ hn,
                                                         const float* __restrict__ bottleneck,
                                                         const unsigned char* __restrict__ up, uint64_t streams,
                                                         uint64_t hidden, uint64_t rank, uint32_t bf16,
                                                         float* __restrict__ mixed) {
    constexpr uint32_t per = Dtype == 2u ? 8u : 4u;
    constexpr uint32_t cpg = kSummationGroup / per;
    const uint64_t j = static_cast<uint64_t>(blockIdx.x) * (kUpBlock / 32u) + threadIdx.x / 32u;
    if (j >= hidden) return;  // whole waves only: a wave is one team and needs no barrier
    const uint32_t lane = threadIdx.x % 32u;
    const bool active = static_cast<uint64_t>(lane) * kSummationGroup < rank;
    const uint64_t row_bytes = rank * (Dtype == 2u ? 2u : 4u);
    float x[kSummationGroup];
    for (uint32_t i = 0; i < kSummationGroup; ++i) {
        x[i] = active ? bottleneck[lane * kSummationGroup + i] : 0.0f;
    }
    float accumulator = 0.0f;
    for (uint64_t first = 0; first < streams; first += kUpStreamsInFlight) {
        Chunk w[kUpStreamsInFlight][cpg];
#pragma unroll
        for (uint32_t u = 0; u < kUpStreamsInFlight; ++u) {
            const uint64_t s = first + u < streams ? first + u : streams - 1u;
            const Chunk* row = reinterpret_cast<const Chunk*>(up + (s * hidden + j) * row_bytes);
#pragma unroll
            for (uint32_t q = 0; q < cpg; ++q) w[u][q] = row[(active ? lane : 0u) * cpg + q];
        }
        float sums[kUpStreamsInFlight];
#pragma unroll
        for (uint32_t u = 0; u < kUpStreamsInFlight; ++u) {
            float partial = 0.0f;
            if (active) {
#pragma unroll
                for (uint32_t q = 0; q < cpg; ++q) {
                    partial = atlas_q4_chunk_dot<Dtype>(partial, as_uint4(w[u][q]), x + q * per);
                }
            }
            sums[u] = team_sum<32u, kUpBlock>(partial);
        }
        // Lane u forms stream u's gate (one double exp per wave); lane 0 sums in stream order.
        float mine = sums[0];
#pragma unroll
        for (uint32_t u = 1; u < kUpStreamsInFlight; ++u) mine = lane == u ? sums[u] : mine;
        const float gate_of_lane = atlas_q4_round(atlas_q4_sigmoid(atlas_q4_round(mine, bf16)), bf16);
#pragma unroll
        for (uint32_t u = 0; u < kUpStreamsInFlight; ++u) {
            const float gate = __shfl(gate_of_lane, static_cast<int>(u), 32);
            if (first + u >= streams) continue;
            accumulator = __fadd_rn(accumulator, atlas_q4_round(__fmul_rn(gate, hn[(first + u) * hidden + j]), bf16));
        }
    }
    if (lane == 0u) mixed[j] = atlas_q4_round(__fdiv_rn(accumulator, static_cast<float>(streams)), bf16);
}

template <uint32_t Dtype>
int32_t launch_mix_parallel(const float* x, const unsigned char* norm, const unsigned char* down,
                            const unsigned char* up, const unsigned char* inject_weights, float* inject_out,
                            uint64_t streams, uint64_t hidden, uint64_t rank, float epsilon, uint32_t bf16,
                            float* scratch, float* mixed) {
    constexpr uint64_t element = Dtype == 2u ? 2u : 4u;
    const uint64_t width = streams * hidden;
    float* hn = scratch;
    float* bottleneck = scratch + width;
    const uint32_t x_vector = atlas_q4_vector_rows(x, hidden, 4u) ? 1u : 0u;
    const uint32_t down_vector = atlas_q4_vector_rows(down, width, element) &&
                                 (inject_weights == nullptr || atlas_q4_vector_rows(inject_weights, width, element));
    const uint64_t down_rows = rank + (inject_weights != nullptr ? streams : 0u);
    int32_t status = ATLAS_HIP_LAUNCH(mix_norm_parallel<Dtype>, dim3(atlas_q4_grid(width, kMixNormSlice)),
                                      dim3(kParallelBlock), 0, nullptr, x, norm, streams, hidden, epsilon, bf16,
                                      x_vector, hn);
    if (status != 0) return status;
    status = ATLAS_HIP_LAUNCH(mix_down_parallel<Dtype>, dim3(static_cast<uint32_t>(down_rows)), dim3(kMixDownBlock), 0,
                              nullptr, hn, down, inject_weights, streams, width, rank, bf16, down_vector, bottleneck,
                              inject_out);
    if (status != 0) return status;
    const uint32_t up_vector = atlas_q4_vector_rows(up, rank, element);
    if (up_vector != 0u && rank % 8u == 0u && rank <= 32u * kSummationGroup) {
        return ATLAS_HIP_LAUNCH(mix_up_short<Dtype>, dim3(atlas_q4_grid(hidden, kUpBlock / 32u)), dim3(kUpBlock), 0,
                                nullptr, hn, bottleneck, up, streams, hidden, rank, bf16, mixed);
    }
    return ATLAS_HIP_LAUNCH(mix_up_parallel<Dtype>, dim3(atlas_q4_grid(hidden, kMixTeams)), dim3(kParallelBlock), 0,
                            nullptr, hn, bottleneck, up, streams, hidden, rank, bf16, up_vector, mixed);
}

__global__ void low_rank_combine(const float* x, const float* block, const float* inject, uint64_t hidden,
                                 uint64_t n, uint32_t bf16, float* output) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
        const float scaled = atlas_q4_round(__fmul_rn(block[i % hidden], inject[i / hidden]), bf16);
        output[i] = atlas_q4_round(__fadd_rn(x[i], scaled), bf16);
    }
}
}  // namespace

extern "C" int32_t atlas_hip_low_rank_hyper_mix_v1(
    const void* streams_data, uint64_t streams_offset, const void* norm, uint64_t norm_offset, const void* down,
    uint64_t down_offset, const void* up, uint64_t up_offset, const void* inject_weights,
    uint64_t inject_weights_offset, void* inject_output, uint64_t inject_output_offset, uint64_t streams,
    uint64_t hidden, uint64_t rank, float epsilon, uint32_t dtype, uint32_t bf16_rounding, void* scratch,
    uint64_t scratch_bytes, void* mixed, uint64_t mixed_offset, uint32_t parallel) {
    const uint64_t element = dtype == 2u ? 2u : 4u;
    if ((dtype != 1u && dtype != 2u) || bf16_rounding > 1u || streams == 0u || streams > kMaxStreams ||
        hidden == 0u || rank == 0u || hidden > UINT64_MAX / streams || !atlas_positive_finite(epsilon) ||
        (inject_weights == nullptr) != (inject_output == nullptr) || scratch == nullptr || parallel > 1u) {
        return atlas_q4_invalid();
    }
    const uint64_t width = streams * hidden;
    if (width > UINT64_MAX / rank || width + rank > scratch_bytes / 4u ||
        !atlas_q4_valid_span(streams_data, streams_offset, width, 4u) ||
        !atlas_q4_valid_span(norm, norm_offset, width, element) ||
        !atlas_q4_valid_span(down, down_offset, rank * width, element) ||
        !atlas_q4_valid_span(up, up_offset, rank * width, element) ||
        !atlas_q4_valid_span(mixed, mixed_offset, hidden, 4u)) {
        return atlas_q4_invalid();
    }
    const unsigned char* inject_bytes = nullptr;
    float* inject_out = nullptr;
    if (inject_weights != nullptr) {
        if (!atlas_q4_valid_span(inject_weights, inject_weights_offset, streams * width, element) ||
            !atlas_q4_valid_span(inject_output, inject_output_offset, streams, 4u)) {
            return atlas_q4_invalid();
        }
        inject_bytes = atlas_bytes_at(inject_weights, inject_weights_offset);
        inject_out = atlas_output_at(inject_output, inject_output_offset);
    }
    if (parallel != 0u) {
        if (width > UINT32_MAX) return atlas_q4_invalid();
        const unsigned char* const inject_arg = inject_bytes;
        if (dtype == 2u) {
            return launch_mix_parallel<2u>(atlas_input_at(streams_data, streams_offset),
                                           atlas_bytes_at(norm, norm_offset), atlas_bytes_at(down, down_offset),
                                           atlas_bytes_at(up, up_offset), inject_arg, inject_out, streams, hidden,
                                           rank, epsilon, bf16_rounding, static_cast<float*>(scratch),
                                           atlas_output_at(mixed, mixed_offset));
        }
        return launch_mix_parallel<1u>(atlas_input_at(streams_data, streams_offset),
                                       atlas_bytes_at(norm, norm_offset), atlas_bytes_at(down, down_offset),
                                       atlas_bytes_at(up, up_offset), inject_arg, inject_out, streams, hidden, rank,
                                       epsilon, bf16_rounding, static_cast<float*>(scratch),
                                       atlas_output_at(mixed, mixed_offset));
    }
    if (dtype == 2u) {
        return launch_mix<2u>(atlas_input_at(streams_data, streams_offset), atlas_bytes_at(norm, norm_offset),
                              atlas_bytes_at(down, down_offset), atlas_bytes_at(up, up_offset), inject_bytes,
                              inject_out, streams, hidden, rank, epsilon, bf16_rounding, static_cast<float*>(scratch),
                              atlas_output_at(mixed, mixed_offset));
    }
    return launch_mix<1u>(atlas_input_at(streams_data, streams_offset), atlas_bytes_at(norm, norm_offset),
                          atlas_bytes_at(down, down_offset), atlas_bytes_at(up, up_offset), inject_bytes, inject_out,
                          streams, hidden, rank, epsilon, bf16_rounding, static_cast<float*>(scratch),
                          atlas_output_at(mixed, mixed_offset));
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
    return ATLAS_HIP_LAUNCH(low_rank_combine, dim3(atlas_q4_grid(width, atlas_q4_threads)), dim3(atlas_q4_threads), 0,
                            nullptr, atlas_input_at(streams_data, streams_offset), atlas_input_at(block, block_offset),
                            atlas_input_at(inject, inject_offset), hidden, width, bf16_rounding,
                            atlas_output_at(output, output_offset));
}
