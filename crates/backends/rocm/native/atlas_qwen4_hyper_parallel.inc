// Parallel-summation hyper-connection mix kernels; included by atlas_qwen4_hyper.hip inside its anonymous
// namespace after the sequential kernels and `MixRows`.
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
template <uint32_t Dtype, uint32_t Threads>
__device__ __forceinline__ void mix_norm_block(const float* __restrict__ x, const unsigned char* __restrict__ norm,
                                      uint64_t streams, uint64_t hidden, float epsilon, uint32_t bf16,
                                      uint32_t x_vector, float* __restrict__ hn, uint32_t block) {
    constexpr uint32_t teams = Threads / kSummationLanes;
    __shared__ float inverse[kMaxStreams];
    const uint64_t width = streams * hidden;
    const uint64_t begin = static_cast<uint64_t>(block) * kMixNormSlice;
    const uint64_t end = begin + kMixNormSlice < width ? begin + kMixNormSlice : width;
    const uint64_t first_stream = begin / hidden;
    const uint64_t last_stream = (end - 1u) / hidden;
    const uint32_t team = threadIdx.x / kSummationLanes;
    const uint32_t lane = threadIdx.x % kSummationLanes;
    for (uint64_t first = first_stream; first <= last_stream; first += teams) {
        const uint64_t s = first + team;
        const float* group = x + (s <= last_stream ? s : last_stream) * hidden;
        const float partial = team_partial<1u, kSummationLanes, kParallelWindow>(
            reinterpret_cast<const unsigned char*>(group), hidden, PlainInput{group}, lane, x_vector != 0u);
        const float sum = team_sum<kSummationLanes, Threads>(partial);
        if (lane == 0u && s <= last_stream) {
            inverse[s] = __fdiv_rn(1.0f, sqrtf(__fadd_rn(__fdiv_rn(sum, static_cast<float>(hidden)), epsilon)));
        }
    }
    __syncthreads();
    for (uint64_t i = begin + threadIdx.x; i < end; i += Threads) {
        const float scaled = __fmul_rn(x[i], inverse[i / hidden]);
        hn[i] = atlas_q4_round(__fmul_rn(scaled, __fadd_rn(1.0f, atlas_q4_weight(norm, i, Dtype))), bf16);
    }
}

template <uint32_t Dtype>
__global__ __launch_bounds__(kParallelBlock) void mix_norm_parallel(
    FlowGate gate, const float* __restrict__ x, const unsigned char* __restrict__ norm, uint64_t streams, uint64_t hidden,
    float epsilon, uint32_t bf16, uint32_t x_vector, float* __restrict__ hn,
    const MixRows rows) {
    atlas_flow_wait(gate);
    x = rows.x[blockIdx.y];
    hn = rows.hn[blockIdx.y];
    mix_norm_block<Dtype, kParallelBlock>(x, norm, streams, hidden, epsilon, bf16, x_vector, hn, blockIdx.x);
    atlas_flow_done(gate);
}

// `mix_down` in the parallel order over the normed bundle `hn`: one team takes row `row` (a down row of weight
// dtype `DownW`, then an inject row of `Dtype`); the vector flags say which rows are 16-byte aligned. A row past the
// last still runs the sums (their barriers) on the last row and writes nothing.
template <uint32_t Dtype, uint32_t DownW, uint32_t Threads>
__device__ __forceinline__ void mix_down_row(const float* __restrict__ hn, const unsigned char* __restrict__ down,
                                    const float* __restrict__ down_scales,
                                    const unsigned char* __restrict__ inject_weights, uint64_t streams,
                                    uint64_t width, uint64_t rank, uint32_t bf16, uint32_t down_vector,
                                    uint32_t inject_vector, float* __restrict__ bottleneck,
                                    float* __restrict__ inject_out, uint64_t row, uint32_t lane,
                                    bool early = false, const uint2* ahead = nullptr,
                                    bool inject_early = false, const Chunk* inject_ahead = nullptr) {
    const uint64_t down_bytes = width * atlas_q4_element(DownW);
    const uint64_t inject_bytes = width * atlas_q4_element(Dtype);
    const float count = static_cast<float>(streams);
    const uint64_t total = rank + (inject_weights != nullptr ? streams : 0u);
    const uint64_t load = row < total ? row : total - 1u;
    // `early`: `ahead` holds the int8 down row's codes, loaded by the caller (`team_codes_ahead`), row below `rank`.
    const float partial =
        early ? team_partial_ahead<kSummationLanes, 4u>(ahead, width, PlainInput{hn}, lane)
        : inject_early ? team_partial_chunks_ahead<kSummationLanes, 4u>(inject_ahead, width, PlainInput{hn}, lane)
        : load < rank ? team_partial<DownW, kSummationLanes, (DownW == 3u ? 4u : kMixDownWindow)>(
                          down + load * down_bytes, width, PlainInput{hn}, lane, down_vector != 0u)
                    : team_partial<Dtype, kSummationLanes, kMixDownWindow>(
                          inject_weights + (load - rank) * inject_bytes, width, PlainInput{hn}, lane,
                          inject_vector != 0u);
    const float sum = team_sum<kSummationLanes, Threads>(partial);
    if (lane != 0u || row >= total) return;
    if (row < rank) {
        const float scaled =
            atlas_q4_round(__fdiv_rn(atlas_q4_round(atlas_q4_scaled<DownW>(sum, down_scales, row), bf16), count), bf16);
        bottleneck[row] = atlas_q4_round(atlas_q4_silu(scaled), bf16);
    } else {
        const float scaled = atlas_q4_round(__fdiv_rn(atlas_q4_round(sum, bf16), count), bf16);
        inject_out[row - rank] = atlas_q4_round(__fmul_rn(2.0f, atlas_q4_round(atlas_q4_sigmoid(scaled), bf16)), bf16);
    }
}

// Block `b` is one team that takes row `b`.
template <uint32_t Dtype, uint32_t DownW>
__global__ __launch_bounds__(kMixDownBlock) void mix_down_parallel(
    FlowGate gate, const float* __restrict__ hn, const unsigned char* __restrict__ down, const float* __restrict__ down_scales,
    const unsigned char* __restrict__ inject_weights, uint64_t streams, uint64_t width, uint64_t rank, uint32_t bf16,
    uint32_t down_vector, uint32_t inject_vector, float* __restrict__ bottleneck, float* __restrict__ inject_out,
    const MixRows rows) {
    atlas_flow_wait(gate);
    hn = rows.hn[blockIdx.y];
    bottleneck = rows.bottleneck[blockIdx.y];
    inject_out = rows.inject[blockIdx.y];
    const uint64_t total = rank + (inject_weights != nullptr ? streams : 0u);
    for (uint64_t row = blockIdx.x; row < total; row += gridDim.x) {
        mix_down_row<Dtype, DownW, kMixDownBlock>(hn, down, down_scales, inject_weights, streams, width, rank, bf16,
                                                  down_vector, inject_vector, bottleneck, inject_out, row,
                                                  threadIdx.x % kSummationLanes);
    }
    atlas_flow_done(gate);
}

// `R` int8 vector down rows `first`, `first + 1`, ... of one team: each row's lane accumulator takes exactly the
// adds of `team_partial<3, L, 4>` in the same order; the input groups are loaded once for the `R` rows.
template <uint32_t L, uint32_t R>
__device__ inline void team_partial_i8_rows(const unsigned char* first, uint64_t row_bytes, uint64_t columns,
                                            const float* __restrict__ input, uint32_t lane, float (&acc)[R]) {
    constexpr uint32_t U = 4u;
    const uint64_t groups = (columns + kSummationGroup - 1u) / kSummationGroup;
#pragma unroll
    for (uint32_t r = 0; r < R; ++r) acc[r] = 0.0f;
    for (uint64_t g = lane; g < groups; g += static_cast<uint64_t>(L) * U) {
        uint2 w[R][U];
        float x[U][kSummationGroup];
#pragma unroll
        for (uint32_t u = 0; u < U; ++u) {
            const uint64_t gi = g + static_cast<uint64_t>(u) * L;
            const uint64_t gc = gi < groups ? gi : groups - 1u;
#pragma unroll
            for (uint32_t r = 0; r < R; ++r) w[r][u] = reinterpret_cast<const uint2*>(first + r * row_bytes)[gc];
#pragma unroll
            for (uint32_t i = 0; i < kSummationGroup; ++i) x[u][i] = input[gc * kSummationGroup + i];
        }
#pragma unroll
        for (uint32_t u = 0; u < U; ++u) {
            if (g + static_cast<uint64_t>(u) * L < groups) {
#pragma unroll
                for (uint32_t r = 0; r < R; ++r) acc[r] = atlas_q4_i8_dot8(acc[r], w[r][u], x[u]);
            }
        }
    }
}

// Bundle counts from which int8 down rows go two per block (`mix_down_parallel_i8<Dtype, 2>`): below, one row per
// block is as fast or faster.
constexpr uint32_t kMixDownPairsFirst = 4u;

// `mix_down_parallel` for int8 vector down rows with `rank % R == 0`: block `b < rank / R` takes down rows
// `R * b` to `R * b + R - 1` (one pass over the input for all of them), later blocks one inject row each.
template <uint32_t Dtype, uint32_t R>
__global__ __launch_bounds__(kMixDownBlock) void mix_down_parallel_i8(
    FlowGate gate, const unsigned char* __restrict__ down, const float* __restrict__ down_scales,
    const unsigned char* __restrict__ inject_weights, uint64_t streams, uint64_t width, uint64_t rank, uint32_t bf16,
    uint32_t inject_vector, const MixRows rows) {
    atlas_flow_wait(gate);
    const float* hn = rows.hn[blockIdx.y];
    float* bottleneck = rows.bottleneck[blockIdx.y];
    float* inject_out = rows.inject[blockIdx.y];
    const uint32_t lane = threadIdx.x % kSummationLanes;
    const uint64_t groups_of_rows = rank / R;
    if (blockIdx.x < groups_of_rows) {
        const uint64_t first = static_cast<uint64_t>(blockIdx.x) * R;
        float acc[R];
        team_partial_i8_rows<kSummationLanes, R>(down + first * width, width, width, hn, lane, acc);
        const float count = static_cast<float>(streams);
#pragma unroll
        for (uint32_t r = 0; r < R; ++r) {
            const float sum = team_sum<kSummationLanes, kMixDownBlock>(acc[r]);
            if (lane == 0u) {
                const float scaled = atlas_q4_round(
                    __fdiv_rn(atlas_q4_round(atlas_q4_scaled<3u>(sum, down_scales, first + r), bf16), count), bf16);
                bottleneck[first + r] = atlas_q4_round(atlas_q4_silu(scaled), bf16);
            }
        }
    } else {
        mix_down_row<Dtype, 3u, kMixDownBlock>(hn, down, down_scales, inject_weights, streams, width, rank, bf16, 1u,
                                               inject_vector, bottleneck, inject_out,
                                               rank + (blockIdx.x - groups_of_rows), lane);
    }
    atlas_flow_done(gate);
}

// `mix_up` in the parallel order, general shape: a team gates column `j` of every stream (one parallel sum per
// stream row) and averages the gated products over the streams in stream order.
template <uint32_t UpW>
__global__ __launch_bounds__(kParallelBlock) void mix_up_parallel(
    const float* __restrict__ hn, const float* __restrict__ bottleneck, const unsigned char* __restrict__ up,
    const float* __restrict__ up_scales, uint64_t streams, uint64_t hidden, uint64_t rank, uint32_t bf16,
    uint32_t vector, float* __restrict__ mixed, const MixRows rows) {
    hn = rows.hn[blockIdx.y];
    bottleneck = rows.bottleneck[blockIdx.y];
    mixed = rows.mixed[blockIdx.y];
    const uint32_t team = threadIdx.x / kSummationLanes;
    const uint32_t lane = threadIdx.x % kSummationLanes;
    const uint64_t row_bytes = rank * atlas_q4_element(UpW);
    const uint64_t step = static_cast<uint64_t>(gridDim.x) * kMixTeams;
    for (uint64_t first = static_cast<uint64_t>(blockIdx.x) * kMixTeams; first < hidden; first += step) {
        const uint64_t j = first + team;
        const uint64_t column = j < hidden ? j : hidden - 1u;
        float accumulator = 0.0f;
        for (uint64_t s = 0; s < streams; ++s) {
            const uint64_t row = s * hidden + column;
            const float partial = team_partial<UpW, kSummationLanes, kWindowOf<UpW>>(
                up + row * row_bytes, rank, PlainInput{bottleneck}, lane, vector != 0u);
            const float sum = atlas_q4_scaled<UpW>(team_sum<kSummationLanes, kParallelBlock>(partial), up_scales, row);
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

template <uint32_t UpW>
__device__ __forceinline__ void mix_up_short_block(const float* __restrict__ hn, const float* __restrict__ bottleneck,
                                          const unsigned char* __restrict__ up, const float* __restrict__ up_scales,
                                          uint64_t streams, uint64_t hidden, uint64_t rank, uint32_t bf16,
                                          float* __restrict__ mixed, uint32_t block,
                                          bool early = false, const uint2* codes_ahead = nullptr,
                                          const float* scales_ahead = nullptr, bool hn_early = false,
                                          const float* hn_ahead = nullptr) {
    // `early`: the int8 codes and scales of the (at most kUpStreamsInFlight) streams are in the `*_ahead` arrays;
    // `hn_early` (only when streams <= kUpStreamsInFlight): `hn_ahead` holds hn of those streams at this column.
    // The caller passes its arrays unconditionally, so they stay in registers.
    constexpr uint32_t per = UpW == 2u ? 8u : 4u;
    constexpr uint32_t cpg = kSummationGroup / per;
    const uint64_t j = static_cast<uint64_t>(block) * (kUpBlock / 32u) + threadIdx.x / 32u;
    if (j >= hidden) return;  // whole waves only: a wave is one team and needs no barrier
    const uint32_t lane = threadIdx.x % 32u;
    const bool active = static_cast<uint64_t>(lane) * kSummationGroup < rank;
    const uint64_t row_bytes = rank * atlas_q4_element(UpW);
    float x[kSummationGroup];
    for (uint32_t i = 0; i < kSummationGroup; ++i) {
        x[i] = active ? bottleneck[lane * kSummationGroup + i] : 0.0f;
    }
    float accumulator = 0.0f;
    for (uint64_t first = 0; first < streams; first += kUpStreamsInFlight) {
        Chunk w[kUpStreamsInFlight][cpg];
        uint2 codes[kUpStreamsInFlight];
#pragma unroll
        for (uint32_t u = 0; u < kUpStreamsInFlight; ++u) {
            const uint64_t s = first + u < streams ? first + u : streams - 1u;
            const unsigned char* row = up + (s * hidden + j) * row_bytes;
            if constexpr (UpW == 3u) {
                codes[u] = early ? codes_ahead[u] : reinterpret_cast<const uint2*>(row)[active ? lane : 0u];
            } else {
#pragma unroll
                for (uint32_t q = 0; q < cpg; ++q) w[u][q] = reinterpret_cast<const Chunk*>(row)[(active ? lane : 0u) * cpg + q];
            }
        }
        float sums[kUpStreamsInFlight];
#pragma unroll
        for (uint32_t u = 0; u < kUpStreamsInFlight; ++u) {
            float partial = 0.0f;
            if (active) {
                if constexpr (UpW == 3u) {
                    partial = atlas_q4_i8_dot8(partial, codes[u], x);
                } else {
#pragma unroll
                    for (uint32_t q = 0; q < cpg; ++q) {
                        partial = atlas_q4_chunk_dot<UpW>(partial, as_uint4(w[u][q]), x + q * per);
                    }
                }
            }
            const uint64_t s = first + u < streams ? first + u : streams - 1u;
            const float sum = team_sum<32u, kUpBlock>(partial);
            sums[u] = early ? __fmul_rn(scales_ahead[u], sum) : atlas_q4_scaled<UpW>(sum, up_scales, s * hidden + j);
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
            const float h = hn_early ? hn_ahead[u] : hn[(first + u) * hidden + j];
            accumulator = __fadd_rn(accumulator, atlas_q4_round(__fmul_rn(gate, h), bf16));
        }
    }
    if (lane == 0u) mixed[j] = atlas_q4_round(__fdiv_rn(accumulator, static_cast<float>(streams)), bf16);
}

template <uint32_t UpW>
__global__ __launch_bounds__(kUpBlock) void mix_up_short(const float* __restrict__ hn,
                                                         const float* __restrict__ bottleneck,
                                                         const unsigned char* __restrict__ up,
                                                         const float* __restrict__ up_scales, uint64_t streams,
                                                         uint64_t hidden, uint64_t rank, uint32_t bf16,
                                                         float* __restrict__ mixed, const MixRows rows) {
    hn = rows.hn[blockIdx.y];
    bottleneck = rows.bottleneck[blockIdx.y];
    mixed = rows.mixed[blockIdx.y];
    mix_up_short_block<UpW>(hn, bottleneck, up, up_scales, streams, hidden, rank, bf16, mixed, blockIdx.x);
}

// `mix_up_short` for every row of the launch at once (`S` = 2, 4, 8 or 16 streams). A wave keeps its column's S
// stream rows in registers and reads each row's bottleneck from LDS. A pass takes 32 / S rows: lane l forms its
// partial of all 32 (row, stream) items as `mix_up_short` does, and a reduce-scatter leaves lane l the finished sum
// of item bitreverse5(l), so the wave gates 32 items with one double exp sequence.
template <uint32_t UpW, uint32_t S>
__device__ __forceinline__ void mix_up_rows_body(const unsigned char* __restrict__ up,
                                                 const float* __restrict__ up_scales, uint64_t hidden,
                                                 uint64_t rank, uint32_t bf16, uint32_t used, const MixRows& rows) {
    constexpr uint32_t P = 32u / S;
    static_assert(P * S == 32u && kUpBlock >= 32u * kSummationGroup, "streams divide the wave; one column per thread");
    __shared__ __align__(16) float xs[kMixRowsMax * 32u * kSummationGroup];
    constexpr uint32_t passes = (kMixRowsMax + P - 1u) / P;
    constexpr uint32_t chunks = UpW == 1u ? 2u : 1u;
    const uint32_t width = static_cast<uint32_t>(rank);
    const uint64_t j = static_cast<uint64_t>(blockIdx.x) * (kUpBlock / 32u) + threadIdx.x / 32u;
    const uint32_t lane = threadIdx.x % 32u;
    const bool active = lane * kSummationGroup < width;
    const uint32_t item = __builtin_bitreverse32(lane) >> 27u;
    const uint32_t stream = item % S;
    const uint64_t clamped = j < hidden ? j : hidden - 1u;
    const uint64_t column = stream * hidden + clamped;
    // Every global load (weights, bottlenecks, the gated `hn` values) is issued before the barrier.
    const uint64_t row_bytes = rank * atlas_q4_element(UpW);
    uint2 codes[S];
    Chunk raw[S][chunks];
#pragma unroll
    for (uint32_t s = 0; s < S; ++s) {
        const unsigned char* row = up + (s * hidden + clamped) * row_bytes;
        const uint32_t at = active ? lane : 0u;
        if constexpr (UpW == 3u) {
            codes[s] = reinterpret_cast<const uint2*>(row)[at];
        } else {
#pragma unroll
            for (uint32_t q = 0; q < chunks; ++q) raw[s][q] = reinterpret_cast<const Chunk*>(row)[chunks * at + q];
        }
    }
    float gated[passes];
#pragma unroll
    for (uint32_t p = 0; p < passes; ++p) {
        const uint32_t r = p * P + item / S;
        gated[p] = r < used ? rows.hn[r][column] : 0.0f;
    }
    // rank <= kUpBlock: one element of every row per thread.
    float staged[kMixRowsMax];
#pragma unroll
    for (uint32_t r = 0; r < kMixRowsMax; ++r) {
        staged[r] = r < used && threadIdx.x < width ? rows.bottleneck[r][threadIdx.x] : 0.0f;
    }
#pragma unroll
    for (uint32_t r = 0; r < kMixRowsMax; ++r) {
        if (r < used && threadIdx.x < width) xs[r * width + threadIdx.x] = staged[r];
    }
    __syncthreads();
    if (j >= hidden) return;  // after the only barrier
    float w[S][kSummationGroup];
#pragma unroll
    for (uint32_t s = 0; s < S; ++s) {
        if constexpr (UpW == 3u) {
            const uint32_t words[2] = {codes[s].x, codes[s].y};
#pragma unroll
            for (uint32_t i = 0; i < 2u; ++i) {
#pragma unroll
                for (uint32_t b = 0; b < 4u; ++b) {
                    w[s][4u * i + b] = static_cast<float>(static_cast<int32_t>(words[i] << (24u - 8u * b)) >> 24);
                }
            }
        } else if constexpr (UpW == 2u) {
#pragma unroll
            for (uint32_t i = 0; i < 4u; ++i) {
                w[s][2u * i] = __uint_as_float(raw[s][0][i] << 16);
                w[s][2u * i + 1u] = __uint_as_float(raw[s][0][i] & 0xFFFF0000u);
            }
        } else {
#pragma unroll
            for (uint32_t q = 0; q < 2u; ++q) {
#pragma unroll
                for (uint32_t i = 0; i < 4u; ++i) w[s][4u * q + i] = __uint_as_float(raw[s][q][i]);
            }
        }
    }
#pragma unroll
    for (uint32_t p = 0; p < passes; ++p) {
        const uint32_t first = p * P;
        if (first >= used) break;
        float items[32];
#pragma unroll
        for (uint32_t k = 0; k < P; ++k) {
            float4 lo = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 hi = lo;
            if (active && first + k < used) {
                const float4* src = reinterpret_cast<const float4*>(&xs[(first + k) * width + lane * kSummationGroup]);
                lo = src[0];
                hi = src[1];
            }
            const float x[kSummationGroup] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
#pragma unroll
            for (uint32_t s = 0; s < S; ++s) {
                float partial = 0.0f;
#pragma unroll
                for (uint32_t i = 0; i < kSummationGroup; ++i) {
                    if constexpr (UpW == 3u) partial = __fmaf_rn(w[s][i], x[i], partial);
                    else partial = __fadd_rn(partial, __fmul_rn(w[s][i], x[i]));
                }
                items[k * S + s] = active ? partial : 0.0f;
            }
        }
        // wave_rows.h's reduce-scatter (team_sum<32>'s pairs); both halves cross so no item index depends on the lane.
#pragma unroll
        for (uint32_t stage = 0; stage < 5u; ++stage) {
            const uint32_t s = 1u << stage;
            const uint32_t half = 16u >> stage;
            const bool upper = (lane & s) != 0u;
#pragma unroll
            for (uint32_t k = 0; k < half; ++k) {
                const float lower_sum = __fadd_rn(items[k], __shfl_xor(items[k], static_cast<int>(s), 32));
                const float upper_sum =
                    __fadd_rn(items[half + k], __shfl_xor(items[half + k], static_cast<int>(s), 32));
                items[k] = upper ? upper_sum : lower_sum;
            }
        }
        const uint32_t r = first + item / S;
        const float sum = atlas_q4_scaled<UpW>(items[0], up_scales, column);
        const float gate = atlas_q4_round(atlas_q4_sigmoid(atlas_q4_round(sum, bf16)), bf16);
        const float product = atlas_q4_round(__fmul_rn(gate, gated[p]), bf16);
        // The row's products in stream order, from the lanes that hold items (r, 0) .. (r, S - 1).
        float accumulator = 0.0f;
#pragma unroll
        for (uint32_t s = 0; s < S; ++s) {
            const uint32_t from = __builtin_bitreverse32(item - stream + s) >> 27u;
            accumulator = __fadd_rn(accumulator, __shfl(product, static_cast<int>(from), 32));
        }
        if (stream == 0u && r < used) {
            rows.mixed[r][j] = atlas_q4_round(__fdiv_rn(accumulator, static_cast<float>(S)), bf16);
        }
    }
}

template <uint32_t UpW, uint32_t S>
__global__ __launch_bounds__(kUpBlock) void mix_up_rows(FlowGate gate, const unsigned char* __restrict__ up,
                                                        const float* __restrict__ up_scales, uint64_t hidden,
                                                        uint64_t rank, uint32_t bf16, uint32_t used,
                                                        const MixRows rows) {
    atlas_flow_wait(gate);
    mix_up_rows_body<UpW, S>(up, up_scales, hidden, rank, bf16, used, rows);
    atlas_flow_done(gate);
}

#include "atlas_qwen4_hyper_chain.inc"

template <uint32_t W, uint32_t S>
int32_t launch_mix_up_rows(const MixRows& rows, uint32_t used, const unsigned char* up, const float* up_scales,
                           uint64_t hidden, uint64_t rank, uint32_t bf16) {
    return ATLAS_HIP_FLOW((mix_up_rows<W, S>), dim3(atlas_q4_grid(hidden, kUpBlock / 32u)), dim3(kUpBlock), 0,
                            nullptr, up, up_scales, hidden, rank, bf16, used, rows);
}

// The up rows in the parallel order from `hn` and the bottleneck.
template <uint32_t W>
int32_t launch_mix_up_parallel(const MixRows& rows, uint32_t used, const unsigned char* up, const float* up_scales,
                               uint64_t streams, uint64_t hidden, uint64_t rank, uint32_t bf16) {
    const uint32_t up_vector = atlas_q4_vector_rows(up, rank, atlas_q4_element(W));
    if (up_vector != 0u && rank % 8u == 0u && rank <= 32u * kSummationGroup) {
        if (used >= 2u) {
            switch (streams) {
                case 2u: return launch_mix_up_rows<W, 2u>(rows, used, up, up_scales, hidden, rank, bf16);
                case 4u: return launch_mix_up_rows<W, 4u>(rows, used, up, up_scales, hidden, rank, bf16);
                case 8u: return launch_mix_up_rows<W, 8u>(rows, used, up, up_scales, hidden, rank, bf16);
                case 16u: return launch_mix_up_rows<W, 16u>(rows, used, up, up_scales, hidden, rank, bf16);
                default: break;
            }
        }
        return ATLAS_HIP_LAUNCH(mix_up_short<W>, dim3(atlas_q4_grid(hidden, kUpBlock / 32u), used), dim3(kUpBlock), 0,
                                nullptr, rows.hn[0], rows.bottleneck[0], up, up_scales, streams, hidden, rank, bf16,
                                rows.mixed[0], rows);
    }
    return ATLAS_HIP_LAUNCH(mix_up_parallel<W>, dim3(atlas_q4_grid(hidden, kMixTeams), used), dim3(kParallelBlock), 0,
                            nullptr, rows.hn[0], rows.bottleneck[0], up, up_scales, streams, hidden, rank, bf16,
                            up_vector, rows.mixed[0], rows);
}

// The down rows (and, given `inject_weights`, the inject rows) in the parallel order from `hn`, then the up rows.
// `DownW`/`UpW` are 3 for int8 matrices with their row scales, else the float dtype.
template <uint32_t Dtype, uint32_t W>
int32_t launch_mix_tail_parallel(const MixRows& rows, uint32_t used, const unsigned char* down,
                                 const float* down_scales, const unsigned char* up, const float* up_scales,
                                 const unsigned char* inject_weights, uint64_t streams, uint64_t hidden, uint64_t rank,
                                 uint32_t bf16) {
    const uint64_t width = streams * hidden;
    const uint32_t down_vector = atlas_q4_vector_rows(down, width, atlas_q4_element(W));
    const uint32_t inject_vector =
        inject_weights == nullptr || atlas_q4_vector_rows(inject_weights, width, atlas_q4_element(Dtype));
    const uint64_t down_rows = rank + (inject_weights != nullptr ? streams : 0u);
    if constexpr (W == 3u) {
        if (down_vector != 0u && used >= kMixDownPairsFirst && rank % 2u == 0u) {
            const int32_t status = ATLAS_HIP_FLOW((mix_down_parallel_i8<Dtype, 2u>),
                                                  dim3(static_cast<uint32_t>(rank / 2u + (down_rows - rank)), used),
                                                  dim3(kMixDownBlock), 0, nullptr, down, down_scales, inject_weights,
                                                  streams, width, rank, bf16, inject_vector, rows);
            if (status != 0) return status;
            return launch_mix_up_parallel<W>(rows, used, up, up_scales, streams, hidden, rank, bf16);
        }
    }
    int32_t status = ATLAS_HIP_FLOW((mix_down_parallel<Dtype, W>), dim3(static_cast<uint32_t>(down_rows), used),
                                      dim3(kMixDownBlock), 0, nullptr, rows.hn[0], down, down_scales, inject_weights,
                                      streams, width, rank, bf16, down_vector, inject_vector, rows.bottleneck[0],
                                      rows.inject[0], rows);
    if (status != 0) return status;
    return launch_mix_up_parallel<W>(rows, used, up, up_scales, streams, hidden, rank, bf16);
}

__global__ void low_rank_combine(FlowGate gate, const float* x, const float* block, const float* inject,
                                 uint64_t hidden, uint64_t n, uint32_t bf16, float* output) {
    atlas_flow_wait(gate);
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
        const float scaled = atlas_q4_round(__fmul_rn(block[i % hidden], inject[i / hidden]), bf16);
        output[i] = atlas_q4_round(__fadd_rn(x[i], scaled), bf16);
    }
    atlas_flow_done(gate);
}

// The pending combine of `rows` as its own launch, into the bundle the mix reads.
int32_t launch_pending_combine(const MixRows& rows, uint64_t hidden, uint64_t width) {
    return ATLAS_HIP_FLOW(low_rank_combine, dim3(atlas_q4_grid(width, atlas_q4_threads)), dim3(atlas_q4_threads), 0,
                          nullptr, rows.combine_x, rows.combine_block, rows.combine_inject, hidden, width,
                          rows.combine_bf16, const_cast<float*>(rows.x[0]));
}

template <uint32_t Dtype>
int32_t launch_mix_parallel(const MixRows& rows, uint32_t used, const unsigned char* norm, const unsigned char* down,
                            const unsigned char* up, const unsigned char* inject_weights, uint64_t streams,
                            uint64_t hidden, uint64_t rank, float epsilon, uint32_t bf16, const float* down_scales,
                            const float* up_scales) {
    const uint64_t width = streams * hidden;
    bool aligned = true;
    for (uint32_t r = 0; r < used; ++r) aligned = aligned && atlas_q4_vector_rows(rows.x[r], hidden, 4u);
    const uint32_t x_vector = aligned ? 1u : 0u;
    if (mix_chain_taken<Dtype>(used, rank, up, down_scales)) {
        if (down_scales != nullptr) {
            return launch_mix_chain<Dtype, 3u>(rows, norm, down, down_scales, up, up_scales, inject_weights, streams,
                                               hidden, rank, epsilon, bf16, x_vector);
        }
        return launch_mix_chain<Dtype, Dtype>(rows, norm, down, nullptr, up, nullptr, inject_weights, streams, hidden,
                                              rank, epsilon, bf16, x_vector);
    }
    if (rows.combine_x != nullptr) {
        const int32_t combined = launch_pending_combine(rows, hidden, width);
        if (combined != 0) return combined;
    }
    const int32_t status = ATLAS_HIP_FLOW(mix_norm_parallel<Dtype>, dim3(atlas_q4_grid(width, kMixNormSlice), used),
                                            dim3(kParallelBlock), 0, nullptr, rows.x[0], norm, streams, hidden,
                                            epsilon, bf16, x_vector, rows.hn[0], rows);
    if (status != 0) return status;
    if (down_scales != nullptr) {
        return launch_mix_tail_parallel<Dtype, 3u>(rows, used, down, down_scales, up, up_scales, inject_weights,
                                                   streams, hidden, rank, bf16);
    }
    return launch_mix_tail_parallel<Dtype, Dtype>(rows, used, down, nullptr, up, nullptr, inject_weights, streams,
                                                  hidden, rank, bf16);
}
