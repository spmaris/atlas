// The parallel int8 mix of many bundles with up to kMixChunkRows of them per launch: the norm, down and up
// launches of `launch_mix_parallel`, the down weights loaded once for kMixDownTile bundles and the up weights
// once for the whole launch. Row r owns `width + rank` floats of scratch from `r * (width + rank)`.
constexpr uint32_t kMixChunkRows = 64u;
// Fewer bundles than this take the kMixRowsMax launches.
constexpr uint32_t kMixChunkMin = kMixRowsMax + 1u;
constexpr uint32_t kMixDownTile = 4u;
constexpr uint32_t kMixDownAhead = 2u;  // groups of a down row per lane in flight
constexpr uint32_t kMixChunkStreams = 4u;

struct MixChunk {
    const float* x[kMixChunkRows];
    float* inject[kMixChunkRows];
    float* mixed[kMixChunkRows];
};

__global__ __launch_bounds__(kParallelBlock) void mix_chunk_norm(FlowGate gate, const MixChunk table,
                                                                const unsigned char* __restrict__ norm,
                                                                uint64_t hidden, uint64_t rank, float epsilon,
                                                                uint32_t dtype, uint32_t bf16, uint32_t x_vector,
                                                                float* scratch) {
    atlas_flow_wait(gate);
    const float* x = table.x[blockIdx.y];
    float* hn = scratch + blockIdx.y * (kMixChunkStreams * hidden + rank);
    if (dtype == 2u) {
        mix_norm_block<2u, kParallelBlock>(x, norm, kMixChunkStreams, hidden, epsilon, bf16, x_vector, hn, blockIdx.x);
    } else {
        mix_norm_block<1u, kParallelBlock>(x, norm, kMixChunkStreams, hidden, epsilon, bf16, x_vector, hn, blockIdx.x);
    }
    atlas_flow_done(gate);
}

// `mix_down_parallel_i8<Dtype, 2>` with one team taking its two down rows for kMixDownTile bundles; each
// inject row stays one (row, bundle) per team. `width` is a multiple of the groups all lanes take at once.
template <uint32_t Dtype>
__global__ __launch_bounds__(kMixDownBlock) void mix_chunk_down(
    FlowGate gate, const MixChunk table, const unsigned char* __restrict__ down,
    const float* __restrict__ down_scales, const unsigned char* __restrict__ inject_weights, uint64_t width,
    uint64_t rank, uint32_t bf16, uint32_t inject_vector, uint32_t count, float* scratch) {
    atlas_flow_wait(gate);
    const uint32_t lane = threadIdx.x;
    const uint32_t first_token = blockIdx.y * kMixDownTile;
    const uint64_t stride = width + rank;
    const uint64_t pairs = rank / 2u;
    if (blockIdx.x >= pairs) {
        for (uint32_t t = first_token; t < first_token + kMixDownTile && t < count; ++t) {
            float* hn = scratch + t * stride;
            mix_down_row<Dtype, 3u, kMixDownBlock>(hn, down, down_scales, inject_weights, kMixChunkStreams, width,
                                                   rank, bf16, 1u, inject_vector, hn + width, table.inject[t],
                                                   rank + (blockIdx.x - pairs), lane);
        }
    } else {
        const uint64_t first = static_cast<uint64_t>(blockIdx.x) * 2u;
        const uint2* row0 = reinterpret_cast<const uint2*>(down + first * width);
        const uint2* row1 = reinterpret_cast<const uint2*>(down + (first + 1u) * width);
        float acc[kMixDownTile][2];
#pragma unroll
        for (uint32_t t = 0; t < kMixDownTile; ++t) acc[t][0] = acc[t][1] = 0.0f;
        const uint64_t groups = width / kSummationGroup;
        for (uint64_t g = lane; g < groups; g += kSummationLanes * kMixDownAhead) {
            uint2 w0[kMixDownAhead], w1[kMixDownAhead];
#pragma unroll
            for (uint32_t u = 0; u < kMixDownAhead; ++u) {
                w0[u] = weight_load(row0 + g + u * kSummationLanes);
                w1[u] = weight_load(row1 + g + u * kSummationLanes);
            }
#pragma unroll
            for (uint32_t u = 0; u < kMixDownAhead; ++u) {
                const uint64_t at = (g + u * kSummationLanes) * kSummationGroup;
                float x[kMixDownTile][kSummationGroup];
#pragma unroll
                for (uint32_t t = 0; t < kMixDownTile; ++t) {
                    const uint32_t token = first_token + t < count ? first_token + t : count - 1u;
                    const float4* src = reinterpret_cast<const float4*>(scratch + token * stride + at);
                    const float4 lo = src[0], hi = src[1];
                    x[t][0] = lo.x; x[t][1] = lo.y; x[t][2] = lo.z; x[t][3] = lo.w;
                    x[t][4] = hi.x; x[t][5] = hi.y; x[t][6] = hi.z; x[t][7] = hi.w;
                }
#pragma unroll
                for (uint32_t t = 0; t < kMixDownTile; ++t) {
                    acc[t][0] = atlas_q4_i8_dot8(acc[t][0], w0[u], x[t]);
                    acc[t][1] = atlas_q4_i8_dot8(acc[t][1], w1[u], x[t]);
                }
            }
        }
        const float streams = static_cast<float>(kMixChunkStreams);
#pragma unroll
        for (uint32_t t = 0; t < kMixDownTile; ++t) {
#pragma unroll
            for (uint32_t r = 0; r < 2u; ++r) {
                const float sum = team_sum<kSummationLanes, kMixDownBlock>(acc[t][r]);
                if (lane == 0u && first_token + t < count) {
                    const float scaled = atlas_q4_round(
                        __fdiv_rn(atlas_q4_round(atlas_q4_scaled<3u>(sum, down_scales, first + r), bf16), streams),
                        bf16);
                    scratch[(first_token + t) * stride + width + first + r] =
                        atlas_q4_round(atlas_q4_silu(scaled), bf16);
                }
            }
        }
    }
    atlas_flow_done(gate);
}

// `mix_up_rows<3, 4>` over `count` bundles, kMixRowsMax at a time with the weights kept in registers.
__global__ __launch_bounds__(kUpBlock) void mix_chunk_up(FlowGate gate, const MixChunk table,
                                                        const unsigned char* __restrict__ up,
                                                        const float* __restrict__ up_scales, uint64_t hidden,
                                                        uint64_t rank, uint32_t bf16, uint32_t count,
                                                        const float* scratch) {
    atlas_flow_wait(gate);
    constexpr uint32_t S = kMixChunkStreams, P = 32u / S, batch = kMixRowsMax, passes = batch / P;
    __shared__ __align__(16) float xs[batch * 32u * kSummationGroup];
    const uint32_t width = static_cast<uint32_t>(rank);
    const uint64_t stride = S * hidden + rank;
    const uint64_t j = static_cast<uint64_t>(blockIdx.x) * (kUpBlock / 32u) + threadIdx.x / 32u;
    const uint32_t lane = threadIdx.x % 32u;
    const bool active = lane * kSummationGroup < width;
    const uint32_t item = __builtin_bitreverse32(lane) >> 27u;
    const uint32_t stream = item % S;
    const uint64_t clamped = j < hidden ? j : hidden - 1u;
    const uint64_t column = stream * hidden + clamped;
    float w[S][kSummationGroup];
    {
        uint2 codes[S];
#pragma unroll
        for (uint32_t s = 0; s < S; ++s) {
            codes[s] = reinterpret_cast<const uint2*>(up + (s * hidden + clamped) * rank)[active ? lane : 0u];
        }
#pragma unroll
        for (uint32_t s = 0; s < S; ++s) {
            const uint32_t words[2] = {codes[s].x, codes[s].y};
#pragma unroll
            for (uint32_t i = 0; i < 2u; ++i) {
#pragma unroll
                for (uint32_t b = 0; b < 4u; ++b) {
                    w[s][4u * i + b] = static_cast<float>(static_cast<int32_t>(words[i] << (24u - 8u * b)) >> 24);
                }
            }
        }
    }
    for (uint32_t base = 0; base < count; base += batch) {
        float gated[passes];
#pragma unroll
        for (uint32_t p = 0; p < passes; ++p) {
            const uint32_t r = base + p * P + item / S;
            gated[p] = r < count ? scratch[r * stride + column] : 0.0f;
        }
        float staged[batch];
#pragma unroll
        for (uint32_t r = 0; r < batch; ++r) {
            staged[r] = base + r < count && threadIdx.x < width
                            ? scratch[(base + r) * stride + S * hidden + threadIdx.x]
                            : 0.0f;
        }
        __syncthreads();
#pragma unroll
        for (uint32_t r = 0; r < batch; ++r) {
            if (threadIdx.x < width) xs[r * width + threadIdx.x] = staged[r];
        }
        __syncthreads();
#pragma unroll
        for (uint32_t p = 0; p < passes; ++p) {
            const uint32_t first = base + p * P;
            if (first >= count) break;
            float items[32];
#pragma unroll
            for (uint32_t k = 0; k < P; ++k) {
                float4 lo = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                float4 hi = lo;
                if (active && first + k < count) {
                    const float4* src =
                        reinterpret_cast<const float4*>(&xs[(p * P + k) * width + lane * kSummationGroup]);
                    lo = src[0];
                    hi = src[1];
                }
                const float x[kSummationGroup] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
#pragma unroll
                for (uint32_t s = 0; s < S; ++s) {
                    float partial = 0.0f;
#pragma unroll
                    for (uint32_t i = 0; i < kSummationGroup; ++i) partial = __fmaf_rn(w[s][i], x[i], partial);
                    items[k * S + s] = active ? partial : 0.0f;
                }
            }
            // The reduce-scatter of `mix_up_rows_body`.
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
            const float sum = atlas_q4_scaled<3u>(items[0], up_scales, column);
            const float gate_value = atlas_q4_round(atlas_q4_sigmoid(atlas_q4_round(sum, bf16)), bf16);
            const float product = atlas_q4_round(__fmul_rn(gate_value, gated[p]), bf16);
            float accumulator = 0.0f;
#pragma unroll
            for (uint32_t s = 0; s < S; ++s) {
                const uint32_t from = __builtin_bitreverse32(item - stream + s) >> 27u;
                accumulator = __fadd_rn(accumulator, __shfl(product, static_cast<int>(from), 32));
            }
            if (stream == 0u && r < count && j < hidden) {
                table.mixed[r][j] = atlas_q4_round(__fdiv_rn(accumulator, static_cast<float>(S)), bf16);
            }
        }
    }
    atlas_flow_done(gate);
}

// Whether the chunk launches apply: `launch_mix_parallel`'s int8 down pairs and wave up, four streams.
inline bool mix_chunk_taken(uint32_t used, uint64_t streams, uint64_t hidden, uint64_t rank,
                            const unsigned char* down, const unsigned char* up) {
    const uint64_t width = streams * hidden;
    return used >= kMixChunkMin && streams == kMixChunkStreams && rank % 8u == 0u &&
           rank <= 32u * kSummationGroup && width % (kSummationGroup * kSummationLanes * kMixDownAhead) == 0u &&
           atlas_q4_vector_rows(down, width, 1u) != 0u && atlas_q4_vector_rows(up, rank, 1u) != 0u;
}

// The three launches of `count` <= kMixChunkRows bundles.
int32_t launch_mix_chunk(const MixChunk& table, uint32_t count, const unsigned char* norm, const unsigned char* down,
                         const float* down_scales, const unsigned char* up, const float* up_scales,
                         const unsigned char* inject_weights, uint64_t hidden, uint64_t rank, float epsilon,
                         uint32_t dtype, uint32_t bf16, float* scratch) {
    const uint64_t width = kMixChunkStreams * hidden;
    uint32_t x_vector = 1u;
    for (uint32_t r = 0; r < count; ++r) {
        if (!atlas_q4_vector_rows(table.x[r], hidden, 4u)) x_vector = 0u;
    }
    const uint32_t inject_vector =
        inject_weights == nullptr || atlas_q4_vector_rows(inject_weights, width, atlas_q4_element(dtype));
    int32_t status = ATLAS_HIP_FLOW(mix_chunk_norm, dim3(atlas_q4_grid(width, kMixNormSlice), count),
                                    dim3(kParallelBlock), 0, nullptr, table, norm, hidden, rank, epsilon, dtype, bf16,
                                    x_vector, scratch);
    if (status != 0) return status;
    const dim3 down_grid(static_cast<uint32_t>(rank / 2u + (inject_weights != nullptr ? kMixChunkStreams : 0u)),
                         static_cast<uint32_t>(atlas_ceil_div(count, kMixDownTile)));
    status = dtype == 2u ? ATLAS_HIP_FLOW(mix_chunk_down<2u>, down_grid, dim3(kMixDownBlock), 0, nullptr, table, down,
                                          down_scales, inject_weights, width, rank, bf16, inject_vector, count,
                                          scratch)
                         : ATLAS_HIP_FLOW(mix_chunk_down<1u>, down_grid, dim3(kMixDownBlock), 0, nullptr, table, down,
                                          down_scales, inject_weights, width, rank, bf16, inject_vector, count,
                                          scratch);
    if (status != 0) return status;
    return ATLAS_HIP_FLOW(mix_chunk_up, dim3(atlas_q4_grid(hidden, kUpBlock / 32u)), dim3(kUpBlock), 0, nullptr, table,
                          up, up_scales, hidden, rank, bf16, count, scratch);
}
