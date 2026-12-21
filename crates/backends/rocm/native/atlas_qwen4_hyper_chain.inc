// One-launch parallel mix for a single row; included by atlas_qwen4_hyper_parallel.inc after `mix_up_rows`.
// Blocks [0, N) run the norm phase, [N, N + D) the down phase and the rest the up phase, each phase doing exactly
// what its own kernel does; device counters order the phases. A pending combine adds C blocks in front that
// write the bundle the norm phase reads. Blocks dispatch in id order, so a block that waits
// only waits for blocks that already run or finished. `Plain` is the default (sequential) summation: the norm phase
// forms the inverses as `mix_down` does, one inject block follows it and the down phase has the int8 rows only.

constexpr uint32_t kChainBlock = 256u;
constexpr uint32_t kChainTeams = kChainBlock / kSummationLanes;
constexpr uint32_t kMixSleep = 8u;

// Blocks finished per phase (norm, down, up, combine); the last up block zeroes them for the next launch.
__device__ uint32_t mix_chain_done[4];

// Every wave's writes are released before the block's barrier, then thread 0 publishes the block.
__device__ inline void mix_chain_publish(uint32_t phase) {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        atomicAdd(&mix_chain_done[phase], 1u);
    }
}

__device__ inline void mix_chain_wait(uint32_t phase, uint32_t blocks, uint32_t* fault) {
    if (threadIdx.x == 0) atlas_flow_spin<kMixSleep>(&mix_chain_done[phase], blocks, fault, 2u);
    __syncthreads();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
}

// Uncapped ceil-div (`atlas_q4_grid` is host-only and caps; the host launches exactly these counts).
__host__ __device__ inline uint32_t mix_chain_grid(uint64_t items, uint32_t per) {
    return static_cast<uint32_t>((items + per - 1u) / per);
}

// `mix_down`'s norm: each block forms every stream's inverse RMS with the sequential sum, then writes its hn slice.
template <uint32_t Dtype>
__device__ inline void mix_norm_block_plain(const float* __restrict__ x, const unsigned char* __restrict__ norm,
                                            uint64_t streams, uint64_t hidden, float epsilon, uint32_t bf16,
                                            uint32_t x_vector, float* __restrict__ hn, uint32_t block) {
    __shared__ float inverse[kMaxStreams];
    if (threadIdx.x < streams) {
        const float* group = x + threadIdx.x * hidden;
        const float sum =
            atlas_q4_row_dot<1u, kMixWindow>(reinterpret_cast<const unsigned char*>(group), hidden, group, x_vector != 0u);
        inverse[threadIdx.x] = __fdiv_rn(1.0f, sqrtf(__fadd_rn(__fdiv_rn(sum, static_cast<float>(hidden)), epsilon)));
    }
    __syncthreads();
    const uint64_t width = streams * hidden;
    const uint64_t end = (static_cast<uint64_t>(block) + 1u) * kMixNormSlice < width
                             ? (static_cast<uint64_t>(block) + 1u) * kMixNormSlice
                             : width;
    for (uint64_t i = static_cast<uint64_t>(block) * kMixNormSlice + threadIdx.x; i < end; i += kChainBlock) {
        const float scaled = __fmul_rn(x[i], inverse[i / hidden]);
        hn[i] = atlas_q4_round(__fmul_rn(scaled, __fadd_rn(1.0f, atlas_q4_weight(norm, i, Dtype))), bf16);
    }
}

// Counts a finished up or inject block; whichever brings the count to `total` zeroes every counter. Every block
// that waits on a phase counter is counted (up and inject blocks here; norm and rank-row down blocks finish their
// waits before the up phase can start), so no wait can see a counter zeroed under it.
__device__ inline void mix_chain_finish(uint32_t total, uint32_t* fault) {
    __syncthreads();
    if (threadIdx.x == 0) {
        const uint32_t before = atomicAdd(&mix_chain_done[2], 1u);
        if (before >= total) atlas_flow_raise(fault, 4u);
        if (before == total - 1u) {
            for (uint32_t i = 0; i < 4u; ++i) {
                __hip_atomic_store(&mix_chain_done[i], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            }
        }
    }
}

template <uint32_t Dtype, uint32_t W, bool Plain = false>
__device__ __forceinline__ void mix_chain_body(
    const unsigned char* __restrict__ norm, const unsigned char* __restrict__ down,
    const float* __restrict__ down_scales, const unsigned char* __restrict__ up, const float* __restrict__ up_scales,
    const unsigned char* __restrict__ inject_weights, uint64_t streams, uint64_t hidden, uint64_t rank,
    float epsilon, uint32_t bf16, uint32_t x_vector, uint32_t down_vector, uint32_t inject_vector,
    const MixRows rows, const FlowGate& gate) {
    uint32_t* fault = gate.fault;
    static_assert(!Plain || (Dtype == 2u && W == 3u && kMixTileThreads<Dtype> == kChainBlock),
                  "the plain chain runs the inject tiles on the chain's blocks");
    const uint64_t width = streams * hidden;
    const uint32_t norm_blocks = mix_chain_grid(width, kMixNormSlice);
    const uint32_t inject_blocks = Plain && inject_weights != nullptr ? 1u : 0u;
    const uint32_t down_blocks =
        mix_chain_grid(rank + (!Plain && inject_weights != nullptr ? streams : 0u), kChainTeams);
    // Down blocks holding at least one bottleneck row; the rest hold inject rows only.
    const uint32_t rank_blocks = mix_chain_grid(rank, kChainTeams);
    const uint32_t up_blocks = mix_chain_grid(hidden, kUpBlock / 32u);
    const uint32_t finish_blocks = up_blocks + inject_blocks + (down_blocks - rank_blocks);
    const bool combine = rows.combine_x != nullptr;
    const uint32_t combine_blocks = combine ? mix_chain_grid(width, kChainBlock) : 0u;
    if (blockIdx.x < combine_blocks) {
        atlas_flow_wait(gate);
        const uint64_t i = static_cast<uint64_t>(blockIdx.x) * kChainBlock + threadIdx.x;
        if (i < width) {
            const float scaled = atlas_q4_round(__fmul_rn(rows.combine_block[i % hidden], rows.combine_inject[i / hidden]),
                                                rows.combine_bf16);
            const_cast<float*>(rows.x[0])[i] =
                atlas_q4_round(__fadd_rn(rows.combine_x[i], scaled), rows.combine_bf16);
        }
        mix_chain_publish(3u);
        return;
    }
    const uint32_t b = blockIdx.x - combine_blocks;
    if (b < norm_blocks) {
        atlas_flow_wait(gate);
        if (combine) mix_chain_wait(3u, combine_blocks, fault);
        if constexpr (Plain) {
            mix_norm_block_plain<Dtype>(rows.x[0], norm, streams, hidden, epsilon, bf16, x_vector, rows.hn[0], b);
        } else {
            mix_norm_block<Dtype, kChainBlock>(rows.x[0], norm, streams, hidden, epsilon, bf16, x_vector, rows.hn[0], b);
        }
        mix_chain_publish(0u);
    } else if (b < norm_blocks + inject_blocks) {
        if constexpr (Plain) {
            // `mix_down`'s inject tiles (one row group, since streams <= kMixTileRows) over the normed bundle.
            atlas_flow_wait(gate);
            mix_chain_wait(0u, norm_blocks, fault);
            const Chunk* inject_chunks = reinterpret_cast<const Chunk*>(inject_weights);
            const uint64_t per_row = width / 8u;
            const float count = static_cast<float>(streams);
            float* inject_out = rows.inject[0];
            tiled_rows_from<Dtype, kMixTileRows<Dtype>, kMixTileThreads<Dtype> / kMixTileRows<Dtype>,
                            kMixTileColumns<Dtype>>(
                PlainInput{rows.hn[0]}, width, streams, 0u, kMixTileRows<Dtype>,
                [=](uint64_t row) { return inject_chunks + row * per_row; },
                [=](uint64_t row, float sum) {
                    const float scaled = atlas_q4_round(__fdiv_rn(atlas_q4_round(sum, bf16), count), bf16);
                    inject_out[row] =
                        atlas_q4_round(__fmul_rn(2.0f, atlas_q4_round(atlas_q4_sigmoid(scaled), bf16)), bf16);
                });
            mix_chain_finish(finish_blocks, fault);
        }
    } else if (b < norm_blocks + inject_blocks + down_blocks) {
        const uint64_t row =
            static_cast<uint64_t>(b - norm_blocks - inject_blocks) * kChainTeams + threadIdx.x / kSummationLanes;
        const uint32_t lane = threadIdx.x % kSummationLanes;
        // An int8 down row's codes are loaded before the phase wait, so their latency overlaps it.
        atlas_flow_wait(gate);
        uint2 ahead[kAheadGroups];
        const bool early = W == 3u && down_vector != 0u && row < rank &&
                           (width / kSummationGroup + kSummationLanes - 1u) / kSummationLanes <= kAheadGroups;
        if (early) {
            team_codes_ahead<kSummationLanes>(down + row * width, width, lane, ahead);
            // Pin the loads here: the values must be in registers before the phase wait, not issued after it.
#pragma unroll
            for (uint32_t k = 0; k < kAheadGroups; ++k) asm volatile("" ::"v"(ahead[k].x), "v"(ahead[k].y));
        }
        // Likewise a BF16 inject row's chunks (rows rank .. rank + streams, the last down block).
        Chunk inject_ahead[kAheadGroups];
        const bool inject_early = Dtype == 2u && !Plain && inject_weights != nullptr && inject_vector != 0u &&
                                  row >= rank && row < rank + streams &&
                                  (width / kSummationGroup + kSummationLanes - 1u) / kSummationLanes <= kAheadGroups;
        if (inject_early) {
            team_chunks_ahead<kSummationLanes>(inject_weights + (row - rank) * width * atlas_q4_element(Dtype), width,
                                               lane, inject_ahead);
#pragma unroll
            for (uint32_t k = 0; k < kAheadGroups; ++k) {
                const uint4 c = as_uint4(inject_ahead[k]);
                asm volatile("" ::"v"(c.x), "v"(c.y), "v"(c.z), "v"(c.w));
            }
        }
        mix_chain_wait(0u, norm_blocks, fault);
        mix_down_row<Dtype, W, kChainBlock>(rows.hn[0], down, down_scales, Plain ? nullptr : inject_weights, streams,
                                            width, rank, bf16, down_vector, inject_vector, rows.bottleneck[0],
                                            rows.inject[0], row, lane, early, ahead, inject_early, inject_ahead);
        // The up phase reads only the bottleneck rows, so it waits for the rank_blocks only; a block of inject rows
        // alone (non-plain) is counted by the finish instead, and its BF16 dots run beside the up phase.
        if (b - norm_blocks - inject_blocks < rank_blocks) {
            mix_chain_publish(1u);
        } else {
            mix_chain_finish(finish_blocks, fault);
        }
    } else {
        // Likewise the up codes and scales of the wave's column, for at most kUpStreamsInFlight int8 streams, and
        // (once the norm phase is done) its hn values, so neither load sits after the down phase.
        const uint32_t block = b - norm_blocks - inject_blocks - down_blocks;
        const uint64_t j = static_cast<uint64_t>(block) * (kUpBlock / 32u) + threadIdx.x / 32u;
        const uint32_t lane = threadIdx.x % 32u;
        atlas_flow_wait(gate);
        uint2 codes[kUpStreamsInFlight];
        float scales[kUpStreamsInFlight];
        float hn_ahead[kUpStreamsInFlight];
        const bool early = W == 3u && streams <= kUpStreamsInFlight && j < hidden;
        const bool hn_early = streams <= kUpStreamsInFlight;  // block-uniform: the wait below has a barrier
        if (early) {
            const uint32_t at = static_cast<uint64_t>(lane) * kSummationGroup < rank ? lane : 0u;
#pragma unroll
            for (uint32_t u = 0; u < kUpStreamsInFlight; ++u) {
                const uint64_t r = (u < streams ? u : streams - 1u) * hidden + j;
                codes[u] = reinterpret_cast<const uint2*>(up + r * rank)[at];
                scales[u] = up_scales[r];
            }
            // Pin the loads here, before the phase waits.
#pragma unroll
            for (uint32_t u = 0; u < kUpStreamsInFlight; ++u) asm volatile("" ::"v"(codes[u].x), "v"(codes[u].y), "v"(scales[u]));
        }
        if (hn_early) {
            mix_chain_wait(0u, norm_blocks, fault);
            const uint64_t jc = j < hidden ? j : hidden - 1u;
#pragma unroll
            for (uint32_t u = 0; u < kUpStreamsInFlight; ++u) {
                hn_ahead[u] = rows.hn[0][(u < streams ? u : streams - 1u) * hidden + jc];
                asm volatile("" ::"v"(hn_ahead[u]));
            }
        }
        mix_chain_wait(1u, rank_blocks, fault);
        mix_up_short_block<W>(rows.hn[0], rows.bottleneck[0], up, up_scales, streams, hidden, rank, bf16,
                              rows.mixed[0], block, early, codes, scales, hn_early, hn_ahead);
        mix_chain_finish(finish_blocks, fault);
    }
}

template <uint32_t Dtype, uint32_t W, bool Plain = false>
__global__ __launch_bounds__(kChainBlock) void mix_chain(
    FlowGate gate, const unsigned char* __restrict__ norm, const unsigned char* __restrict__ down,
    const float* __restrict__ down_scales, const unsigned char* __restrict__ up, const float* __restrict__ up_scales,
    const unsigned char* __restrict__ inject_weights, uint64_t streams, uint64_t hidden, uint64_t rank,
    float epsilon, uint32_t bf16, uint32_t x_vector, uint32_t down_vector, uint32_t inject_vector,
    const MixRows rows) {
    // Every role waits on the gate itself; down and up rows then load their weights before their phase wait.
    mix_chain_body<Dtype, W, Plain>(norm, down, down_scales, up, up_scales, inject_weights, streams, hidden, rank,
                                    epsilon, bf16, x_vector, down_vector, inject_vector, rows, gate);
    atlas_flow_done(gate);
}

// A single row with up rows of at most 32 groups takes the one-launch chain (needs aligned up rows too).
template <uint32_t Dtype>
bool mix_chain_taken(uint32_t used, uint64_t rank, const unsigned char* up, const float* down_scales) {
    if (used != 1u || rank % 8u != 0u || rank > 32u * kSummationGroup) return false;
    return atlas_q4_vector_rows(up, rank, atlas_q4_element(down_scales != nullptr ? 3u : Dtype)) != 0u;
}

template <uint32_t Dtype, uint32_t W>
int32_t launch_mix_chain(const MixRows& rows, const unsigned char* norm, const unsigned char* down,
                         const float* down_scales, const unsigned char* up, const float* up_scales,
                         const unsigned char* inject_weights, uint64_t streams, uint64_t hidden, uint64_t rank,
                         float epsilon, uint32_t bf16, uint32_t x_vector) {
    const uint64_t width = streams * hidden;
    const uint32_t down_vector = atlas_q4_vector_rows(down, width, atlas_q4_element(W));
    const uint32_t inject_vector =
        inject_weights == nullptr || atlas_q4_vector_rows(inject_weights, width, atlas_q4_element(Dtype));
    const uint64_t down_rows = rank + (inject_weights != nullptr ? streams : 0u);
    const uint32_t blocks = (rows.combine_x != nullptr ? mix_chain_grid(width, kChainBlock) : 0u) +
                            mix_chain_grid(width, kMixNormSlice) + mix_chain_grid(down_rows, kChainTeams) +
                            mix_chain_grid(hidden, kUpBlock / 32u);
    return ATLAS_HIP_FLOW((mix_chain<Dtype, W>), dim3(blocks), dim3(kChainBlock), 0, nullptr, norm, down,
                            down_scales, up, up_scales, inject_weights, streams, hidden, rank, epsilon, bf16, x_vector,
                            down_vector, inject_vector, rows);
}
