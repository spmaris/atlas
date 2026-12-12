#ifndef ATLAS_QWEN4_ROUTE_H
#define ATLAS_QWEN4_ROUTE_H

#include "atlas_qwen4_experts_rows.h"

#pragma clang fp contract(off)

// The device routing of one token, run by one block of kRouteThreads threads: softmax with an
// f64-rounded exp and index-order sum, top-k by descending probability with ties to the lower id,
// weights renormalised in rank order and rounded to bf16, ordered by ascending expert id.
namespace {
constexpr uint32_t kRouteThreads = 256u;
constexpr uint32_t kCandidatesMax = 1024u;

static_assert(sizeof(ExpertPointers) == 48u, "the runtime sizes expert tables at 48 bytes per expert");

// The scratch of `route_block`, declared `__shared__` by the calling kernel; `id` and `weight` hold the
// result for every thread once `route_block` returns.
struct RouteShared {
    alignas(16) float probability[kCandidatesMax];
    float wave_max[kRouteThreads];
    float sum_total;
    alignas(16) int32_t keys[kCandidatesMax];
    uint32_t chosen[kExpertsMax];
    uint32_t id[kExpertsMax];
    float weight[kExpertsMax];
};

// Rust's `f32::total_cmp` order as a signed integer key.
__device__ inline int32_t total_key(float x) {
    const int32_t bits = __float_as_int(x);
    return bits ^ static_cast<int32_t>(static_cast<uint32_t>(bits >> 31) >> 1);
}

__device__ inline float round_bf16_bits(float x) {
    const uint32_t u = __float_as_uint(x);
    const uint32_t lsb = (u >> 16) & 1u;
    return __uint_as_float((u + 0x7FFFu + lsb) >> 16 << 16);
}

// `route_block` for any candidate count: the selection ranks every candidate against all others.
template <uint32_t Threads>
__device__ inline void route_block_general(const float* __restrict__ l, uint32_t candidates, uint32_t top_k,
                                   RouteShared& s) {
    static_assert(Threads % 32u == 0u && Threads <= kRouteThreads, "the wave maxima fit RouteShared");
    const uint32_t t = threadIdx.x;
    float m = -INFINITY;
    for (uint32_t i = t; i < candidates; i += Threads) m = fmaxf(m, l[i]);
    for (uint32_t offset = warpSize / 2u; offset > 0u; offset >>= 1) m = fmaxf(m, __shfl_xor(m, offset));
    if (t % warpSize == 0u) s.wave_max[t / warpSize] = m;
    __syncthreads();
    float max = s.wave_max[0];
    for (uint32_t w = 1; w < Threads / warpSize; ++w) max = fmaxf(max, s.wave_max[w]);
    for (uint32_t i = t; i < candidates; i += Threads) {
        s.probability[i] = atlas_exp_rounded(__fsub_rn(l[i], max));
    }
    __syncthreads();
    if (t == 0u) {
        // Strictly index-order sum; vector loads keep many LDS reads in flight while the adds chain.
        const float4* wide = reinterpret_cast<const float4*>(s.probability);
        const uint32_t chunks = candidates / 4u;
        float total = 0.0f;
#pragma unroll 8
        for (uint32_t c = 0; c < chunks; ++c) {
            const float4 v = wide[c];
            total = __fadd_rn(total, v.x);
            total = __fadd_rn(total, v.y);
            total = __fadd_rn(total, v.z);
            total = __fadd_rn(total, v.w);
        }
        for (uint32_t i = chunks * 4u; i < candidates; ++i) total = __fadd_rn(total, s.probability[i]);
        s.sum_total = total;
    }
    __syncthreads();
    const float total = s.sum_total;
    for (uint32_t i = t; i < candidates; i += Threads) {
        const float p = __fdiv_rn(s.probability[i], total);
        s.probability[i] = p;
        s.keys[i] = total_key(p);
    }
    __syncthreads();
    const int4* wide_keys = reinterpret_cast<const int4*>(s.keys);
    const uint32_t chunks = candidates / 4u;
    for (uint32_t i = t; i < candidates; i += Threads) {
        const int32_t key = s.keys[i];
        uint32_t rank = 0u;
#pragma unroll 8
        for (uint32_t c = 0; c < chunks; ++c) {
            const int4 o = wide_keys[c];
            const uint32_t j = c * 4u;
            rank += (o.x > key || (o.x == key && j < i)) ? 1u : 0u;
            rank += (o.y > key || (o.y == key && j + 1u < i)) ? 1u : 0u;
            rank += (o.z > key || (o.z == key && j + 2u < i)) ? 1u : 0u;
            rank += (o.w > key || (o.w == key && j + 3u < i)) ? 1u : 0u;
        }
        for (uint32_t j = chunks * 4u; j < candidates; ++j) {
            rank += (s.keys[j] > key || (s.keys[j] == key && j < i)) ? 1u : 0u;
        }
        if (rank < top_k) s.chosen[rank] = i;
    }
    __syncthreads();
    if (t == 0u) {
        float denominator = 0.0f;
        for (uint32_t r = 0; r < top_k; ++r) denominator = __fadd_rn(denominator, s.probability[s.chosen[r]]);
        for (uint32_t r = 0; r < top_k; ++r) {
            uint32_t p = r;
            while (p > 0u && s.id[p - 1u] > s.chosen[r]) {
                s.id[p] = s.id[p - 1u];
                s.weight[p] = s.weight[p - 1u];
                --p;
            }
            s.id[p] = s.chosen[r];
            s.weight[p] = round_bf16_bits(__fdiv_rn(s.probability[s.chosen[r]], denominator));
        }
    }
    __syncthreads();
}

constexpr uint32_t kRouteLaneCandidates = 8u;  // the one-wave selection holds up to 32 x 8 candidates in registers

// The selection of `route_block` for candidates <= 256, all in wave 0 after the exponentials are in shared memory:
// the index-order sum, the division, then the top-k as the k-th largest key by a bitwise search over wave ballots,
// ties at that key to the lower ids, renormalised in rank order.
__device__ inline void route_select_wave(uint32_t candidates, uint32_t top_k, RouteShared& s) {
    const uint32_t lane = threadIdx.x;
    float total = 0.0f;
    if (lane == 0u) {
        const float4* wide = reinterpret_cast<const float4*>(s.probability);
        const uint32_t chunks = candidates / 4u;
#pragma unroll 8
        for (uint32_t c = 0; c < chunks; ++c) {
            const float4 v = wide[c];
            total = __fadd_rn(total, v.x);
            total = __fadd_rn(total, v.y);
            total = __fadd_rn(total, v.z);
            total = __fadd_rn(total, v.w);
        }
        for (uint32_t i = chunks * 4u; i < candidates; ++i) total = __fadd_rn(total, s.probability[i]);
    }
    total = __int_as_float(__builtin_amdgcn_readfirstlane(__float_as_int(total)));
    float p[kRouteLaneCandidates];
    uint32_t u[kRouteLaneCandidates];
    bool valid[kRouteLaneCandidates];
#pragma unroll
    for (uint32_t e = 0; e < kRouteLaneCandidates; ++e) {
        const uint32_t i = e * 32u + lane;
        valid[e] = i < candidates;
        p[e] = valid[e] ? __fdiv_rn(s.probability[i], total) : 0.0f;
        u[e] = static_cast<uint32_t>(total_key(p[e])) ^ 0x80000000u;
    }
    // T: the largest value with at least top_k valid keys >= T, the k-th largest key.
    uint32_t threshold = 0u;
    for (int32_t b = 31; b >= 0; --b) {
        const uint32_t trial = threshold | (1u << b);
        uint32_t count = 0u;
#pragma unroll
        for (uint32_t e = 0; e < kRouteLaneCandidates; ++e) count += __popcll(__ballot(valid[e] && u[e] >= trial));
        if (count >= top_k) threshold = trial;
    }
    uint32_t above = 0u;
#pragma unroll
    for (uint32_t e = 0; e < kRouteLaneCandidates; ++e) above += __popcll(__ballot(valid[e] && u[e] > threshold));
    // The ties at the threshold taken in index order (e major, then lane), and every chosen one's place among
    // the chosen in ascending id.
    const uint64_t below = (1ull << lane) - 1ull;
    uint32_t ties_before = 0u;
    uint32_t chosen_before = 0u;
#pragma unroll
    for (uint32_t e = 0; e < kRouteLaneCandidates; ++e) {
        const uint64_t tie_mask = __ballot(valid[e] && u[e] == threshold);
        const bool tie = valid[e] && u[e] == threshold;
        const bool take_tie = tie && ties_before + __popcll(tie_mask & below) < top_k - above;
        const bool chosen = (valid[e] && u[e] > threshold) || take_tie;
        const uint64_t chosen_mask = __ballot(chosen);
        if (chosen) {
            const uint32_t position = chosen_before + __popcll(chosen_mask & below);
            s.id[position] = e * 32u + lane;
            s.weight[position] = p[e];
            s.keys[position] = static_cast<int32_t>(u[e]);
        }
        ties_before += __popcll(tie_mask);
        chosen_before += __popcll(chosen_mask);
    }
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront");
    __builtin_amdgcn_wave_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront");
    // Lane j < top_k holds the j-th chosen in ascending id; its rank orders by key descending, then id.
    const bool mine = lane < top_k;
    const uint32_t id = mine ? s.id[lane] : 0u;
    const float pj = mine ? s.weight[lane] : 0.0f;
    const uint32_t key = mine ? static_cast<uint32_t>(s.keys[lane]) : 0u;
    uint32_t rank = 0u;
    for (uint32_t m = 0; m < top_k; ++m) {
        const uint32_t km = static_cast<uint32_t>(__builtin_amdgcn_readlane(static_cast<int32_t>(key), m));
        const uint32_t im = static_cast<uint32_t>(__builtin_amdgcn_readlane(static_cast<int32_t>(id), m));
        rank += (km > key || (km == key && im < id)) ? 1u : 0u;
    }
    float denominator = 0.0f;
    for (uint32_t r = 0; r < top_k; ++r) {
        const uint64_t at = __ballot(mine && rank == r);
        const uint32_t from = static_cast<uint32_t>(__builtin_ctzll(at));
        denominator = __fadd_rn(denominator, __int_as_float(__builtin_amdgcn_readlane(__float_as_int(pj), from)));
    }
    if (mine) s.weight[lane] = round_bf16_bits(__fdiv_rn(pj, denominator));
}

// Every one of the `Threads` threads of the block must call it; it ends with a barrier.
template <uint32_t Threads>
__device__ inline void route_block(const float* __restrict__ l, uint32_t candidates, uint32_t top_k,
                                   RouteShared& s) {
    static_assert(Threads % 32u == 0u && Threads <= kRouteThreads, "the wave maxima fit RouteShared");
    if (warpSize != 32 || candidates > 32u * kRouteLaneCandidates || top_k > candidates || top_k > 32u) {
        route_block_general<Threads>(l, candidates, top_k, s);
        return;
    }
    const uint32_t t = threadIdx.x;
    float m = -INFINITY;
    for (uint32_t i = t; i < candidates; i += Threads) m = fmaxf(m, l[i]);
    for (uint32_t offset = warpSize / 2u; offset > 0u; offset >>= 1) m = fmaxf(m, __shfl_xor(m, offset));
    if (t % warpSize == 0u) s.wave_max[t / warpSize] = m;
    __syncthreads();
    float max = s.wave_max[0];
    for (uint32_t w = 1; w < Threads / warpSize; ++w) max = fmaxf(max, s.wave_max[w]);
    for (uint32_t i = t; i < candidates; i += Threads) s.probability[i] = atlas_exp_rounded(__fsub_rn(l[i], max));
    __syncthreads();
    if (t < 32u) route_select_wave(candidates, top_k, s);
    __syncthreads();
}

// Returned before anything is launched when the kernels of a routed call do not apply.
constexpr int32_t kNotApplicable = -1;

// One token routed by one block of kRouteThreads threads.
[[maybe_unused]] __global__ __launch_bounds__(kRouteThreads) void route_one(
    const float* __restrict__ logits, uint32_t candidates, uint32_t top_k, uint32_t* __restrict__ ids,
    float* __restrict__ weights) {
    __shared__ RouteShared route;
    route_block<kRouteThreads>(logits, candidates, top_k, route);
    if (threadIdx.x < top_k) {
        ids[threadIdx.x] = route.id[threadIdx.x];
        weights[threadIdx.x] = route.weight[threadIdx.x];
    }
}
}  // namespace

#endif
