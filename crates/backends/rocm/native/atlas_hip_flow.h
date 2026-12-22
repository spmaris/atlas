#ifndef ATLAS_HIP_FLOW_H
#define ATLAS_HIP_FLOW_H

#include <hip/hip_runtime.h>
#include <stdint.h>

// The two launch lanes. Every launch counts its finished blocks on one lane and waits for all earlier launches of that
// lane, so a lane's count reaches a launch's total only once that launch and all before it on the lane have finished:
// a (lane, count) pair names a launch even while the other lane overlaps it.
constexpr uint32_t kFlowMain = 0u;
constexpr uint32_t kFlowSide = 1u;

// Ordering for kernels launched without the AQL barrier bit: each gated block waits, bounded, until the global
// counter says every block of every earlier gated launch finished, and bumps it when done.
struct FlowGate {
    uint32_t* done;   // finished-block counter; null = no waiting/counting (plain launch)
    uint32_t* fault;  // host-mapped fault word; may be null
    uint32_t need;    // counter value at which every earlier gated block has finished
    uint32_t early;   // counter value at which every gated block before the previous gated launch has finished
};

// Gate of a kernel that can also wait for a launch on the other lane (`ATLAS_HIP_FLOW_JOIN`). Kept apart from
// `FlowGate` so that all other kernels carry neither the larger record nor the second wait.
struct FlowJoin {
    FlowGate own;
    const uint32_t* other;  // the other lane's counter; null = nothing to wait for there
    uint32_t other_need;    // count the other lane must reach
};

// Status the host bridge returns when a fault word was set; outside HIP's error range.
constexpr int32_t kAtlasFlowFaultStatus = 0x464C4F57;

// Fault codes: a flow wait hit its bound, an in-kernel chain wait hit its bound, an in-kernel chain counter overran.
constexpr uint32_t kFlowFaultWait = 1u;
// Sleep between polls of a gated block's wait; a longer sleep leaves more memory bandwidth to the producers.
constexpr uint32_t kFlowSleep = 32u;

__device__ inline void atlas_flow_raise(uint32_t* fault, uint32_t code) {
    if (fault != nullptr) {
        // A plain store: atomics on host memory are silently dropped where PCIe atomics are unavailable.
        __hip_atomic_store(fault, code, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    } else {
        __builtin_trap();
    }
}

// Single-thread wait; the signed difference keeps the compare correct across counter wraparound. The bound counts
// polls (a few seconds either way): reading the realtime clock in the loop from many waves stalls the GPU.
template <uint32_t Sleep = 1u>
__device__ inline void atlas_flow_spin(const uint32_t* counter, uint32_t target, uint32_t* fault, uint32_t code) {
    constexpr uint32_t bound = Sleep > 1u ? (1u << 21) : (1u << 23);
    uint32_t polls = 0;
    while (static_cast<int32_t>(__hip_atomic_load(counter, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) - target) < 0) {
        if (++polls > bound) {
            atlas_flow_raise(fault, code);
            return;
        }
        __builtin_amdgcn_s_sleep(Sleep);
    }
}

__device__ inline void atlas_flow_wait(const FlowGate& g) {
    if (g.done != nullptr) {
        if (threadIdx.x == 0) atlas_flow_spin<kFlowSleep>(g.done, g.need, g.fault, kFlowFaultWait);
        __syncthreads();
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
        __builtin_amdgcn_s_dcache_inv();
    }
}

__device__ inline void atlas_flow_wait(const FlowJoin& g) {
    if (g.own.done != nullptr) {
        if (threadIdx.x == 0) {
            atlas_flow_spin<kFlowSleep>(g.own.done, g.own.need, g.own.fault, kFlowFaultWait);
            if (g.other != nullptr) {
                atlas_flow_spin<kFlowSleep>(g.other, g.other_need, g.own.fault, kFlowFaultWait);
            }
        }
        __syncthreads();
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
        __builtin_amdgcn_s_dcache_inv();
    }
}

// Waits until every gated launch before the previous one has finished (a launch's own state from an earlier step
// can then be read while its immediate producer still runs); `atlas_flow_wait` must still follow.
__device__ inline void atlas_flow_wait_early(const FlowGate& g) {
    if (g.done != nullptr) {
        if (threadIdx.x == 0) atlas_flow_spin<kFlowSleep>(g.done, g.early, g.fault, kFlowFaultWait);
        __syncthreads();
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
        __builtin_amdgcn_s_dcache_inv();
    }
}

__device__ inline void atlas_flow_done(const FlowGate& g) {
    if (g.done != nullptr) {
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
        __syncthreads();
        if (threadIdx.x == 0) {
            __threadfence();
            atomicAdd(g.done, 1u);
        }
    }
}

__device__ inline void atlas_flow_done(const FlowJoin& g) { atlas_flow_done(g.own); }

#endif
