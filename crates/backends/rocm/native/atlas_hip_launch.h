#ifndef ATLAS_HIP_LAUNCH_H
#define ATLAS_HIP_LAUNCH_H

#include <hip/hip_ext.h>
#include <hip/hip_runtime.h>
#include <stdint.h>

#include <cstring>
#include <mutex>

#include "atlas_hip_flow.h"
#include "atlas_hip_profile.h"

// Kernel launches return no status, so HIP reports a failed launch through the
// calling thread's saved error, which `hipGetLastError` returns and resets to
// `hipSuccess`. Since ROCm 7.0 that saved error is sticky: any HIP call that
// fails (`hipMalloc`, `hipFree`, `hipMemcpy`, ...) stores its error there, and
// later successful calls do not clear it. The memory entry points in
// atlas_hip_bridge.cpp report their own status directly and never read it, so
// without a reset here a launch would report an unrelated, already-reported
// failure from an earlier call on the same thread.
//
// `atlas_hip_checked_launch` therefore discards any saved error, runs the
// launch, and returns the saved error again, which is now the launch's own.
// The discarded error was already returned to its caller by the call that
// raised it, so nothing is lost. One case cannot be cleared: once the device
// itself is in an error state, every HIP call (this reset included) keeps
// returning that device error, and the launch then reports it. That is the
// correct answer, because no launch on a faulted device can succeed.
template <typename Launch>
inline int32_t atlas_hip_checked_launch(const char* name, Launch&& launch) {
    const int mode = atlas_hip_profile_mode();
    if (mode == 0) {
        static_cast<void>(hipGetLastError());
        launch();
        return static_cast<int32_t>(hipGetLastError());
    }
    const auto started = std::chrono::steady_clock::now();
    static_cast<void>(hipGetLastError());
    launch();
    const int32_t status = static_cast<int32_t>(hipGetLastError());
    if (mode == 2) {
        static_cast<void>(hipDeviceSynchronize());
    }
    atlas_hip_profile_record(
        name, static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                        std::chrono::steady_clock::now() - started)
                                        .count()));
    return status;
}

// Flow launches clear the AQL barrier bit, so a gated kernel may start before the previous packet finished; it
// orders itself on `done`. Anything else enqueued on the stream must therefore set `barrier` (under `lock`, around
// the enqueue) so the next gated launch carries the bit again and never overtakes it.
struct FlowState {
    std::mutex lock;
    uint32_t* done = nullptr;          // one finished-block counter per lane
    uint32_t* fault = nullptr;         // host view of the fault word
    uint32_t* fault_device = nullptr;  // device view of the same word
    // Blocks launched per lane.
    uint32_t total[2] = {};
    // Per lane, the other lane's count its latest launch waited for; later launches of the lane inherit that wait.
    uint32_t covered[2] = {};
    // Main-lane total before the latest gated launch.
    uint32_t previous = 0;
    // Whether the latest gated launch finishes only after everything `previous` counts on the main lane, and that
    // count alone implies everything launched before it: false for launches in a region or waiting for both lanes.
    bool previous_plain = false;
    // Kernel name of the latest gated launch when it went out unordered and nothing else was enqueued after it,
    // else null.
    const char* previous_name = nullptr;
    // Gated launches whose early wait was relaxed (read by tests to prove an early path ran).
    uint64_t early_engaged = 0;
    bool barrier = true;
    bool tried = false;
    bool off = false;
    int device = -1;
};

FlowState& atlas_flow_state();  // defined in atlas_hip_bridge.cpp

// The calling thread's overlap region. While open, a launch waits for everything before the region and for the
// earlier launches of its own lane, but not for the region's launches on the other lane; the caller must have shown
// that neither lane reads or writes what the other writes. Closed (the default), a launch waits for both lanes.
// The launches are still queued in an order that is valid one after another, so ordered launches stay correct.
struct FlowRegion {
    bool open = false;
    uint32_t lane = kFlowMain;
    uint32_t fork[2] = {};  // totals when the region opened
};
FlowRegion& atlas_flow_region();  // thread-local; defined in atlas_hip_bridge.cpp

// The gate for the next launch of `blocks` blocks; records the launch in the totals. `other` is set only when the
// launch has to wait for the other lane and no launch it waits for already did.
inline FlowJoin atlas_flow_book(FlowState& s, const FlowRegion& region, uint32_t blocks) {
    const uint32_t lane = region.open ? region.lane : kFlowMain;
    const uint32_t other = lane ^ 1u;
    const uint32_t other_need = region.open ? region.fork[other] : s.total[other];
    const bool crosses = other_need != s.covered[lane];
    const bool plain = !region.open && !crosses;
    const uint32_t need = s.total[lane];
    const FlowGate own{s.done + lane, s.fault_device, need, plain && s.previous_plain ? s.previous : need};
    s.covered[lane] = other_need;
    s.previous = need;
    s.previous_plain = plain;
    s.total[lane] += blocks;
    return {own, crosses ? s.done + other : nullptr, other_need};
}

// One attempt, under the lock, on the first gated launch; any failure leaves flow disabled.
inline void atlas_flow_setup(FlowState& s) {
    if (s.tried) return;
    s.tried = true;
    uint32_t* done = nullptr;
    void* fault = nullptr;
    void* fault_device = nullptr;
    int device = -1;
    const bool ready = hipGetDevice(&device) == hipSuccess && hipMalloc(reinterpret_cast<void**>(&done), 8) == hipSuccess &&
                       hipMemset(done, 0, 8) == hipSuccess &&
                       hipHostMalloc(&fault, 4, hipHostMallocMapped | hipHostMallocCoherent) == hipSuccess &&
                       fault != nullptr && hipHostGetDevicePointer(&fault_device, fault, 0) == hipSuccess &&
                       fault_device != nullptr;
    if (!ready) {
        if (fault != nullptr) static_cast<void>(hipHostFree(fault));
        if (done != nullptr) static_cast<void>(hipFree(done));
        static_cast<void>(hipGetLastError());
        return;
    }
    *static_cast<volatile uint32_t*>(fault) = 0u;
    s.device = device;
    s.fault = static_cast<uint32_t*>(fault);
    s.fault_device = static_cast<uint32_t*>(fault_device);
    s.done = done;
}

// Runs `enqueue` (any stream work other than a gated launch) so the next gated launch keeps its barrier.
template <class F>
auto atlas_flow_plain(F&& enqueue) {
    FlowState& s = atlas_flow_state();
    std::lock_guard<std::mutex> guard(s.lock);
    struct Reset {
        FlowState& state;
        ~Reset() {
            state.barrier = true;
            state.previous_name = nullptr;
        }
    } reset{s};
    return enqueue();
}

// Whether the latest gated launch (unordered, with nothing enqueued after it) is a kernel whose name, past an opening
// parenthesis, starts with `prefix`.
inline bool atlas_flow_previous_is(const FlowState& s, const char* prefix) {
    if (s.previous_name == nullptr) return false;
    const char* name = s.previous_name[0] == '(' ? s.previous_name + 1 : s.previous_name;
    return std::strncmp(name, prefix, std::strlen(prefix)) == 0;
}

// `gate.early` relaxed only when the immediately preceding gated launch is known not to write what the early part
// reads: `after` (non-null) must name that predecessor's kernel prefix, `unless` (non-null) must not. Otherwise the
// early wait is the full wait.
inline FlowGate atlas_flow_early_gate(FlowState& s, FlowGate gate, const char* after, const char* unless) {
    const bool ok = (after == nullptr || atlas_flow_previous_is(s, after)) &&
                    (unless == nullptr || !atlas_flow_previous_is(s, unless));
    if (!ok) {
        gate.early = gate.need;
    } else if (gate.early != gate.need) {
        ++s.early_engaged;
    }
    return gate;
}

// The full wait relaxed to every gated launch before the immediately preceding one, when that is `after`: the two may
// run together. Blocks of both then finish in any order, so the next launch's early wait must cover both.
inline FlowGate atlas_flow_beside_gate(FlowState& s, FlowGate gate, const char* after) {
    gate = atlas_flow_early_gate(s, gate, after, nullptr);
    gate.need = gate.early;
    s.previous_plain = false;
    return gate;
}

// Hands `launch(gate, barrier)` a gate that counts `grid`'s blocks; a launch error switches flow off for good,
// because the counter and `total` would no longer agree. `joins` says the kernel takes the whole `FlowJoin`; any other
// kernel that has to wait for the other lane is launched ordered instead, which waits for both lanes.
template <class Launch>
inline void atlas_flow_launch(dim3 grid, bool joins, Launch&& launch, const char* name) {
    FlowState& s = atlas_flow_state();
    std::lock_guard<std::mutex> guard(s.lock);
    atlas_flow_setup(s);
    FlowJoin gate{{nullptr, s.fault_device, 0u, 0u}, nullptr, 0u};
    int device = -1;
    if (s.done != nullptr && !s.off && hipGetDevice(&device) == hipSuccess && device == s.device) {
        gate = atlas_flow_book(s, atlas_flow_region(), grid.x * grid.y * grid.z);
        // A launch that went out ordered (after a plain enqueue) is not recorded: a later early gate then never
        // relaxes on it, so "early gate passed" always implies everything enqueued before the predecessor finished.
        const bool ordered = s.barrier || (gate.other != nullptr && !joins);
        launch(gate, ordered);
        s.barrier = false;
        s.previous_name = ordered ? nullptr : name;
        if (hipPeekAtLastError() != hipSuccess) s.off = true;
    } else {
        launch(gate, true);
        s.barrier = true;
        s.previous_name = nullptr;
    }
}

// Launches one kernel with `hipLaunchKernelGGL` arguments and returns the
// status of that launch alone. Every Atlas launch wrapper goes through this;
// the kernel name labels the launch in the optional profile.
#define ATLAS_HIP_LAUNCH(kernel, ...) \
    atlas_hip_checked_launch(#kernel, [&]() { atlas_flow_plain([&]() { hipLaunchKernelGGL(kernel, __VA_ARGS__); }); })

// Same for a kernel converted to take a leading `FlowGate`; the gate is supplied here.
#define ATLAS_HIP_FLOW(kernel, grid, block, shm, stream, ...)                                                      \
    atlas_hip_checked_launch(#kernel, [&]() {                                                                      \
        const dim3 flow_grid = (grid);                                                                             \
        atlas_flow_launch(flow_grid, false, [&](const FlowJoin& flow_any, bool flow_barrier) {                     \
            const FlowGate flow_gate = flow_any.own;                                                               \
            if (flow_barrier) {                                                                                    \
                hipLaunchKernelGGL(kernel, flow_grid, block, shm, stream, flow_gate, __VA_ARGS__);                 \
            } else {                                                                                               \
                hipExtLaunchKernelGGL(kernel, flow_grid, block, shm, stream, nullptr, nullptr, hipExtAnyOrderLaunch, \
                                      flow_gate, __VA_ARGS__);                                                     \
            }                                                                                                      \
        }, #kernel);                                                                                               \
    })

// ATLAS_HIP_FLOW for a kernel whose leading argument is a `FlowJoin`: it may wait for the other lane unordered.
#define ATLAS_HIP_FLOW_JOIN(kernel, grid, block, shm, stream, ...)                                                 \
    atlas_hip_checked_launch(#kernel, [&]() {                                                                      \
        const dim3 flow_grid = (grid);                                                                             \
        atlas_flow_launch(flow_grid, true, [&](const FlowJoin& flow_gate, bool flow_barrier) {                     \
            if (flow_barrier) {                                                                                    \
                hipLaunchKernelGGL(kernel, flow_grid, block, shm, stream, flow_gate, __VA_ARGS__);                 \
            } else {                                                                                               \
                hipExtLaunchKernelGGL(kernel, flow_grid, block, shm, stream, nullptr, nullptr, hipExtAnyOrderLaunch, \
                                      flow_gate, __VA_ARGS__);                                                     \
            }                                                                                                      \
        }, #kernel);                                                                                               \
    })

// ATLAS_HIP_FLOW for a kernel that calls `atlas_flow_wait_early`: its early wait is relaxed only as
// `atlas_flow_early_gate(after, unless)` allows.
#define ATLAS_HIP_FLOW_EARLY(after, unless, kernel, grid, block, shm, stream, ...)                                 \
    ATLAS_HIP_FLOW_GATED(atlas_flow_early_gate(atlas_flow_state(), flow_any, after, unless), kernel, grid, block,  \
                         shm, stream, __VA_ARGS__)

// ATLAS_HIP_FLOW for a kernel that shares no written memory with `after`: it does not wait for that launch when it
// directly precedes this one.
#define ATLAS_HIP_FLOW_BESIDE(after, kernel, grid, block, shm, stream, ...)                                        \
    ATLAS_HIP_FLOW_GATED(atlas_flow_beside_gate(atlas_flow_state(), flow_any, after), kernel, grid, block, shm,    \
                         stream, __VA_ARGS__)

// ATLAS_HIP_FLOW with `gate_of` as the kernel's gate, an expression over the full gate `flow_any`.
#define ATLAS_HIP_FLOW_GATED(gate_of, kernel, grid, block, shm, stream, ...)                                       \
    atlas_hip_checked_launch(#kernel, [&]() {                                                                      \
        const dim3 flow_grid = (grid);                                                                             \
        atlas_flow_launch(flow_grid, false, [&](const FlowJoin& flow_joined, bool flow_barrier) {                  \
            const FlowGate flow_any = flow_joined.own;                                                             \
            const FlowGate flow_gate = gate_of;                                                                    \
            if (flow_barrier) {                                                                                    \
                hipLaunchKernelGGL(kernel, flow_grid, block, shm, stream, flow_gate, __VA_ARGS__);                 \
            } else {                                                                                               \
                hipExtLaunchKernelGGL(kernel, flow_grid, block, shm, stream, nullptr, nullptr, hipExtAnyOrderLaunch, \
                                      flow_gate, __VA_ARGS__);                                                     \
            }                                                                                                      \
        }, #kernel);                                                                                               \
    })

#endif
