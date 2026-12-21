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
    uint32_t* done = nullptr;
    uint32_t* fault = nullptr;         // host view of the fault word
    uint32_t* fault_device = nullptr;  // device view of the same word
    uint32_t total = 0;
    // `need` of the latest gated launch: every gated block before it has finished once the counter reaches it.
    uint32_t previous_need = 0;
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

// One attempt, under the lock, on the first gated launch; any failure leaves flow disabled.
inline void atlas_flow_setup(FlowState& s) {
    if (s.tried) return;
    s.tried = true;
    uint32_t* done = nullptr;
    void* fault = nullptr;
    void* fault_device = nullptr;
    int device = -1;
    const bool ready = hipGetDevice(&device) == hipSuccess && hipMalloc(reinterpret_cast<void**>(&done), 4) == hipSuccess &&
                       hipMemset(done, 0, 4) == hipSuccess &&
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
    } else if (gate.early < gate.need) {
        ++s.early_engaged;
    }
    return gate;
}

// Hands `launch(gate, barrier)` a gate that counts `grid`'s blocks; a launch error switches flow off for good,
// because the counter and `total` would no longer agree.
template <class Launch>
inline void atlas_flow_launch(dim3 grid, Launch&& launch, const char* name = nullptr) {
    FlowState& s = atlas_flow_state();
    std::lock_guard<std::mutex> guard(s.lock);
    atlas_flow_setup(s);
    FlowGate gate{nullptr, s.fault_device, 0u, 0u};
    int device = -1;
    if (s.done != nullptr && !s.off && hipGetDevice(&device) == hipSuccess && device == s.device) {
        gate.done = s.done;
        gate.need = s.total;
        gate.early = s.previous_need;
        s.previous_need = s.total;
        s.total += grid.x * grid.y * grid.z;
        // A launch that went out ordered (after a plain enqueue) is not recorded: a later early gate then never
        // relaxes on it, so "early gate passed" always implies everything enqueued before the predecessor finished.
        const bool ordered = s.barrier;
        launch(gate, s.barrier);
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
        atlas_flow_launch(flow_grid, [&](const FlowGate& flow_gate, bool flow_barrier) {                           \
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
    atlas_hip_checked_launch(#kernel, [&]() {                                                                      \
        const dim3 flow_grid = (grid);                                                                             \
        atlas_flow_launch(flow_grid, [&](const FlowGate& flow_any, bool flow_barrier) {                            \
            const FlowGate flow_gate = atlas_flow_early_gate(atlas_flow_state(), flow_any, after, unless);         \
            if (flow_barrier) {                                                                                    \
                hipLaunchKernelGGL(kernel, flow_grid, block, shm, stream, flow_gate, __VA_ARGS__);                 \
            } else {                                                                                               \
                hipExtLaunchKernelGGL(kernel, flow_grid, block, shm, stream, nullptr, nullptr, hipExtAnyOrderLaunch, \
                                      flow_gate, __VA_ARGS__);                                                     \
            }                                                                                                      \
        }, #kernel);                                                                                               \
    })

#endif
