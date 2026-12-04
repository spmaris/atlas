#ifndef ATLAS_HIP_LAUNCH_H
#define ATLAS_HIP_LAUNCH_H

#include <hip/hip_runtime.h>
#include <stdint.h>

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
inline int32_t atlas_hip_checked_launch(Launch&& launch) {
    static_cast<void>(hipGetLastError());
    launch();
    return static_cast<int32_t>(hipGetLastError());
}

// Launches one kernel with `hipLaunchKernelGGL` arguments and returns the
// status of that launch alone. Every Atlas launch wrapper goes through this.
#define ATLAS_HIP_LAUNCH(...) atlas_hip_checked_launch([&]() { hipLaunchKernelGGL(__VA_ARGS__); })

#endif
