#ifndef ATLAS_HIP_PROFILE_H
#define ATLAS_HIP_PROFILE_H

#include <chrono>
#include <cstdint>
#include <cstring>
#include <mutex>

// Opt-in per-family timing of launches and host transfers. Mode 0 (default)
// is a single relaxed load per call. Mode 1 records the wall time of each
// call as the host sees it, so asynchronous work is not included. Mode 2 also
// synchronizes after each launch so the time includes the kernel itself.
constexpr unsigned atlas_hip_profile_capacity = 96;

struct AtlasHipProfileEntry {
    const char* name;
    uint64_t calls;
    uint64_t nanoseconds;
};

struct AtlasHipProfileState {
    std::mutex lock;
    int mode = 0;
    unsigned length = 0;
    AtlasHipProfileEntry entries[atlas_hip_profile_capacity] = {};
};

inline AtlasHipProfileState& atlas_hip_profile_state() {
    static AtlasHipProfileState state;
    return state;
}

inline int atlas_hip_profile_mode() {
    return __atomic_load_n(&atlas_hip_profile_state().mode, __ATOMIC_RELAXED);
}

inline void atlas_hip_profile_record(const char* name, uint64_t nanoseconds) {
    AtlasHipProfileState& state = atlas_hip_profile_state();
    std::lock_guard<std::mutex> guard(state.lock);
    for (unsigned i = 0; i < state.length; ++i) {
        if (std::strcmp(state.entries[i].name, name) == 0) {
            state.entries[i].calls += 1;
            state.entries[i].nanoseconds += nanoseconds;
            return;
        }
    }
    if (state.length < atlas_hip_profile_capacity) {
        state.entries[state.length++] = AtlasHipProfileEntry{name, 1, nanoseconds};
    }
}

// Times the enclosing scope under `name` when profiling is on.
class AtlasHipProfileScope {
public:
    explicit AtlasHipProfileScope(const char* name)
        : name_(name), active_(atlas_hip_profile_mode() != 0) {
        if (active_) {
            started_ = std::chrono::steady_clock::now();
        }
    }
    ~AtlasHipProfileScope() {
        if (active_) {
            const auto elapsed = std::chrono::steady_clock::now() - started_;
            atlas_hip_profile_record(
                name_, static_cast<uint64_t>(
                           std::chrono::duration_cast<std::chrono::nanoseconds>(elapsed).count()));
        }
    }
    AtlasHipProfileScope(const AtlasHipProfileScope&) = delete;
    AtlasHipProfileScope& operator=(const AtlasHipProfileScope&) = delete;

private:
    const char* name_;
    bool active_;
    std::chrono::steady_clock::time_point started_{};
};

#endif
