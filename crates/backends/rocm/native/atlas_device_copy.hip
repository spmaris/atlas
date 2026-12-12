#include "atlas_hip_bridge.h"
#include "atlas_hip_launch.h"
#include <hip/hip_runtime.h>
#include <limits>

// Device-to-device byte copy on the null stream, ordered with the numerical
// kernels; the backend `wait` (`atlas_hip_synchronize_v1`) waits for it.
extern "C" int32_t atlas_hip_device_copy_v1(const void* source, uint64_t source_offset,
                                            void* destination, uint64_t destination_offset,
                                            uint64_t byte_len) {
    const uint64_t max = static_cast<uint64_t>(std::numeric_limits<size_t>::max());
    if (source == nullptr || destination == nullptr || byte_len == 0u || source_offset > max ||
        destination_offset > max || byte_len > max - source_offset ||
        byte_len > max - destination_offset) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    return static_cast<int32_t>(atlas_flow_plain([&]() {
        return hipMemcpyAsync(static_cast<unsigned char*>(destination) + destination_offset,
                              static_cast<const unsigned char*>(source) + source_offset,
                              static_cast<size_t>(byte_len), hipMemcpyDeviceToDevice, nullptr);
    }));
}
