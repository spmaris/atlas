#include "atlas_hip_bridge.h"

#include <hip/hip_runtime_api.h>

#include <cstring>
#include <limits>

namespace {
void copy_text(char* destination, uint32_t capacity, const char* source) {
    if (capacity == 0) {
        return;
    }
    std::strncpy(destination, source, capacity - 1);
    destination[capacity - 1] = '\0';
}
}

extern "C" int32_t atlas_hip_device_count_v1(uint32_t* count) {
    if (count == nullptr) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    int raw_count = 0;
    const hipError_t status = hipGetDeviceCount(&raw_count);
    if (status != hipSuccess) {
        return static_cast<int32_t>(status);
    }
    if (raw_count < 0 || static_cast<uint64_t>(raw_count) > std::numeric_limits<uint32_t>::max()) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    *count = static_cast<uint32_t>(raw_count);
    return static_cast<int32_t>(hipSuccess);
}

extern "C" int32_t atlas_hip_device_info_v1(uint32_t ordinal, AtlasHipDeviceInfoV1* output) {
    if (output == nullptr || output->abi_version != ATLAS_HIP_DEVICE_INFO_ABI_V1 ||
        output->struct_size != sizeof(AtlasHipDeviceInfoV1) ||
        ordinal > static_cast<uint32_t>(std::numeric_limits<int>::max())) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    hipDeviceProp_t properties{};
    const hipError_t status = hipGetDeviceProperties(&properties, static_cast<int>(ordinal));
    if (status != hipSuccess) {
        return static_cast<int32_t>(status);
    }
    output->ordinal = ordinal;
    output->integrated = properties.integrated != 0 ? 1u : 0u;
    output->total_memory = static_cast<uint64_t>(properties.totalGlobalMem);
    copy_text(output->name, ATLAS_HIP_TEXT_CAPACITY, properties.name);
    copy_text(output->architecture, ATLAS_HIP_TEXT_CAPACITY, properties.gcnArchName);
    return static_cast<int32_t>(hipSuccess);
}

extern "C" int32_t atlas_hip_error_details_v1(int32_t status, char* name,
                                                uint32_t name_capacity, char* message,
                                                uint32_t message_capacity) {
    if (name == nullptr || message == nullptr || name_capacity == 0 || message_capacity == 0) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    const hipError_t error = static_cast<hipError_t>(status);
    const char* error_name = hipGetErrorName(error);
    const char* error_message = hipGetErrorString(error);
    if (error_name == nullptr || error_message == nullptr) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    copy_text(name, name_capacity, error_name);
    copy_text(message, message_capacity, error_message);
    return static_cast<int32_t>(hipSuccess);
}
