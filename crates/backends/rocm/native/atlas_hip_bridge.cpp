#include "atlas_hip_bridge.h"
#include "atlas_hip_profile.h"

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

bool fits_size_t(uint64_t value) {
    return value <= static_cast<uint64_t>(std::numeric_limits<size_t>::max());
}

bool fits_device_ordinal(uint32_t ordinal) {
    return ordinal <= static_cast<uint32_t>(std::numeric_limits<int>::max());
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
    // A missing address is reported as empty text; it must not fail enumeration.
    output->pci_address[0] = '\0';
    char pci_address[ATLAS_HIP_PCI_ADDRESS_CAPACITY] = {};
    if (hipDeviceGetPCIBusId(pci_address, static_cast<int>(ATLAS_HIP_PCI_ADDRESS_CAPACITY),
                             static_cast<int>(ordinal)) == hipSuccess) {
        copy_text(output->pci_address, ATLAS_HIP_PCI_ADDRESS_CAPACITY, pci_address);
    }
    return static_cast<int32_t>(hipSuccess);
}

extern "C" int32_t atlas_hip_set_device_v1(uint32_t ordinal) {
    if (!fits_device_ordinal(ordinal)) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    return static_cast<int32_t>(hipSetDevice(static_cast<int>(ordinal)));
}

extern "C" int32_t atlas_hip_allocate_v1(uint64_t byte_len, void** out_pointer) {
    if (out_pointer == nullptr || byte_len == 0 || !fits_size_t(byte_len)) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    *out_pointer = nullptr;
    AtlasHipProfileScope profile("hipMalloc");
    void* pointer = nullptr;
    const hipError_t status = hipMalloc(&pointer, static_cast<size_t>(byte_len));
    if (status != hipSuccess) {
        return static_cast<int32_t>(status);
    }
    if (pointer == nullptr) {
        return static_cast<int32_t>(hipErrorOutOfMemory);
    }
    *out_pointer = pointer;
    return static_cast<int32_t>(hipSuccess);
}

extern "C" int32_t atlas_hip_copy_h2d_v1(void* destination, uint64_t destination_offset,
                                         const void* source, uint64_t byte_len) {
    if (destination == nullptr || source == nullptr || byte_len == 0) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    if (!fits_size_t(byte_len) || !fits_size_t(destination_offset)) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    AtlasHipProfileScope profile("copy_h2d");
    unsigned char* target = static_cast<unsigned char*>(destination) + destination_offset;
    return static_cast<int32_t>(
        hipMemcpy(target, source, static_cast<size_t>(byte_len), hipMemcpyHostToDevice));
}

extern "C" int32_t atlas_hip_synchronize_v1(void) {
    AtlasHipProfileScope profile("synchronize");
    return static_cast<int32_t>(hipDeviceSynchronize());
}

extern "C" int32_t atlas_hip_release_v1(void* pointer) {
    if (pointer == nullptr) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    AtlasHipProfileScope profile("hipFree");
    return static_cast<int32_t>(hipFree(pointer));
}

extern "C" int32_t atlas_hip_copy_d2h_v1(void* destination, const void* source,
                                         uint64_t source_offset, uint64_t byte_len) {
    if (destination == nullptr || source == nullptr || byte_len == 0) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    if (!fits_size_t(byte_len) || !fits_size_t(source_offset)) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    AtlasHipProfileScope profile("copy_d2h");
    const unsigned char* origin = static_cast<const unsigned char*>(source) + source_offset;
    return static_cast<int32_t>(
        hipMemcpy(destination, origin, static_cast<size_t>(byte_len), hipMemcpyDeviceToHost));
}

extern "C" int32_t atlas_hip_host_allocate_v1(uint64_t byte_len, void** out_pointer) {
    if (out_pointer == nullptr || byte_len == 0 || !fits_size_t(byte_len)) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    *out_pointer = nullptr;
    AtlasHipProfileScope profile("hipHostMalloc");
    void* pointer = nullptr;
    const hipError_t status =
        hipHostMalloc(&pointer, static_cast<size_t>(byte_len), hipHostMallocDefault);
    if (status != hipSuccess) {
        return static_cast<int32_t>(status);
    }
    if (pointer == nullptr) {
        return static_cast<int32_t>(hipErrorOutOfMemory);
    }
    *out_pointer = pointer;
    return static_cast<int32_t>(hipSuccess);
}

extern "C" int32_t atlas_hip_host_release_v1(void* pointer) {
    if (pointer == nullptr) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    AtlasHipProfileScope profile("hipHostFree");
    return static_cast<int32_t>(hipHostFree(pointer));
}

extern "C" int32_t atlas_hip_event_create_v1(void** out_event) {
    if (out_event == nullptr) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    *out_event = nullptr;
    hipEvent_t event = nullptr;
    const hipError_t status = hipEventCreateWithFlags(&event, hipEventDisableTiming);
    if (status != hipSuccess) {
        return static_cast<int32_t>(status);
    }
    *out_event = static_cast<void*>(event);
    return static_cast<int32_t>(hipSuccess);
}

extern "C" int32_t atlas_hip_event_destroy_v1(void* event) {
    if (event == nullptr) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    return static_cast<int32_t>(hipEventDestroy(static_cast<hipEvent_t>(event)));
}

extern "C" int32_t atlas_hip_copy_d2h_async_v1(void* destination, const void* source,
                                               uint64_t source_offset, uint64_t byte_len) {
    if (destination == nullptr || source == nullptr || byte_len == 0) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    if (!fits_size_t(byte_len) || !fits_size_t(source_offset)) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    AtlasHipProfileScope profile("copy_d2h_async");
    const unsigned char* origin = static_cast<const unsigned char*>(source) + source_offset;
    // Stream 0, the stream every Atlas kernel launches on, so the copy is ordered after them.
    return static_cast<int32_t>(hipMemcpyAsync(destination, origin,
                                               static_cast<size_t>(byte_len),
                                               hipMemcpyDeviceToHost, nullptr));
}

extern "C" int32_t atlas_hip_event_record_v1(void* event) {
    if (event == nullptr) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    return static_cast<int32_t>(hipEventRecord(static_cast<hipEvent_t>(event), nullptr));
}

extern "C" int32_t atlas_hip_event_synchronize_v1(void* event) {
    if (event == nullptr) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    AtlasHipProfileScope profile("event_synchronize");
    return static_cast<int32_t>(hipEventSynchronize(static_cast<hipEvent_t>(event)));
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

extern "C" void atlas_hip_profile_mode_v1(int32_t mode) {
    AtlasHipProfileState& state = atlas_hip_profile_state();
    std::lock_guard<std::mutex> guard(state.lock);
    state.mode = static_cast<int>(mode);
    state.length = 0;
}

extern "C" int32_t atlas_hip_profile_entry_v1(uint32_t index, char* name, uint32_t name_capacity,
                                              uint64_t* calls, uint64_t* nanoseconds) {
    AtlasHipProfileState& state = atlas_hip_profile_state();
    std::lock_guard<std::mutex> guard(state.lock);
    if (index >= state.length || name == nullptr || calls == nullptr || nanoseconds == nullptr) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    copy_text(name, name_capacity, state.entries[index].name);
    *calls = state.entries[index].calls;
    *nanoseconds = state.entries[index].nanoseconds;
    return static_cast<int32_t>(hipSuccess);
}
