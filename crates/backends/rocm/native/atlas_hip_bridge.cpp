#include "atlas_hip_bridge.h"
#include "atlas_hip_launch.h"
#include "atlas_hip_profile.h"

#include <hip/hip_runtime_api.h>
#include <hsa/hsa_ext_amd.h>

#include <atomic>
#include <cstring>
#include <emmintrin.h>
#include <limits>
#include <map>
#include <mutex>

FlowState& atlas_flow_state() {
    static FlowState state;
    return state;
}

FlowRegion& atlas_flow_region() {
    thread_local FlowRegion region;
    return region;
}

namespace {
// The pinned rows are not of the kind asked for, or HSA could not say. Outside HIP's range.
constexpr int32_t kAtlasHostRowsKindStatus = 0x41524F57;

// Drains the CPU's stores, write-combined ones included, before a later launch reads them.
void publish_host_writes() {
    std::atomic_thread_fence(std::memory_order_seq_cst);
    _mm_sfence();
}

// Reads and clears the fault word; true when a device wait or chain counter reported a fault.
bool take_flow_fault() {
    FlowState& state = atlas_flow_state();
    std::lock_guard<std::mutex> guard(state.lock);
    return state.fault != nullptr && __atomic_exchange_n(state.fault, 0u, __ATOMIC_ACQ_REL) != 0u;
}

// A successful device-to-host completion becomes the fault status when a fault was raised before it.
int32_t with_flow_fault(hipError_t result) {
    if (result == hipSuccess && take_flow_fault()) {
        return kAtlasFlowFaultStatus;
    }
    return static_cast<int32_t>(result);
}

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

constexpr unsigned upload_slot_count = 64;
constexpr size_t upload_slot_bytes = 256 * 1024;

struct UploadSlot {
    void* host = nullptr;
    hipEvent_t event = nullptr;
    bool pending = false;
};

struct UploadPool {
    std::mutex lock;
    unsigned next = 0;
    UploadSlot slots[upload_slot_count] = {};
};

UploadPool& upload_pool() {
    static UploadPool pool;
    return pool;
}

// Stages the bytes in pinned memory and queues the copy on stream 0. Returns false, with nothing
// queued, when staging is unavailable so the caller can fall back to a synchronous copy.
bool upload_staged(unsigned char* target, const void* source, size_t byte_len, int32_t* status) {
    UploadPool& pool = upload_pool();
    std::lock_guard<std::mutex> guard(pool.lock);
    UploadSlot& slot = pool.slots[pool.next];
    if (slot.host == nullptr) {
        void* host = nullptr;
        if (hipHostMalloc(&host, upload_slot_bytes, hipHostMallocDefault) != hipSuccess ||
            host == nullptr) {
            return false;
        }
        hipEvent_t event = nullptr;
        if (hipEventCreateWithFlags(&event, hipEventDisableTiming) != hipSuccess) {
            static_cast<void>(hipHostFree(host));
            return false;
        }
        slot.host = host;
        slot.event = event;
    }
    // The slot's previous copy may still be reading it; its event is almost always complete.
    if (slot.pending) {
        if (hipEventSynchronize(slot.event) != hipSuccess) {
            return false;
        }
        slot.pending = false;
    }
    pool.next = (pool.next + 1) % upload_slot_count;
    std::memcpy(slot.host, source, byte_len);
    hipError_t result = atlas_flow_plain(
        [&]() { return hipMemcpyAsync(target, slot.host, byte_len, hipMemcpyHostToDevice, nullptr); });
    if (result == hipSuccess) {
        result = atlas_flow_plain([&]() { return hipEventRecord(slot.event, nullptr); });
        if (result == hipSuccess) {
            slot.pending = true;
        } else {
            // Without an event the slot cannot be tracked, so drain the stream before reuse.
            static_cast<void>(hipStreamSynchronize(nullptr));
        }
    }
    *status = static_cast<int32_t>(result);
    return true;
}

constexpr unsigned copy_event_count = 64;

// The stream of the idle copies of one device and the events that order stream 0 after it, used in turn.
struct CopyStream {
    hipStream_t stream = nullptr;
    hipEvent_t events[copy_event_count] = {};
    unsigned next = 0;
};

// Keyed by device ordinal. Entries are never destroyed, like the upload slots: HIP objects must not be
// destroyed in static destructors.
struct CopyStreams {
    std::mutex lock;
    std::map<int, CopyStream> devices;
};

CopyStreams& copy_streams() {
    static CopyStreams streams;
    return streams;
}

// Makes the stream and all its events, or nothing.
hipError_t make_copy_stream(CopyStream& made) {
    hipError_t status = hipStreamCreateWithFlags(&made.stream, hipStreamNonBlocking);
    if (status != hipSuccess) {
        return status;
    }
    for (unsigned i = 0; i < copy_event_count; ++i) {
        status = hipEventCreateWithFlags(&made.events[i], hipEventDisableTiming);
        if (status != hipSuccess) {
            for (unsigned j = 0; j < i; ++j) {
                static_cast<void>(hipEventDestroy(made.events[j]));
            }
            static_cast<void>(hipStreamDestroy(made.stream));
            return status;
        }
    }
    return hipSuccess;
}

// The copy stream of the current device, made on first use. The handle stays valid for the process.
hipError_t current_copy_stream(hipStream_t* stream) {
    int device = -1;
    const hipError_t found = hipGetDevice(&device);
    if (found != hipSuccess) {
        return found;
    }
    CopyStreams& streams = copy_streams();
    std::lock_guard<std::mutex> guard(streams.lock);
    auto entry = streams.devices.find(device);
    if (entry == streams.devices.end()) {
        CopyStream made;
        const hipError_t status = make_copy_stream(made);
        if (status != hipSuccess) {
            return status;
        }
        entry = streams.devices.emplace(device, made).first;
    }
    *stream = entry->second.stream;
    return hipSuccess;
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

// Gated launches so far whose early wait was relaxed; tests read it to prove an early path ran.
extern "C" uint64_t atlas_hip_flow_early_engaged_v1() {
    FlowState& state = atlas_flow_state();
    std::lock_guard<std::mutex> guard(state.lock);
    return state.early_engaged;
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
    unsigned char* target = static_cast<unsigned char*>(destination) + destination_offset;
    if (byte_len <= upload_slot_bytes) {
        AtlasHipProfileScope staged_profile("copy_h2d_staged");
        int32_t status = 0;
        if (upload_staged(target, source, static_cast<size_t>(byte_len), &status)) {
            return status;
        }
    }
    AtlasHipProfileScope profile("copy_h2d");
    return static_cast<int32_t>(atlas_flow_plain(
        [&]() { return hipMemcpy(target, source, static_cast<size_t>(byte_len), hipMemcpyHostToDevice); }));
}

extern "C" int32_t atlas_hip_copy_h2d_idle_v1(void* destination, uint64_t destination_offset,
                                              const void* source, uint64_t byte_len) {
    if (destination == nullptr || source == nullptr || byte_len == 0) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    if (!fits_size_t(byte_len) || !fits_size_t(destination_offset)) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    unsigned char* target = static_cast<unsigned char*>(destination) + destination_offset;
    AtlasHipProfileScope profile("copy_h2d_idle");
    hipStream_t stream = nullptr;
    const hipError_t status = current_copy_stream(&stream);
    if (status != hipSuccess) {
        return static_cast<int32_t>(status);
    }
    // Not on stream 0, so no flow lock: launches go on while this copy blocks.
    return static_cast<int32_t>(
        hipMemcpyWithStream(target, source, static_cast<size_t>(byte_len), hipMemcpyHostToDevice, stream));
}

extern "C" int32_t atlas_hip_order_copies_v1(void) {
    AtlasHipProfileScope profile("order_copies");
    int device = -1;
    const hipError_t found = hipGetDevice(&device);
    if (found != hipSuccess) {
        return static_cast<int32_t>(found);
    }
    CopyStreams& streams = copy_streams();
    // Held over record and wait, so that no other thread records this event in between.
    std::lock_guard<std::mutex> guard(streams.lock);
    const auto entry = streams.devices.find(device);
    if (entry == streams.devices.end()) {
        return static_cast<int32_t>(hipSuccess);  // no idle copy yet: nothing to order
    }
    CopyStream& copies = entry->second;
    hipEvent_t event = copies.events[copies.next];
    copies.next = (copies.next + 1) % copy_event_count;
    const hipError_t recorded = hipEventRecord(event, copies.stream);
    if (recorded != hipSuccess) {
        return static_cast<int32_t>(recorded);
    }
    // The blocking copy has returned, but no HIP documentation orders "copy returned on another stream"
    // before "kernel launched afterwards on the default stream"; hipMemcpyWithStream is only described as
    // akin to hipMemcpyAsync plus hipStreamSynchronize. hipStreamWaitEvent is documented
    // (hip_runtime_api.h): all future work of the waiting stream starts after the event completed. A record
    // without hipEventDisableSystemFence keeps its release. A stress test found no stale byte, which proves
    // nothing about the ordering.
    return static_cast<int32_t>(atlas_flow_plain([&]() { return hipStreamWaitEvent(nullptr, event, 0); }));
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
    return with_flow_fault(atlas_flow_plain(
        [&]() { return hipMemcpy(destination, origin, static_cast<size_t>(byte_len), hipMemcpyDeviceToHost); }));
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

// Zero-filled pinned rows that kernels address. NonCoherent alone overrides HIP_HOST_COHERENT
// (hip_runtime_api.h); what was really given is asked of HSA, and anything else is freed again.
extern "C" int32_t atlas_hip_host_rows_allocate_v1(uint64_t byte_len, void** out_pointer,
                                                   uint32_t* out_global_flags) {
    if (out_pointer == nullptr || out_global_flags == nullptr || byte_len == 0 || !fits_size_t(byte_len)) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    *out_pointer = nullptr;
    *out_global_flags = 0;
    AtlasHipProfileScope profile("hipHostMalloc");
    void* pointer = nullptr;
    const hipError_t status = hipHostMalloc(&pointer, static_cast<size_t>(byte_len), hipHostMallocNonCoherent);
    if (status != hipSuccess) {
        return static_cast<int32_t>(status);
    }
    if (pointer == nullptr) {
        return static_cast<int32_t>(hipErrorOutOfMemory);
    }
    hsa_amd_pointer_info_t info = {};
    info.size = sizeof(info);
    const hsa_status_t found = hsa_amd_pointer_info(pointer, &info, nullptr, nullptr, nullptr);
    if (found != HSA_STATUS_SUCCESS || info.type == HSA_EXT_POINTER_TYPE_UNKNOWN ||
        (info.global_flags & HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_COARSE_GRAINED) == 0u ||
        (info.global_flags & HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_FINE_GRAINED) != 0u) {
        static_cast<void>(hipHostFree(pointer));
        return kAtlasHostRowsKindStatus;
    }
    std::memset(pointer, 0, static_cast<size_t>(byte_len));
    publish_host_writes();
    *out_pointer = pointer;
    *out_global_flags = info.global_flags;
    return static_cast<int32_t>(hipSuccess);
}

// The CPU writes only when no launched work is left that could hold or load the old bytes.
extern "C" int32_t atlas_hip_host_rows_copy_in_v1(void* destination, uint64_t destination_offset,
                                                  const void* source, uint64_t byte_len) {
    if (destination == nullptr || source == nullptr || byte_len == 0 || !fits_size_t(byte_len) ||
        !fits_size_t(destination_offset)) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    AtlasHipProfileScope profile("copy_rows_in");
    const hipError_t status = hipDeviceSynchronize();
    if (status != hipSuccess) {
        return static_cast<int32_t>(status);
    }
    std::memcpy(static_cast<unsigned char*>(destination) + destination_offset, source,
                static_cast<size_t>(byte_len));
    publish_host_writes();
    return static_cast<int32_t>(hipSuccess);
}

// A device synchronize releases at system scope, so the kernels' writes are there for the CPU. It is a
// device-to-host completion like the copies of device memory and reports a raised fault.
extern "C" int32_t atlas_hip_host_rows_copy_out_v1(void* destination, const void* source,
                                                   uint64_t source_offset, uint64_t byte_len) {
    if (destination == nullptr || source == nullptr || byte_len == 0 || !fits_size_t(byte_len) ||
        !fits_size_t(source_offset)) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    AtlasHipProfileScope profile("copy_rows_out");
    const int32_t status = with_flow_fault(hipDeviceSynchronize());
    if (status != static_cast<int32_t>(hipSuccess)) {
        return status;
    }
    std::memcpy(destination, static_cast<const unsigned char*>(source) + source_offset,
                static_cast<size_t>(byte_len));
    return static_cast<int32_t>(hipSuccess);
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
    return static_cast<int32_t>(atlas_flow_plain([&]() {
        return hipMemcpyAsync(destination, origin, static_cast<size_t>(byte_len), hipMemcpyDeviceToHost, nullptr);
    }));
}

extern "C" int32_t atlas_hip_event_record_v1(void* event) {
    if (event == nullptr) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    return static_cast<int32_t>(
        atlas_flow_plain([&]() { return hipEventRecord(static_cast<hipEvent_t>(event), nullptr); }));
}

extern "C" int32_t atlas_hip_event_synchronize_v1(void* event) {
    if (event == nullptr) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    AtlasHipProfileScope profile("event_synchronize");
    return with_flow_fault(hipEventSynchronize(static_cast<hipEvent_t>(event)));
}

extern "C" int32_t atlas_hip_error_details_v1(int32_t status, char* name,
                                                uint32_t name_capacity, char* message,
                                                uint32_t message_capacity) {
    if (name == nullptr || message == nullptr || name_capacity == 0 || message_capacity == 0) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    if (status == kAtlasFlowFaultStatus) {
        copy_text(name, name_capacity, "AtlasFlowFault");
        copy_text(message, message_capacity,
                  "a device ordering wait exceeded its bound, an in-kernel chain counter overran or "
                  "a group selection met a NaN score");
        return static_cast<int32_t>(hipSuccess);
    }
    if (status == kAtlasHostRowsKindStatus) {
        copy_text(name, name_capacity, "AtlasHostRowsKind");
        copy_text(message, message_capacity,
                  "the pinned host memory given for rows is not coarse grained alone, so it was freed");
        return static_cast<int32_t>(hipSuccess);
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
