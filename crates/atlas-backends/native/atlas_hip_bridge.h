#ifndef ATLAS_HIP_BRIDGE_H
#define ATLAS_HIP_BRIDGE_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define ATLAS_HIP_DEVICE_INFO_ABI_V1 1u
#define ATLAS_HIP_TEXT_CAPACITY 256u

typedef struct AtlasHipDeviceInfoV1 {
    uint32_t abi_version;
    uint32_t struct_size;
    uint32_t ordinal;
    uint8_t integrated;
    uint8_t reserved[3];
    uint64_t total_memory;
    char name[ATLAS_HIP_TEXT_CAPACITY];
    char architecture[ATLAS_HIP_TEXT_CAPACITY];
} AtlasHipDeviceInfoV1;

int32_t atlas_hip_device_count_v1(uint32_t* count);
int32_t atlas_hip_device_info_v1(uint32_t ordinal, AtlasHipDeviceInfoV1* output);
int32_t atlas_hip_error_details_v1(int32_t status, char* name, uint32_t name_capacity,
                                   char* message, uint32_t message_capacity);

#ifdef __cplusplus
}
#endif

#endif
