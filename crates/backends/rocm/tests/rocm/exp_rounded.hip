// Compares `atlas_exp_rounded` with (float)exp((double)x) on the device for all 2^32 float bit patterns.
// Built and run by exp_rounded.rs; the argument is the device ordinal. Exits 0 only when every input agrees.
#include <cstdio>
#include <cstdlib>

#include "atlas_hip_math.h"

__global__ void compare(uint64_t base, unsigned long long* mismatches, uint32_t* first) {
    const uint32_t bits = static_cast<uint32_t>(base + static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x);
    const float x = __uint_as_float(bits);
    const float want = static_cast<float>(exp(static_cast<double>(x)));
    if (__float_as_uint(atlas_exp_rounded(x)) != __float_as_uint(want)) {
        atomicAdd(mismatches, 1ull);
        atomicMin(first, bits);
    }
}

#define CHECK(call)                                                       \
    do {                                                                  \
        const hipError_t status = (call);                                 \
        if (status != hipSuccess) {                                       \
            std::printf("%s: %s\n", #call, hipGetErrorString(status));    \
            return 2;                                                     \
        }                                                                 \
    } while (false)

int main(int argc, char** argv) {
    CHECK(hipSetDevice(argc > 1 ? std::atoi(argv[1]) : 0));
    unsigned long long* mismatches = nullptr;
    uint32_t* first = nullptr;
    CHECK(hipMalloc(&mismatches, sizeof(*mismatches)));
    CHECK(hipMalloc(&first, sizeof(*first)));
    CHECK(hipMemset(mismatches, 0, sizeof(*mismatches)));
    CHECK(hipMemset(first, 0xFF, sizeof(*first)));
    constexpr uint64_t kChunk = 1ull << 28;
    for (uint64_t base = 0; base < (1ull << 32); base += kChunk) {
        hipLaunchKernelGGL(compare, dim3(kChunk / 256u), dim3(256u), 0, nullptr, base, mismatches, first);
        CHECK(hipGetLastError());
        CHECK(hipDeviceSynchronize());
    }
    unsigned long long count = 0;
    uint32_t lowest = 0;
    CHECK(hipMemcpy(&count, mismatches, sizeof(count), hipMemcpyDeviceToHost));
    CHECK(hipMemcpy(&lowest, first, sizeof(lowest), hipMemcpyDeviceToHost));
    CHECK(hipFree(mismatches));
    CHECK(hipFree(first));
    std::printf("inputs 4294967296 mismatches %llu", count);
    if (count != 0) std::printf(" first 0x%08x", lowest);
    std::printf("\n");
    return count == 0 ? 0 : 1;
}
