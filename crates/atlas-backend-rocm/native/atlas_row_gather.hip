#include "atlas_hip_bridge.h"
#include <hip/hip_runtime.h>
#include <limits>

// Row gather: destination row `i` is source row `indices[i]`, a bit copy. The
// indices travel by value in the kernel arguments (at most 512 of them, 2 KiB),
// so no device staging allocation or host transfer is needed. One workgroup per
// destination row.
namespace {
constexpr uint32_t kMaxRows = 512u;
constexpr uint32_t kThreads = 256u;

struct Indices {
    uint32_t row[kMaxRows];
};

__global__ void row_gather(const unsigned char* source, Indices indices, uint64_t row_bytes, bool words,
                           unsigned char* destination) {
    const unsigned char* from = source + static_cast<uint64_t>(indices.row[blockIdx.x]) * row_bytes;
    unsigned char* to = destination + static_cast<uint64_t>(blockIdx.x) * row_bytes;
    if (words) {
        const uint32_t* wf = reinterpret_cast<const uint32_t*>(from);
        uint32_t* wt = reinterpret_cast<uint32_t*>(to);
        for (uint64_t i = threadIdx.x; i < row_bytes / 4u; i += blockDim.x) wt[i] = wf[i];
    } else {
        for (uint64_t i = threadIdx.x; i < row_bytes; i += blockDim.x) to[i] = from[i];
    }
}
}  // namespace

extern "C" int32_t atlas_hip_row_gather_v1(const void* source, uint64_t source_offset, uint64_t source_rows,
                                           const uint32_t* indices, uint64_t count, uint64_t row_bytes,
                                           void* destination, uint64_t destination_offset) {
    const uint64_t max = static_cast<uint64_t>(std::numeric_limits<size_t>::max());
    if (source == nullptr || destination == nullptr || indices == nullptr || count == 0u || count > kMaxRows ||
        row_bytes == 0u || source_rows == 0u || source_offset > max || destination_offset > max ||
        source_rows > (max - source_offset) / row_bytes || count > (max - destination_offset) / row_bytes) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    Indices batch;
    for (uint32_t i = 0; i < kMaxRows; ++i) {
        if (i < count) {
            if (indices[i] >= source_rows) return static_cast<int32_t>(hipErrorInvalidValue);
            batch.row[i] = indices[i];
        } else {
            batch.row[i] = 0u;
        }
    }
    const unsigned char* from = static_cast<const unsigned char*>(source) + source_offset;
    unsigned char* to = static_cast<unsigned char*>(destination) + destination_offset;
    const bool words = row_bytes % 4u == 0u && reinterpret_cast<uintptr_t>(from) % 4u == 0u &&
                       reinterpret_cast<uintptr_t>(to) % 4u == 0u;
    hipLaunchKernelGGL(row_gather, dim3(static_cast<uint32_t>(count)), dim3(kThreads), 0, nullptr, from, batch,
                       row_bytes, words, to);
    return static_cast<int32_t>(hipGetLastError());
}
