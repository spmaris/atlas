#include "atlas_hip_bridge.h"
#include "atlas_hip_launch.h"

#include <hip/hip_runtime.h>

#include <limits>

namespace {
// Gated: every thread reaches the wait and the done, so out-of-range threads skip only the copy.
__global__ void embedding_to_f32_kernel(FlowGate gate, const unsigned char* weights, uint64_t row_elements,
                                        uint32_t dtype, float* output) {
    atlas_flow_wait(gate);
    const uint64_t column = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (column < row_elements) {
        if (dtype == 1u) {
            const float* values = reinterpret_cast<const float*>(weights);
            output[column] = values[column];
        } else {
            const uint16_t* values = reinterpret_cast<const uint16_t*>(weights);
            const uint32_t bits = static_cast<uint32_t>(values[column]) << 16u;
            output[column] = __uint_as_float(bits);
        }
    }
    atlas_flow_done(gate);
}
}

extern "C" int32_t atlas_hip_embedding_to_f32_v1(
    const void* weights, uint64_t weights_offset, uint64_t vocabulary, uint64_t hidden_size,
    uint32_t dtype, uint64_t token, void* output, uint64_t output_offset) {
    if (weights == nullptr || output == nullptr || vocabulary == 0 || hidden_size == 0 ||
        token >= vocabulary || (dtype != 1u && dtype != 2u)) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    if (weights_offset > static_cast<uint64_t>(std::numeric_limits<size_t>::max()) ||
        output_offset > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    const unsigned char* input = static_cast<const unsigned char*>(weights) + weights_offset;
    float* destination = reinterpret_cast<float*>(static_cast<unsigned char*>(output) + output_offset);
    constexpr uint32_t block_size = 256u;
    const uint64_t grid = (hidden_size + block_size - 1u) / block_size;
    if (grid > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
        return static_cast<int32_t>(hipErrorInvalidConfiguration);
    }
    return ATLAS_HIP_FLOW(embedding_to_f32_kernel, dim3(static_cast<uint32_t>(grid)),
                       dim3(block_size), 0, nullptr, input, hidden_size, dtype, destination);
}
