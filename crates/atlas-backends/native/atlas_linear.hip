#include "atlas_hip_bridge.h"
#include <hip/hip_runtime.h>
#include <limits>

namespace {
__global__ void linear_to_f32(const float* input, const unsigned char* weights,
                             uint64_t columns, uint64_t rows, uint32_t dtype,
                             float* output) {
    const uint64_t row = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    float sum = 0.0f;
    for (uint64_t column = 0; column < columns; ++column) {
        const uint64_t index = row * columns + column;
        const float weight = dtype == 1u
            ? reinterpret_cast<const float*>(weights)[index]
            : __uint_as_float(static_cast<uint32_t>(reinterpret_cast<const uint16_t*>(weights)[index]) << 16u);
        // Explicit separate roundings match the scalar CPU oracle's order.
        sum = __fadd_rn(sum, __fmul_rn(input[column], weight));
    }
    output[row] = sum;
}
}

extern "C" int32_t atlas_hip_linear_to_f32_v1(
    const void* input, uint64_t input_offset, const void* weights,
    uint64_t weight_offset, uint64_t columns, uint64_t rows, uint32_t dtype,
    void* output, uint64_t output_offset) {
    const uint64_t max_size = static_cast<uint64_t>(std::numeric_limits<size_t>::max());
    if (input == nullptr || weights == nullptr || output == nullptr || columns == 0 || rows == 0 ||
        (dtype != 1u && dtype != 2u) || input_offset > max_size || weight_offset > max_size || output_offset > max_size) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    constexpr uint32_t block = 64u;
    const uint64_t grid = rows / block + (rows % block != 0);
    if (grid > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) return static_cast<int32_t>(hipErrorInvalidConfiguration);
    const float* x = reinterpret_cast<const float*>(static_cast<const unsigned char*>(input) + input_offset);
    const unsigned char* w = static_cast<const unsigned char*>(weights) + weight_offset;
    float* y = reinterpret_cast<float*>(static_cast<unsigned char*>(output) + output_offset);
    hipLaunchKernelGGL(linear_to_f32, dim3(static_cast<uint32_t>(grid)), dim3(block), 0, nullptr, x, w, columns, rows, dtype, y);
    return static_cast<int32_t>(hipGetLastError());
}

extern "C" int32_t atlas_hip_synchronize_linear_v1(void) {
    return static_cast<int32_t>(hipDeviceSynchronize());
}
