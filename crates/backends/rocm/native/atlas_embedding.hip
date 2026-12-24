#include "atlas_hip_bridge.h"
#include "atlas_hip_launch.h"

#include <hip/hip_runtime.h>

#include <limits>

namespace {
// A Q8Block32 row: the int8 codes, then one F16 scale per 32 codes.
__global__ void embedding_q8_to_f32_kernel(FlowGate gate, const unsigned char* row, uint64_t row_elements,
                                           float* output) {
    atlas_flow_wait(gate);
    const uint64_t column = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (column < row_elements) {
        const float code = static_cast<float>(static_cast<signed char>(row[column]));
        const float scale = static_cast<float>(reinterpret_cast<const _Float16*>(row + row_elements)[column / 32u]);
        output[column] = __fmul_rn(code, scale);
    }
    atlas_flow_done(gate);
}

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

constexpr uint32_t kEmbedRows = 64u;
struct EmbedRowsTable { float* output[kEmbedRows]; };

// `embedding_to_f32_kernel` of row `blockIdx.y` of the joined rows, written `copies` times one after another.
__global__ void embedding_rows_to_f32_kernel(FlowGate gate, EmbedRowsTable table, const unsigned char* rows,
                                             uint64_t row_elements, uint32_t dtype, uint32_t copies) {
    atlas_flow_wait(gate);
    const uint64_t column = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (column < row_elements) {
        const uint64_t element = static_cast<uint64_t>(blockIdx.y) * row_elements + column;
        const float value = dtype == 1u
            ? reinterpret_cast<const float*>(rows)[element]
            : __uint_as_float(static_cast<uint32_t>(reinterpret_cast<const uint16_t*>(rows)[element]) << 16u);
        float* output = table.output[blockIdx.y];
        for (uint32_t copy = 0u; copy < copies; ++copy) output[copy * row_elements + column] = value;
    }
    atlas_flow_done(gate);
}
}

extern "C" int32_t atlas_hip_embedding_to_f32_v1(
    const void* weights, uint64_t weights_offset, uint64_t vocabulary, uint64_t hidden_size,
    uint32_t dtype, uint64_t token, void* output, uint64_t output_offset) {
    if (weights == nullptr || output == nullptr || vocabulary == 0 || hidden_size == 0 ||
        token >= vocabulary || dtype < 1u || dtype > 3u || (dtype == 3u && hidden_size % 32u != 0u)) {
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
    if (dtype == 3u) {
        return ATLAS_HIP_FLOW(embedding_q8_to_f32_kernel, dim3(static_cast<uint32_t>(grid)),
                              dim3(block_size), 0, nullptr, input, hidden_size, destination);
    }
    return ATLAS_HIP_FLOW(embedding_to_f32_kernel, dim3(static_cast<uint32_t>(grid)),
                       dim3(block_size), 0, nullptr, input, hidden_size, dtype, destination);
}

extern "C" int32_t atlas_hip_embedding_to_f32_rows_v1(
    const void* rows, uint64_t rows_offset, uint64_t hidden_size, uint32_t dtype, uint32_t copies,
    void* const* outputs, const uint64_t* output_offsets, uint32_t count) {
    constexpr uint32_t block_size = 256u;
    const uint64_t max = static_cast<uint64_t>(std::numeric_limits<size_t>::max());
    if (rows == nullptr || outputs == nullptr || output_offsets == nullptr || hidden_size == 0 || copies == 0 ||
        count == 0 || (dtype != 1u && dtype != 2u) || rows_offset > max) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    const uint64_t grid = (hidden_size + block_size - 1u) / block_size;
    if (grid > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
        return static_cast<int32_t>(hipErrorInvalidConfiguration);
    }
    for (uint32_t n = 0; n < count; ++n) {
        if (outputs[n] == nullptr || output_offsets[n] > max) {
            return static_cast<int32_t>(hipErrorInvalidValue);
        }
    }
    const unsigned char* input = static_cast<const unsigned char*>(rows) + rows_offset;
    const uint64_t row_bytes = hidden_size * (dtype == 1u ? 4u : 2u);
    for (uint32_t start = 0; start < count; start += kEmbedRows) {
        const uint32_t used = count - start < kEmbedRows ? count - start : kEmbedRows;
        EmbedRowsTable table = {};
        for (uint32_t n = 0; n < used; ++n) {
            table.output[n] = reinterpret_cast<float*>(static_cast<unsigned char*>(outputs[start + n]) +
                                                       output_offsets[start + n]);
        }
        const int32_t status = ATLAS_HIP_FLOW(embedding_rows_to_f32_kernel,
                                              dim3(static_cast<uint32_t>(grid), used), dim3(block_size), 0, nullptr,
                                              table, input + start * row_bytes, hidden_size, dtype, copies);
        if (status != 0) return status;
    }
    return 0;
}
