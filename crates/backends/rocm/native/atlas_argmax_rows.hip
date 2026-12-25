#include "atlas_hip_bridge.h"
#include "atlas_hip_launch.h"
#include <hip/hip_runtime.h>
#include <limits>

#pragma clang fp contract(off)

// Greedy choice of each `part` consecutive values of each row of F32 logits, one workgroup per part; the caller folds
// a row's parts in order. Per part the output is three words: [non-finite flag, index in the row, bits]. With a NaN or
// infinity the index is the lowest such and `bits` its value; otherwise the index is the lowest of the maximum (`>`
// only, so -0.0 and +0.0 tie) and `bits` its value.
namespace {
constexpr uint32_t kThreads = 1024u;
constexpr uint32_t kNone = 0xFFFFFFFFu;

__global__ __launch_bounds__(kThreads) void argmax_rows(const float* __restrict__ logits, uint32_t vocabulary,
                                                        uint32_t part, uint32_t* __restrict__ output) {
    __shared__ float best_value[kThreads];
    __shared__ uint32_t best_index[kThreads];
    __shared__ uint32_t bad_index[kThreads];
    const uint32_t t = threadIdx.x;
    const float* row = logits + static_cast<uint64_t>(blockIdx.y) * vocabulary;
    const uint32_t first = blockIdx.x * part;
    const uint32_t end = vocabulary - first < part ? vocabulary : first + part;
    float value = 0.0f;
    uint32_t index = kNone;
    uint32_t bad = kNone;
    // Each thread walks its indices in rising order, so its first maximum and first non-finite stay.
    for (uint32_t i = first + t; i < end; i += kThreads) {
        const float v = row[i];
        if (!isfinite(v)) {
            if (bad == kNone) bad = i;
        } else if (index == kNone || v > value) {
            value = v;
            index = i;
        }
    }
    best_value[t] = value;
    best_index[t] = index;
    bad_index[t] = bad;
    __syncthreads();
    for (uint32_t stride = kThreads / 2u; stride > 0u; stride >>= 1) {
        if (t < stride) {
            const uint32_t other = best_index[t + stride];
            const float other_value = best_value[t + stride];
            const uint32_t mine = best_index[t];
            if (other != kNone &&
                (mine == kNone || other_value > best_value[t] || (other_value == best_value[t] && other < mine))) {
                best_value[t] = other_value;
                best_index[t] = other;
            }
            if (bad_index[t + stride] < bad_index[t]) bad_index[t] = bad_index[t + stride];
        }
        __syncthreads();
    }
    if (t == 0u) {
        uint32_t* out = output + (static_cast<uint64_t>(blockIdx.y) * gridDim.x + blockIdx.x) * 3u;
        if (bad_index[0] != kNone) {
            out[0] = 1u;
            out[1] = bad_index[0];
            out[2] = __float_as_uint(row[bad_index[0]]);
        } else {
            out[0] = 0u;
            out[1] = best_index[0];
            out[2] = __float_as_uint(best_value[0]);
        }
    }
}
}  // namespace

extern "C" int32_t atlas_hip_argmax_rows_v2(const void* logits, uint64_t logits_offset, uint64_t vocabulary,
                                            uint64_t part, uint64_t rows, void* output, uint64_t output_offset) {
    const uint64_t max = static_cast<uint64_t>(std::numeric_limits<size_t>::max());
    if (logits == nullptr || output == nullptr || vocabulary == 0u || vocabulary >= 0x7FFFFFFFu || part == 0u ||
        part > vocabulary || rows == 0u ||
        rows > 0x7FFFFFFFu || logits_offset > max || output_offset > max || logits_offset % 4u != 0u ||
        output_offset % 4u != 0u || vocabulary > (max - logits_offset) / 4u / rows) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    const float* from = reinterpret_cast<const float*>(static_cast<const unsigned char*>(logits) + logits_offset);
    uint32_t* to = reinterpret_cast<uint32_t*>(static_cast<unsigned char*>(output) + output_offset);
    return ATLAS_HIP_LAUNCH(argmax_rows, dim3(static_cast<uint32_t>((vocabulary + part - 1u) / part), static_cast<uint32_t>(rows)),
                            dim3(kThreads), 0, nullptr, from, static_cast<uint32_t>(vocabulary),
                            static_cast<uint32_t>(part), to);
}
