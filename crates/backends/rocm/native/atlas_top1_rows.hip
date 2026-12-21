#include "atlas_hip_bridge.h"
#include "atlas_hip_launch.h"
#include <hip/hip_runtime.h>
#include <limits>

#pragma clang fp contract(off)

// Top-1 with its softmax probability for each row of F32 logits. Per row the output is four words:
// [non-finite flag, index, bits, probability bits]. The first three are those of the argmax kernel (the
// lowest NaN or infinity with its bits, else the lowest maximum, `>` only so -0.0 and +0.0 tie). The
// probability is 1 / sum(expf(v - top)) with the subtraction and expf in F32 as the host does and the sum
// in double; it is zero when the row is not finite.
//
// Each row is cut into segments of kSegment values and three launches share a device workspace:
//   A (segments x rows): per segment the lowest maximum and the lowest non-finite index, as one record.
//   B (segments x rows): reduce the row's records for the top value, then sum expf(v - top) over the segment.
//   C (rows): reduce the records again, sum the per-segment doubles in a fixed order, write the output.
// Records combine by the same rule everywhere (a later one wins only on a strictly larger value or an equal
// value at a lower index; the lowest non-finite index is a plain minimum), so the pick, flag, index and bits
// do not depend on the segmentation. Only the double summation order, hence the last bit of the
// probability, differs from a single-workgroup walk.
//
// Workspace layout: rows * segments records of four u32 (value bits, index, non-finite index, padding), then
// rows * segments doubles.
namespace {
constexpr uint32_t kThreads = 256u;
constexpr uint32_t kSegment = 2048u;
constexpr uint32_t kNone = 0xFFFFFFFFu;

struct Record {
    uint32_t value_bits;
    uint32_t index;
    uint32_t bad;
    uint32_t pad;
};

struct Shared {
    float value[kThreads];
    uint32_t index[kThreads];
    uint32_t bad[kThreads];
};

// Folds `other` into slot `t`: the lowest-index maximum and the lowest non-finite index.
__device__ void combine(Shared& s, uint32_t t, uint32_t u) {
    const uint32_t other = s.index[u];
    const float other_value = s.value[u];
    const uint32_t mine = s.index[t];
    if (other != kNone &&
        (mine == kNone || other_value > s.value[t] || (other_value == s.value[t] && other < mine))) {
        s.value[t] = other_value;
        s.index[t] = other;
    }
    if (s.bad[u] < s.bad[t]) s.bad[t] = s.bad[u];
}

__device__ void tree(Shared& s, uint32_t t) {
    __syncthreads();
    for (uint32_t stride = kThreads / 2u; stride > 0u; stride >>= 1) {
        if (t < stride) combine(s, t, t + stride);
        __syncthreads();
    }
}

// Reduces the `segments` records of the row to slot 0 of `s`. Each thread folds records t, t + kThreads, ...
// in rising order.
__device__ void reduce_records(Shared& s, const Record* __restrict__ records, uint32_t segments, uint32_t t) {
    float value = 0.0f;
    uint32_t index = kNone;
    uint32_t bad = kNone;
    for (uint32_t p = t; p < segments; p += kThreads) {
        const Record r = records[p];
        const float v = __uint_as_float(r.value_bits);
        if (r.index != kNone && (index == kNone || v > value)) {
            value = v;
            index = r.index;
        }
        if (r.bad < bad) bad = r.bad;
    }
    s.value[t] = value;
    s.index[t] = index;
    s.bad[t] = bad;
    tree(s, t);
}

__global__ __launch_bounds__(kThreads) void top1_segments(const float* __restrict__ logits, uint32_t vocabulary,
                                                          uint32_t segments, Record* __restrict__ work) {
    __shared__ Shared s;
    const uint32_t t = threadIdx.x;
    const float* row = logits + static_cast<uint64_t>(blockIdx.y) * vocabulary;
    const uint32_t begin = blockIdx.x * kSegment;
    const uint32_t end = min(begin + kSegment, vocabulary);
    float value = 0.0f;
    uint32_t index = kNone;
    uint32_t bad = kNone;
    // Each thread walks its indices in rising order, so its first maximum and first non-finite stay.
    for (uint32_t i = begin + t; i < end; i += kThreads) {
        const float v = row[i];
        if (!isfinite(v)) {
            if (bad == kNone) bad = i;
        } else if (index == kNone || v > value) {
            value = v;
            index = i;
        }
    }
    s.value[t] = value;
    s.index[t] = index;
    s.bad[t] = bad;
    tree(s, t);
    if (t == 0u) {
        Record& r = work[static_cast<uint64_t>(blockIdx.y) * segments + blockIdx.x];
        r.value_bits = __float_as_uint(s.value[0]);
        r.index = s.index[0];
        r.bad = s.bad[0];
        r.pad = 0u;
    }
}

__global__ __launch_bounds__(kThreads) void top1_sums(const float* __restrict__ logits, uint32_t vocabulary,
                                                      uint32_t segments, const Record* __restrict__ records,
                                                      double* __restrict__ sums) {
    __shared__ Shared s;
    __shared__ double partial[kThreads];
    const uint32_t t = threadIdx.x;
    const uint64_t slot = static_cast<uint64_t>(blockIdx.y) * segments;
    reduce_records(s, records + slot, segments, t);
    // Every thread reads the same shared words, so the branch is uniform across the workgroup.
    if (s.bad[0] != kNone) return;
    const float top = s.value[0];
    const float* row = logits + static_cast<uint64_t>(blockIdx.y) * vocabulary;
    const uint32_t begin = blockIdx.x * kSegment;
    const uint32_t end = min(begin + kSegment, vocabulary);
    double sum = 0.0;
    for (uint32_t i = begin + t; i < end; i += kThreads) {
        const float shifted = row[i] - top;
        sum += static_cast<double>(expf(shifted));
    }
    partial[t] = sum;
    __syncthreads();
    for (uint32_t stride = kThreads / 2u; stride > 0u; stride >>= 1) {
        if (t < stride) partial[t] += partial[t + stride];
        __syncthreads();
    }
    if (t == 0u) sums[slot + blockIdx.x] = partial[0];
}

__global__ __launch_bounds__(kThreads) void top1_finish(const float* __restrict__ logits, uint32_t vocabulary,
                                                        uint32_t segments, const Record* __restrict__ records,
                                                        const double* __restrict__ sums,
                                                        uint32_t* __restrict__ output) {
    __shared__ Shared s;
    __shared__ double partial[kThreads];
    const uint32_t t = threadIdx.x;
    const uint64_t slot = static_cast<uint64_t>(blockIdx.x) * segments;
    reduce_records(s, records + slot, segments, t);
    uint32_t* out = output + static_cast<uint64_t>(blockIdx.x) * 4u;
    if (s.bad[0] != kNone) {
        if (t == 0u) {
            out[0] = 1u;
            out[1] = s.bad[0];
            out[2] = __float_as_uint(logits[static_cast<uint64_t>(blockIdx.x) * vocabulary + s.bad[0]]);
            out[3] = 0u;
        }
        return;
    }
    double sum = 0.0;
    for (uint32_t p = t; p < segments; p += kThreads) sum += sums[slot + p];
    partial[t] = sum;
    __syncthreads();
    for (uint32_t stride = kThreads / 2u; stride > 0u; stride >>= 1) {
        if (t < stride) partial[t] += partial[t + stride];
        __syncthreads();
    }
    if (t == 0u) {
        out[0] = 0u;
        out[1] = s.index[0];
        out[2] = 0u;
        out[3] = __float_as_uint(static_cast<float>(1.0 / partial[0]));
    }
}
}  // namespace

extern "C" int32_t atlas_hip_top1_rows_v2(const void* logits, uint64_t logits_offset, uint64_t vocabulary,
                                          uint64_t rows, void* output, uint64_t output_offset, void* work,
                                          uint64_t work_bytes) {
    const uint64_t max = static_cast<uint64_t>(std::numeric_limits<size_t>::max());
    const uint64_t segments = vocabulary == 0u ? 0u : (vocabulary + kSegment - 1u) / kSegment;
    if (logits == nullptr || output == nullptr || work == nullptr || vocabulary == 0u || vocabulary >= kNone ||
        rows == 0u || rows > 0xFFFFu || logits_offset > max || output_offset > max || logits_offset % 4u != 0u ||
        output_offset % 4u != 0u || vocabulary > (max - logits_offset) / 4u / rows ||
        reinterpret_cast<uintptr_t>(work) % 16u != 0u || work_bytes < rows * segments * (sizeof(Record) + 8u)) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    const float* from = reinterpret_cast<const float*>(static_cast<const unsigned char*>(logits) + logits_offset);
    uint32_t* to = reinterpret_cast<uint32_t*>(static_cast<unsigned char*>(output) + output_offset);
    Record* records = static_cast<Record*>(work);
    double* sums = reinterpret_cast<double*>(records + rows * segments);
    const uint32_t count = static_cast<uint32_t>(segments);
    const uint32_t width = static_cast<uint32_t>(vocabulary);
    const dim3 grid(count, static_cast<uint32_t>(rows));
    int32_t status = ATLAS_HIP_LAUNCH(top1_segments, grid, dim3(kThreads), 0, nullptr, from, width, count, records);
    if (status != 0) return status;
    status = ATLAS_HIP_LAUNCH(top1_sums, grid, dim3(kThreads), 0, nullptr, from, width, count,
                              static_cast<const Record*>(records), sums);
    if (status != 0) return status;
    return ATLAS_HIP_LAUNCH(top1_finish, dim3(static_cast<uint32_t>(rows)), dim3(kThreads), 0, nullptr, from, width,
                            count, static_cast<const Record*>(records), static_cast<const double*>(sums), to);
}
