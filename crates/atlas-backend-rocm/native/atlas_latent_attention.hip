#include "atlas_hip_bf16.h"
#include "atlas_hip_bridge.h"
#include <hip/hip_runtime.h>
#include <cmath>
#include <limits>

#pragma clang fp contract(off)

namespace {
constexpr uint64_t kBlock = 128u;
constexpr uint64_t kMaxPairs = 256u;
constexpr uint64_t kMaxPosition = 16777216u;

struct Frequencies {
    float values[kMaxPairs];
};

__device__ float dot_blocked(const float* a, const float* b, uint64_t n) {
    float total = 0.0f;
    for (uint64_t low = 0; low < n; low += kBlock) {
        const uint64_t high = low + kBlock < n ? low + kBlock : n;
        float partial = 0.0f;
        for (uint64_t k = low; k < high; ++k) partial = __fadd_rn(partial, __fmul_rn(a[k], b[k]));
        total = __fadd_rn(total, partial);
    }
    return total;
}

__global__ void unweighted_rms(const float* x, uint64_t rows, uint64_t features, float epsilon,
                               uint32_t bf16_rounding, float* y) {
    for (uint64_t row = 0; row < rows; ++row) {
        const float* source = x + row * features;
        if (bf16_rounding != 0u) {
            float total = 0.0f;
            for (uint64_t low = 0; low < features; low += kBlock) {
                const uint64_t high = low + kBlock < features ? low + kBlock : features;
                float partial = 0.0f;
                for (uint64_t k = low; k < high; ++k) {
                    partial = __fadd_rn(partial, atlas_bf16_round(__fmul_rn(source[k], source[k])));
                }
                total = __fadd_rn(total, partial);
            }
            const float mean = atlas_bf16_round(__fdiv_rn(total, static_cast<float>(features)));
            const float shifted = atlas_bf16_round(__fadd_rn(mean, epsilon));
            const float scale = atlas_bf16_round(__fdiv_rn(1.0f, sqrtf(shifted)));
            for (uint64_t i = 0; i < features; ++i) {
                y[row * features + i] = atlas_bf16_round(__fmul_rn(source[i], scale));
            }
            continue;
        }
        const float mean = __fdiv_rn(dot_blocked(source, source, features), static_cast<float>(features));
        const float scale = __fdiv_rn(1.0f, sqrtf(__fadd_rn(mean, epsilon)));
        for (uint64_t i = 0; i < features; ++i) y[row * features + i] = __fmul_rn(source[i], scale);
    }
}

__global__ void tail_rotary(const float* x, uint64_t rows, uint64_t width, uint64_t dims, uint64_t pairs,
                            float position, uint32_t inverse, Frequencies frequencies, float* y) {
    const uint64_t tail = width - dims;
    for (uint64_t row = 0; row < rows; ++row) {
        const float* source = x + row * width;
        float* target = y + row * width;
        for (uint64_t i = 0; i < tail; ++i) target[i] = source[i];
        for (uint64_t pair = 0; pair < pairs; ++pair) {
            const float theta = __fmul_rn(position, frequencies.values[pair]);
            const float cosine = cosf(theta);
            const float sine = inverse != 0u ? -sinf(theta) : sinf(theta);
            const float a = source[tail + 2u * pair];
            const float b = source[tail + 2u * pair + 1u];
            target[tail + 2u * pair] = __fsub_rn(__fmul_rn(a, cosine), __fmul_rn(b, sine));
            target[tail + 2u * pair + 1u] = __fadd_rn(__fmul_rn(a, sine), __fmul_rn(b, cosine));
        }
    }
}

__device__ float score_of(const float* q, const float* key, uint64_t head_dim, float scale) {
    return __fmul_rn(dot_blocked(q, key, head_dim), scale);
}

__global__ void sink_attention(const float* q, const float* keys, const unsigned char* sinks,
                               uint32_t sink_dtype, uint64_t heads, uint64_t head_dim,
                               uint64_t key_count, float scale, uint32_t bf16_rounding, float* y) {
    for (uint64_t head = 0; head < heads; ++head) {
        const float* query = q + head * head_dim;
        float maximum = -INFINITY;
        for (uint64_t j = 0; j < key_count; ++j) {
            maximum = fmaxf(maximum, score_of(query, keys + j * head_dim, head_dim, scale));
        }
        float denominator = 0.0f;
        for (uint64_t j = 0; j < key_count; ++j) {
            const float score = score_of(query, keys + j * head_dim, head_dim, scale);
            denominator = __fadd_rn(denominator, expf(__fsub_rn(score, maximum)));
        }
        float* out = y + head * head_dim;
        for (uint64_t d = 0; d < head_dim; ++d) out[d] = 0.0f;
        for (uint64_t j = 0; j < key_count; ++j) {
            const float* key = keys + j * head_dim;
            float probability = expf(__fsub_rn(score_of(query, key, head_dim, scale), maximum));
            if (bf16_rounding != 0u) probability = atlas_bf16_round(probability);
            for (uint64_t d = 0; d < head_dim; ++d) out[d] = __fadd_rn(out[d], __fmul_rn(probability, key[d]));
        }
        const float sink = sink_dtype == 1u
            ? reinterpret_cast<const float*>(sinks)[head]
            : __uint_as_float(static_cast<uint32_t>(reinterpret_cast<const uint16_t*>(sinks)[head]) << 16u);
        denominator = __fadd_rn(denominator, expf(__fsub_rn(sink, maximum)));
        for (uint64_t d = 0; d < head_dim; ++d) {
            const float result = __fdiv_rn(out[d], denominator);
            out[d] = bf16_rounding != 0u ? atlas_bf16_round(result) : result;
        }
    }
}

bool valid_span(const void* p, uint64_t offset, uint64_t count, uint64_t element) {
    const uint64_t max = static_cast<uint64_t>(std::numeric_limits<size_t>::max());
    return p != nullptr && count != 0u && offset <= max && count <= (max - offset) / element;
}
const float* input_at(const void* p, uint64_t offset) {
    return reinterpret_cast<const float*>(static_cast<const unsigned char*>(p) + offset);
}
float* output_at(void* p, uint64_t offset) {
    return reinterpret_cast<float*>(static_cast<unsigned char*>(p) + offset);
}
bool positive_finite(float value) { return std::isfinite(value) && value > 0.0f; }
}  // namespace

extern "C" int32_t atlas_hip_unweighted_rms_v1(const void* input, uint64_t input_offset, uint64_t rows,
                                               uint64_t features, float epsilon, uint32_t bf16_rounding,
                                               void* output, uint64_t output_offset) {
    if (rows == 0u || features == 0u || rows > UINT64_MAX / features || !positive_finite(epsilon) ||
        bf16_rounding > 1u) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    const uint64_t count = rows * features;
    if (!valid_span(input, input_offset, count, 4u) || !valid_span(output, output_offset, count, 4u)) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    hipLaunchKernelGGL(unweighted_rms, dim3(1), dim3(1), 0, nullptr, input_at(input, input_offset), rows,
                       features, epsilon, bf16_rounding, output_at(output, output_offset));
    return static_cast<int32_t>(hipGetLastError());
}

extern "C" int32_t atlas_hip_tail_rotary_v1(const void* input, uint64_t input_offset, uint64_t rows,
                                            uint64_t width, uint64_t dims, const float* inverse_frequencies,
                                            uint64_t pairs, uint64_t position, uint32_t inverse, void* output,
                                            uint64_t output_offset) {
    if (rows == 0u || width == 0u || rows > UINT64_MAX / width || dims == 0u || dims % 2u != 0u ||
        dims > width || pairs != dims / 2u || pairs > kMaxPairs || inverse_frequencies == nullptr ||
        position > kMaxPosition) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    const uint64_t count = rows * width;
    if (!valid_span(input, input_offset, count, 4u) || !valid_span(output, output_offset, count, 4u)) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    Frequencies frequencies;
    for (uint64_t i = 0; i < kMaxPairs; ++i) frequencies.values[i] = i < pairs ? inverse_frequencies[i] : 0.0f;
    hipLaunchKernelGGL(tail_rotary, dim3(1), dim3(1), 0, nullptr, input_at(input, input_offset), rows, width,
                       dims, pairs, static_cast<float>(position), inverse, frequencies,
                       output_at(output, output_offset));
    return static_cast<int32_t>(hipGetLastError());
}

extern "C" int32_t atlas_hip_sink_attention_v1(const void* query, uint64_t query_offset, const void* keys,
                                               uint64_t key_offset, const void* sinks, uint64_t sink_offset,
                                               uint32_t sink_dtype, uint64_t heads, uint64_t head_dim,
                                               uint64_t key_count, float scale, uint32_t bf16_rounding,
                                               void* output, uint64_t output_offset) {
    if ((sink_dtype != 1u && sink_dtype != 2u) || heads == 0u || head_dim == 0u || key_count == 0u ||
        heads > UINT64_MAX / head_dim || key_count > UINT64_MAX / head_dim || !positive_finite(scale) ||
        bf16_rounding > 1u) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    if (!valid_span(query, query_offset, heads * head_dim, 4u) ||
        !valid_span(keys, key_offset, key_count * head_dim, 4u) ||
        !valid_span(sinks, sink_offset, heads, sink_dtype == 1u ? 4u : 2u) ||
        !valid_span(output, output_offset, heads * head_dim, 4u)) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    hipLaunchKernelGGL(sink_attention, dim3(1), dim3(1), 0, nullptr, input_at(query, query_offset),
                       input_at(keys, key_offset),
                       static_cast<const unsigned char*>(sinks) + sink_offset, sink_dtype, heads, head_dim,
                       key_count, scale, bf16_rounding, output_at(output, output_offset));
    return static_cast<int32_t>(hipGetLastError());
}
