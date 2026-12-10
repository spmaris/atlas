#include "atlas_hip_bridge.h"
#include "atlas_qwen4_common.h"

#pragma clang fp contract(off)

namespace {
constexpr uint32_t kMaxHeadDim = 256u;

// `x` (head_dim values in LDS) scaled by the plain-sum inverse RMS and (1 + weight), rounded. The
// caller supplies `inverse_slot` (one float of LDS) and a barrier-safe context: every thread calls it.
__device__ inline void head_norm(float* x, float* inverse_slot, const unsigned char* weight, uint64_t head_dim,
                                 float epsilon, uint32_t dtype, uint32_t bf16) {
    __syncthreads();
    if (threadIdx.x == 0u) {
        float sum = 0.0f;
        for (uint64_t i = 0; i < head_dim; ++i) sum = __fadd_rn(sum, __fmul_rn(x[i], x[i]));
        *inverse_slot =
            __fdiv_rn(1.0f, sqrtf(__fadd_rn(__fdiv_rn(sum, static_cast<float>(head_dim)), epsilon)));
    }
    __syncthreads();
    float value = 0.0f;
    if (threadIdx.x < head_dim) {
        value = atlas_q4_round(
            __fmul_rn(__fmul_rn(x[threadIdx.x], *inverse_slot), __fadd_rn(1.0f, atlas_q4_weight(weight, threadIdx.x, dtype))),
            bf16);
    }
    __syncthreads();
    if (threadIdx.x < head_dim) x[threadIdx.x] = value;
    __syncthreads();
}

// Rotate-half RoPE of the first `rotary` values of `x` at `position`, in place (LDS).
__device__ inline void rotate(float* x, uint64_t rotary, float base, float position, uint32_t bf16) {
    const uint64_t half = rotary / 2u;
    float result = 0.0f;
    const bool active = threadIdx.x < rotary;
    if (active) {
        const uint64_t i = threadIdx.x;
        const uint64_t pair = i < half ? i : i - half;
        const float exponent = __fdiv_rn(static_cast<float>(2u * pair), static_cast<float>(rotary));
        const float frequency = __fdiv_rn(1.0f, static_cast<float>(pow(static_cast<double>(base), static_cast<double>(exponent))));
        const float angle = __fmul_rn(position, frequency);
        const float cosine = atlas_q4_round(atlas_cos_rounded(angle), bf16);
        const float sine = atlas_q4_round(atlas_sin_rounded(angle), bf16);
        const float rotated = i < half ? -x[i + half] : x[i - half];
        result = atlas_q4_round(__fadd_rn(atlas_q4_round(__fmul_rn(x[i], cosine), bf16),
                                          atlas_q4_round(__fmul_rn(rotated, sine), bf16)),
                                bf16);
    }
    __syncthreads();
    if (active) x[threadIdx.x] = result;
    __syncthreads();
}

// One workgroup per kv head: normed, rotated key and the value land in the cache row of `position`.
__global__ void prepare_row(const float* key, const float* value, const unsigned char* norm_key,
                            uint64_t kv_heads, uint64_t head_dim, uint64_t rotary, float epsilon, float base,
                            float position, uint64_t row, uint32_t dtype, uint32_t bf16, float* keys, float* values) {
    __shared__ float x[kMaxHeadDim];
    __shared__ float inverse;
    const uint64_t kh = blockIdx.x;
    if (threadIdx.x < head_dim) x[threadIdx.x] = key[kh * head_dim + threadIdx.x];
    head_norm(x, &inverse, norm_key, head_dim, epsilon, dtype, bf16);
    rotate(x, rotary, base, position, bf16);
    if (threadIdx.x < head_dim) {
        keys[row * kv_heads * head_dim + kh * head_dim + threadIdx.x] = x[threadIdx.x];
        values[row * kv_heads * head_dim + kh * head_dim + threadIdx.x] = value[kh * head_dim + threadIdx.x];
    }
}

// Score of cached position `t` for the query in LDS: r(r(dot) * scale), a plain sequential chain.
__device__ inline float score_at(const float* keys, uint64_t t, uint64_t kv_heads, uint64_t kh, uint64_t head_dim,
                                 const float* q, float scale, uint32_t bf16) {
    const float* row = keys + (t * kv_heads + kh) * head_dim;
    float dot = 0.0f;
    for (uint64_t i = 0; i < head_dim; ++i) dot = __fadd_rn(dot, __fmul_rn(row[i], q[i]));
    return atlas_q4_round(__fmul_rn(atlas_q4_round(dot, bf16), scale), bf16);
}

// One workgroup per query head. Softmax and the value sum must add in position order, so the
// scores are recomputed per 256-position chunk in three passes (max, total, weighted sum) rather
// than stored: any context length fits without scratch.
__global__ void attend(const float* gated_query, const float* keys, const float* values,
                       const unsigned char* norm_query, uint64_t heads, uint64_t kv_heads, uint64_t head_dim,
                       uint64_t rotary, float epsilon, float base, float position, float scale, uint64_t length,
                       uint32_t dtype, uint32_t bf16, float* output) {
    __shared__ float q[kMaxHeadDim];
    __shared__ float chunk[atlas_q4_threads];
    __shared__ float shared_max;
    __shared__ float shared_total;
    __shared__ float inverse;
    const uint64_t head = blockIdx.x;
    const uint64_t kh = head / (heads / kv_heads);
    if (threadIdx.x < head_dim) q[threadIdx.x] = gated_query[head * 2u * head_dim + threadIdx.x];
    head_norm(q, &inverse, norm_query, head_dim, epsilon, dtype, bf16);
    rotate(q, rotary, base, position, bf16);

    float maximum = -INFINITY;
    for (uint64_t first = 0; first < length; first += atlas_q4_threads) {
        const uint64_t t = first + threadIdx.x;
        chunk[threadIdx.x] = t < length ? score_at(keys, t, kv_heads, kh, head_dim, q, scale, bf16) : -INFINITY;
        __syncthreads();
        if (threadIdx.x == 0u) {
            for (uint32_t i = 0; i < atlas_q4_threads; ++i) maximum = fmaxf(maximum, chunk[i]);
        }
        __syncthreads();
    }
    if (threadIdx.x == 0u) shared_max = maximum;
    __syncthreads();
    maximum = shared_max;

    float total = 0.0f;
    for (uint64_t first = 0; first < length; first += atlas_q4_threads) {
        const uint64_t t = first + threadIdx.x;
        chunk[threadIdx.x] =
            t < length ? atlas_exp_rounded(__fsub_rn(score_at(keys, t, kv_heads, kh, head_dim, q, scale, bf16), maximum))
                       : 0.0f;
        __syncthreads();
        if (threadIdx.x == 0u) {
            const uint64_t count = length - first < atlas_q4_threads ? length - first : atlas_q4_threads;
            for (uint64_t i = 0; i < count; ++i) total = __fadd_rn(total, chunk[i]);
        }
        __syncthreads();
    }
    if (threadIdx.x == 0u) shared_total = total;
    __syncthreads();
    total = shared_total;

    float accumulator = 0.0f;
    for (uint64_t first = 0; first < length; first += atlas_q4_threads) {
        const uint64_t t = first + threadIdx.x;
        chunk[threadIdx.x] =
            t < length ? atlas_q4_round(__fdiv_rn(atlas_exp_rounded(__fsub_rn(score_at(keys, t, kv_heads, kh, head_dim, q, scale, bf16), maximum)), total), bf16)
                       : 0.0f;
        __syncthreads();
        if (threadIdx.x < head_dim) {
            const uint64_t count = length - first < atlas_q4_threads ? length - first : atlas_q4_threads;
            for (uint64_t i = 0; i < count; ++i) {
                accumulator = __fadd_rn(
                    accumulator, __fmul_rn(chunk[i], values[((first + i) * kv_heads + kh) * head_dim + threadIdx.x]));
            }
        }
        __syncthreads();
    }
    if (threadIdx.x < head_dim) {
        const float gate = gated_query[head * 2u * head_dim + head_dim + threadIdx.x];
        output[head * head_dim + threadIdx.x] =
            atlas_q4_round(__fmul_rn(atlas_q4_round(accumulator, bf16), atlas_q4_round(atlas_q4_sigmoid(gate), bf16)), bf16);
    }
}
}  // namespace

extern "C" int32_t atlas_hip_grouped_attention_v1(
    const void* gated_query, uint64_t gated_query_offset, const void* key, uint64_t key_offset, const void* value,
    uint64_t value_offset, const void* norm_query, uint64_t norm_query_offset, const void* norm_key,
    uint64_t norm_key_offset, uint64_t heads, uint64_t kv_heads, uint64_t head_dim, uint64_t rotary_dim,
    float epsilon, float rope_base, float scale, uint64_t position, uint64_t max_context, uint32_t dtype,
    uint32_t bf16_rounding, void* keys, uint64_t keys_offset, void* values, uint64_t values_offset, void* output,
    uint64_t output_offset) {
    const uint64_t element = dtype == 2u ? 2u : 4u;
    if ((dtype != 1u && dtype != 2u) || bf16_rounding > 1u || heads == 0u || kv_heads == 0u || heads % kv_heads != 0u ||
        head_dim == 0u || head_dim > kMaxHeadDim || rotary_dim == 0u || rotary_dim % 2u != 0u || rotary_dim > head_dim ||
        !atlas_positive_finite(epsilon) || !std::isfinite(rope_base) || rope_base <= 1.0f || !std::isfinite(scale) ||
        position >= max_context || position >= (1ull << 24) || max_context > UINT64_MAX / (kv_heads * head_dim)) {
        return atlas_q4_invalid();
    }
    const uint64_t cache = max_context * kv_heads * head_dim;
    if (!atlas_q4_valid_span(gated_query, gated_query_offset, heads * 2u * head_dim, 4u) ||
        !atlas_q4_valid_span(key, key_offset, kv_heads * head_dim, 4u) ||
        !atlas_q4_valid_span(value, value_offset, kv_heads * head_dim, 4u) ||
        !atlas_q4_valid_span(norm_query, norm_query_offset, head_dim, element) ||
        !atlas_q4_valid_span(norm_key, norm_key_offset, head_dim, element) ||
        !atlas_q4_valid_span(keys, keys_offset, cache, 4u) || !atlas_q4_valid_span(values, values_offset, cache, 4u) ||
        !atlas_q4_valid_span(output, output_offset, heads * head_dim, 4u)) {
        return atlas_q4_invalid();
    }
    float* key_cache = atlas_output_at(keys, keys_offset);
    float* value_cache = atlas_output_at(values, values_offset);
    const float where = static_cast<float>(position);
    const int32_t prepared = ATLAS_HIP_LAUNCH(
        prepare_row, dim3(static_cast<uint32_t>(kv_heads)), dim3(atlas_q4_threads), 0, nullptr,
        atlas_input_at(key, key_offset), atlas_input_at(value, value_offset), atlas_bytes_at(norm_key, norm_key_offset),
        kv_heads, head_dim, rotary_dim, epsilon, rope_base, where, position, dtype, bf16_rounding, key_cache,
        value_cache);
    if (prepared != 0) return prepared;
    return ATLAS_HIP_LAUNCH(
        attend, dim3(static_cast<uint32_t>(heads)), dim3(atlas_q4_threads), 0, nullptr,
        atlas_input_at(gated_query, gated_query_offset), key_cache, value_cache,
        atlas_bytes_at(norm_query, norm_query_offset), heads, kv_heads, head_dim, rotary_dim, epsilon, rope_base, where,
        scale, position + 1u, dtype, bf16_rounding, atlas_output_at(output, output_offset));
}
