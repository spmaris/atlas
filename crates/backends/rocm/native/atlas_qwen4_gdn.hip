#include "atlas_hip_bridge.h"
#include "atlas_qwen4_common.h"

#pragma clang fp contract(off)

namespace {
constexpr uint32_t kMaxDim = 256u;
constexpr uint32_t kMaxTaps = 8u;
constexpr uint32_t kCachedDim = 128u;  // key dimension whose state column fits in registers

__device__ inline float softplus(float x) {
    return x > 20.0f ? x : static_cast<float>(log1p(static_cast<double>(atlas_exp_rounded(x))));
}

// One workgroup per key head. It owns that head's q/k conv channels and the v channels of the
// `repeat` value heads that share it, so every conv-tail and recurrent-state element has exactly
// one writer and no scratch buffer is needed. Value column `j` of one head is one thread: its
// chains over the key dimension are the CPU reference's plain left-to-right sums. With `Cached` (key
// dimension 128) a thread loads its whole state column before the conv phase, so those reads are in
// flight while the conv runs, and writes the updated column once: the intermediate decayed store of the
// uncached loop is dead (overwritten by the update of the same element) and its reload is the value
// already in the register.
template <bool Cached>
__global__ __launch_bounds__(atlas_q4_threads) void gated_delta_net(const float* qkv, const float* z, const float* beta_logits, const float* alpha,
                                const unsigned char* conv, const unsigned char* a_log, const unsigned char* dt_bias,
                                const unsigned char* norm, uint64_t key_heads, uint64_t value_heads,
                                uint64_t key_dim, uint64_t value_dim, uint64_t kernel, float l2_epsilon,
                                float norm_epsilon, float query_scale, uint32_t dtype, uint32_t bf16,
                                float* conv_state, float* recurrent, float* output) {
    __shared__ float q[kMaxDim];
    __shared__ float k[kMaxDim];
    __shared__ float v[kMaxDim];
    __shared__ float head_out[kMaxDim];
    __shared__ float inverse[2];
    __shared__ float head_beta[kMaxDim];
    __shared__ float head_decay[kMaxDim];
    const uint64_t kh = blockIdx.x;
    const uint64_t repeat = value_heads / key_heads;
    const uint64_t key_width = key_heads * key_dim;
    const uint64_t keep = kernel - 1u;
    const uint64_t v_items = repeat * value_dim;
    const uint64_t local = threadIdx.x / value_dim;
    const uint64_t j = threadIdx.x % value_dim;
    const bool active = threadIdx.x < v_items;
    const uint64_t head = kh * repeat + local;
    float* state = recurrent + head * key_dim * value_dim;
    float column[Cached ? kCachedDim : 1];
    if constexpr (Cached) {
        if (active) {
#pragma unroll
            for (uint32_t i = 0; i < kCachedDim; ++i) column[i] = state[i * value_dim + j];
        }
    }

    // Gate and decay (double exp) formed once by one lane; barriers after the conv publish them.
    if (threadIdx.x < repeat) {
        const uint64_t h = kh * repeat + threadIdx.x;
        head_beta[threadIdx.x] = atlas_q4_round(atlas_q4_sigmoid(beta_logits[h]), bf16);
        const float rate = __fmul_rn(-atlas_exp_rounded(atlas_q4_weight(a_log, h, dtype)),
                                     softplus(__fadd_rn(alpha[h], atlas_q4_weight(dt_bias, h, dtype))));
        head_decay[threadIdx.x] = atlas_exp_rounded(rate);
    }

    // Causal depthwise conv + SiLU of this block's channels; the tail shifts in place.
    const uint64_t items = 2u * key_dim + v_items;
    for (uint64_t item = threadIdx.x; item < items; item += blockDim.x) {
        uint64_t channel;
        if (item < key_dim) {
            channel = kh * key_dim + item;
        } else if (item < 2u * key_dim) {
            channel = key_width + kh * key_dim + (item - key_dim);
        } else {
            channel = 2u * key_width + kh * v_items + (item - 2u * key_dim);
        }
        float taps[kMaxTaps];
        float* tail = conv_state + channel * keep;
        float accumulator = 0.0f;
        for (uint64_t t = 0; t < keep; ++t) {
            taps[t] = tail[t];
            accumulator = __fadd_rn(accumulator, __fmul_rn(taps[t], atlas_q4_weight(conv, channel * kernel + t, dtype)));
        }
        const float x = qkv[channel];
        accumulator = __fadd_rn(accumulator, __fmul_rn(x, atlas_q4_weight(conv, channel * kernel + keep, dtype)));
        const float activated = atlas_q4_round(atlas_q4_silu(atlas_q4_round(accumulator, bf16)), bf16);
        for (uint64_t t = 0; t + 1u < keep; ++t) tail[t] = taps[t + 1u];
        tail[keep - 1u] = x;
        if (item < key_dim) {
            q[item] = activated;
        } else if (item < 2u * key_dim) {
            k[item - key_dim] = activated;
        } else {
            v[item - 2u * key_dim] = activated;
        }
    }
    __syncthreads();
    if (threadIdx.x < 2u) {
        const float* source = threadIdx.x == 0u ? q : k;
        float sum = 0.0f;
        for (uint64_t i = 0; i < key_dim; ++i) sum = __fadd_rn(sum, __fmul_rn(source[i], source[i]));
        inverse[threadIdx.x] = __fdiv_rn(1.0f, sqrtf(__fadd_rn(sum, l2_epsilon)));
    }
    __syncthreads();
    for (uint64_t i = threadIdx.x; i < key_dim; i += blockDim.x) {
        q[i] = __fmul_rn(__fmul_rn(q[i], inverse[0]), query_scale);
        k[i] = __fmul_rn(k[i], inverse[1]);
    }
    __syncthreads();

    if (active) {
        const float beta = head_beta[local];
        const float decay = head_decay[local];
        float kv = 0.0f;
        float result = 0.0f;
        if constexpr (Cached) {
#pragma unroll
            for (uint32_t i = 0; i < kCachedDim; ++i) {
                column[i] = __fmul_rn(column[i], decay);
                kv = __fadd_rn(kv, __fmul_rn(column[i], k[i]));
                if ((i & 15u) == 15u) asm volatile("" ::: "memory");  // keep k/q reads near their use
            }
            const float delta = __fmul_rn(__fsub_rn(v[threadIdx.x], kv), beta);
#pragma unroll
            for (uint32_t i = 0; i < kCachedDim; ++i) {
                column[i] = __fadd_rn(column[i], __fmul_rn(k[i], delta));
                state[i * value_dim + j] = column[i];
                result = __fadd_rn(result, __fmul_rn(column[i], q[i]));
                if ((i & 15u) == 15u) asm volatile("" ::: "memory");
            }
        } else {
            for (uint64_t i = 0; i < key_dim; ++i) {
                const float decayed = __fmul_rn(state[i * value_dim + j], decay);
                state[i * value_dim + j] = decayed;
                kv = __fadd_rn(kv, __fmul_rn(decayed, k[i]));
            }
            const float delta = __fmul_rn(__fsub_rn(v[threadIdx.x], kv), beta);
            for (uint64_t i = 0; i < key_dim; ++i) {
                const float updated = __fadd_rn(state[i * value_dim + j], __fmul_rn(k[i], delta));
                state[i * value_dim + j] = updated;
                result = __fadd_rn(result, __fmul_rn(updated, q[i]));
            }
        }
        head_out[threadIdx.x] = atlas_q4_round(result, bf16);
    }
    __syncthreads();
    if (active) {
        float sum = 0.0f;
        for (uint64_t i = 0; i < value_dim; ++i) {
            const float value = head_out[local * value_dim + i];
            sum = __fadd_rn(sum, __fmul_rn(value, value));
        }
        const float scale = __fdiv_rn(1.0f, sqrtf(__fadd_rn(__fdiv_rn(sum, static_cast<float>(value_dim)), norm_epsilon)));
        const float normed = atlas_q4_round(__fmul_rn(head_out[threadIdx.x], scale), bf16);
        const float scaled = atlas_q4_round(__fmul_rn(atlas_q4_weight(norm, j, dtype), normed), bf16);
        output[head * value_dim + j] = atlas_q4_round(__fmul_rn(scaled, atlas_q4_sigmoid(z[head * value_dim + j])), bf16);
    }
}
}  // namespace

extern "C" int32_t atlas_hip_gated_delta_net_v1(
    const void* qkv, uint64_t qkv_offset, const void* z, uint64_t z_offset, const void* beta, uint64_t beta_offset,
    const void* alpha, uint64_t alpha_offset, const void* conv, uint64_t conv_offset, const void* a_log,
    uint64_t a_log_offset, const void* dt_bias, uint64_t dt_bias_offset, const void* norm, uint64_t norm_offset,
    uint64_t key_heads, uint64_t value_heads, uint64_t key_dim, uint64_t value_dim, uint64_t kernel,
    float l2_epsilon, float norm_epsilon, float query_scale, uint32_t dtype, uint32_t bf16_rounding,
    void* conv_state, uint64_t conv_state_offset, void* recurrent, uint64_t recurrent_offset, void* output,
    uint64_t output_offset) {
    const uint64_t element = dtype == 2u ? 2u : 4u;
    if ((dtype != 1u && dtype != 2u) || bf16_rounding > 1u || key_heads == 0u || value_heads == 0u ||
        value_heads % key_heads != 0u || key_dim == 0u || key_dim > kMaxDim || value_dim == 0u ||
        value_heads / key_heads > kMaxDim / value_dim || kernel < 2u || kernel > kMaxTaps + 1u ||
        !atlas_positive_finite(l2_epsilon) || !atlas_positive_finite(norm_epsilon) || !std::isfinite(query_scale) ||
        value_heads > UINT64_MAX / (value_dim * key_dim)) {
        return atlas_q4_invalid();
    }
    const uint64_t key_width = key_heads * key_dim;
    const uint64_t value_width = value_heads * value_dim;
    const uint64_t channels = 2u * key_width + value_width;
    if (!atlas_q4_valid_span(qkv, qkv_offset, channels, 4u) || !atlas_q4_valid_span(z, z_offset, value_width, 4u) ||
        !atlas_q4_valid_span(beta, beta_offset, value_heads, 4u) ||
        !atlas_q4_valid_span(alpha, alpha_offset, value_heads, 4u) ||
        !atlas_q4_valid_span(conv, conv_offset, channels * kernel, element) ||
        !atlas_q4_valid_span(a_log, a_log_offset, value_heads, element) ||
        !atlas_q4_valid_span(dt_bias, dt_bias_offset, value_heads, element) ||
        !atlas_q4_valid_span(norm, norm_offset, value_dim, element) ||
        !atlas_q4_valid_span(conv_state, conv_state_offset, channels * (kernel - 1u), 4u) ||
        !atlas_q4_valid_span(recurrent, recurrent_offset, value_heads * key_dim * value_dim, 4u) ||
        !atlas_q4_valid_span(output, output_offset, value_width, 4u)) {
        return atlas_q4_invalid();
    }
    const auto run = key_dim == kCachedDim ? gated_delta_net<true> : gated_delta_net<false>;
    return ATLAS_HIP_LAUNCH(
        run, dim3(static_cast<uint32_t>(key_heads)), dim3(atlas_q4_threads), 0, nullptr,
        atlas_input_at(qkv, qkv_offset), atlas_input_at(z, z_offset), atlas_input_at(beta, beta_offset),
        atlas_input_at(alpha, alpha_offset), atlas_bytes_at(conv, conv_offset), atlas_bytes_at(a_log, a_log_offset),
        atlas_bytes_at(dt_bias, dt_bias_offset), atlas_bytes_at(norm, norm_offset), key_heads, value_heads, key_dim,
        value_dim, kernel, l2_epsilon, norm_epsilon, query_scale, dtype, bf16_rounding,
        atlas_output_at(conv_state, conv_state_offset), atlas_output_at(recurrent, recurrent_offset),
        atlas_output_at(output, output_offset));
}
