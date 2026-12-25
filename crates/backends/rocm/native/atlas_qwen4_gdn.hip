#include "atlas_hip_bridge.h"
#include "atlas_qwen4_common.h"

#include <atomic>
#include <type_traits>

#pragma clang fp contract(off)

namespace {
constexpr uint32_t kMaxDim = 256u;
constexpr uint32_t kMaxTaps = 8u;
constexpr uint32_t kAheadTaps = 3u;  // conv tail length preloaded before the gate (kernel 4)
constexpr uint32_t kGdnEarlyStreams = 1u;  // most rows (streams) whose GDN launch loads its state early
constexpr uint32_t kCachedDim = 128u;  // key dimension whose state column fits in registers
constexpr uint32_t kGdnRowsMax = 16u;
// Cached launches use 512 conv/recurrence threads plus one wave that forms the gates. The conv items
// (2 * key_dim + v_items) must fit in the lanes below that wave so the two never share a thread.
constexpr uint32_t kGdnWideThreads = 544u;
constexpr uint32_t kGdnGateLanes = 32u;
static_assert(2u * kCachedDim + kMaxDim <= kGdnWideThreads - kGdnGateLanes, "gate lanes overlap conv items");
// Stream counts for which the streams form runs faster with atlas_q4_threads per block than with the wide block.
constexpr uint32_t kGdnNarrowFirst = 4u;
constexpr uint32_t kGdnNarrowLast = 12u;
// The fused form stays faster with the narrow block at every larger count.
constexpr uint32_t kGdnFusedNarrowLast = kGdnRowsMax;

// Per-token activations and outputs of up to kGdnRowsMax consecutive tokens, walked in order.
struct GdnRows {
    const float* qkv[kGdnRowsMax];
    const float* z[kGdnRowsMax];
    const float* beta[kGdnRowsMax];
    const float* alpha[kGdnRowsMax];
    float* output[kGdnRowsMax];
    uint32_t count;
};

// With `count` set, block row y runs row y of `GdnRows` alone against its own stream's state.
struct GdnStates {
    float* conv[kGdnRowsMax];
    float* recurrent[kGdnRowsMax];
    uint32_t count;
};

// Rows form only: where non-null, `conv[r]` and `recurrent[r]` receive the conv tail and recurrent state as they
// stand after row r of `GdnRows`, laid out as the live state. Each block stores the slice it owns.
struct GdnSnaps {
    float* conv[kGdnRowsMax];
    float* recurrent[kGdnRowsMax];
};

__device__ inline float softplus(float x) {
    return x > 20.0f ? x : static_cast<float>(log1p(static_cast<double>(atlas_exp_rounded(x))));
}

#include "atlas_qwen4_gdn_chunk.inc"

// One workgroup per key head. It owns that head's q/k conv channels and the v channels of the
// `repeat` value heads that share it, so every conv-tail and recurrent-state element has exactly
// one writer and no scratch buffer is needed. Value column `j` of one head is one thread: its
// chains over the key dimension are the CPU reference's plain left-to-right sums. With `Cached` (key
// dimension 128) a thread loads its whole state column before the conv phase, so those reads are in
// flight while the conv runs, and writes the updated column once: the intermediate decayed store of the
// uncached loop is dead (overwritten by the update of the same element) and its reload is the value
// already in the register. The tokens of `rows` run one after another; a cached column stays in registers
// between them and is stored once at the end. Snapshots of `snaps` are extra stores of values each thread
// owns (its channels' tails, its state column), so they need no barrier and change nothing else. `Fused` (with
// `Cached`) runs the recurrence as `gdn_fused_step`, the operations of the fused chunk stages.
template <bool Cached, bool Snap, bool Fused>
__device__ __forceinline__ void gated_delta_net_body(const GdnRows rows, const GdnStates states, const GdnSnaps snaps,
                                const unsigned char* conv, const unsigned char* a_log, const unsigned char* dt_bias,
                                const unsigned char* norm, uint64_t key_heads, uint64_t value_heads,
                                uint64_t key_dim, uint64_t value_dim, uint64_t kernel, float l2_epsilon,
                                float norm_epsilon, float query_scale, uint32_t dtype, uint32_t bf16,
                                float* conv_state, float* recurrent) {
    const uint32_t first = states.count > 0u ? blockIdx.y : 0u;
    const uint32_t last = states.count > 0u ? blockIdx.y + 1u : rows.count;
    if (states.count > 0u) {
        conv_state = states.conv[first];
        recurrent = states.recurrent[first];
    }
    __shared__ __attribute__((aligned(16))) float q[kMaxDim];
    __shared__ __attribute__((aligned(16))) float k[kMaxDim];
    __shared__ float v[kMaxDim];
    __shared__ __attribute__((aligned(16))) float head_out[kMaxDim];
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
    const uint64_t gate_base =
        blockDim.x > atlas_q4_threads && repeat <= kGdnGateLanes ? blockDim.x - kGdnGateLanes : 0u;
    for (uint32_t r = first; r < last; ++r) {
    const float* qkv = rows.qkv[r];
    const float* z = rows.z[r];
    const float* beta_logits = rows.beta[r];
    const float* alpha = rows.alpha[r];
    float* output = rows.output[r];
    if (r > first) __syncthreads();

    // The z gate and norm weight are loaded before the conv so their latency overlaps it.
    float z_gate = 0.0f;
    float norm_weight = 0.0f;
    if (active) {
        z_gate = atlas_q4_sigmoid(z[head * value_dim + j]);
        norm_weight = atlas_q4_weight(norm, j, dtype);
    }

    // Gate and decay (double exp) formed once per value head, by the last wave when the block is wide (else by
    // the first lanes), in parallel with the conv; barriers after the conv publish them.
    if (threadIdx.x >= gate_base && threadIdx.x < gate_base + repeat) {
        const uint64_t t = threadIdx.x - gate_base;
        const uint64_t h = kh * repeat + t;
        head_beta[t] = atlas_q4_round(atlas_q4_sigmoid(beta_logits[h]), bf16);
        const float rate = __fmul_rn(-atlas_exp_rounded(atlas_q4_weight(a_log, h, dtype)),
                                     softplus(__fadd_rn(alpha[h], atlas_q4_weight(dt_bias, h, dtype))));
        head_decay[t] = atlas_exp_rounded(rate);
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
        if (Snap && snaps.conv[r] != nullptr) {
            float* snap = snaps.conv[r] + channel * keep;
            for (uint64_t t = 0; t + 1u < keep; ++t) snap[t] = taps[t + 1u];
            snap[keep - 1u] = x;
        }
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
        if constexpr (Cached) {
            const float4* s4 = reinterpret_cast<const float4*>(source);
#pragma unroll
            for (uint32_t i = 0; i < kCachedDim / 4u; ++i) {
                const float4 t = s4[i];
                sum = __fadd_rn(sum, __fmul_rn(t.x, t.x));
                sum = __fadd_rn(sum, __fmul_rn(t.y, t.y));
                sum = __fadd_rn(sum, __fmul_rn(t.z, t.z));
                sum = __fadd_rn(sum, __fmul_rn(t.w, t.w));
            }
        } else {
            for (uint64_t i = 0; i < key_dim; ++i) sum = __fadd_rn(sum, __fmul_rn(source[i], source[i]));
        }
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
        if constexpr (Cached && Fused) {
            result = gdn_fused_step(column, gdn_spread(k), gdn_spread(q), v[threadIdx.x], beta, decay);
        } else if constexpr (Cached) {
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
        if (Snap && snaps.recurrent[r] != nullptr) {
            float* snap = snaps.recurrent[r] + head * key_dim * value_dim;
            if constexpr (Cached) {
#pragma unroll
                for (uint32_t i = 0; i < kCachedDim; ++i) snap[i * value_dim + j] = column[i];
            } else {
                // This thread alone wrote these elements of `state` above.
                for (uint64_t i = 0; i < key_dim; ++i) snap[i * value_dim + j] = state[i * value_dim + j];
            }
        }
    }
    __syncthreads();
    if (active) {
        float sum = 0.0f;
        if (Cached && value_dim == kCachedDim) {
            const float4* h4 = reinterpret_cast<const float4*>(head_out + local * kCachedDim);
#pragma unroll
            for (uint32_t i = 0; i < kCachedDim / 4u; ++i) {
                const float4 t = h4[i];
                sum = __fadd_rn(sum, __fmul_rn(t.x, t.x));
                sum = __fadd_rn(sum, __fmul_rn(t.y, t.y));
                sum = __fadd_rn(sum, __fmul_rn(t.z, t.z));
                sum = __fadd_rn(sum, __fmul_rn(t.w, t.w));
            }
        } else {
            for (uint64_t i = 0; i < value_dim; ++i) {
                const float value = head_out[local * value_dim + i];
                sum = __fadd_rn(sum, __fmul_rn(value, value));
            }
        }
        const float scale = __fdiv_rn(1.0f, sqrtf(__fadd_rn(__fdiv_rn(sum, static_cast<float>(value_dim)), norm_epsilon)));
        const float normed = atlas_q4_round(__fmul_rn(head_out[threadIdx.x], scale), bf16);
        const float scaled = atlas_q4_round(__fmul_rn(norm_weight, normed), bf16);
        output[head * value_dim + j] = atlas_q4_round(__fmul_rn(scaled, z_gate), bf16);
    }
    }
    if constexpr (Cached) {
        if (active) {
#pragma unroll
            for (uint32_t i = 0; i < kCachedDim; ++i) state[i * value_dim + j] = column[i];
        }
    }
}

template <bool Cached, bool Fused>
__global__ __launch_bounds__(kGdnWideThreads) void gated_delta_net(
    FlowGate gate, const GdnRows rows, const GdnStates states, const unsigned char* conv, const unsigned char* a_log,
    const unsigned char* dt_bias, const unsigned char* norm, uint64_t key_heads, uint64_t value_heads,
    uint64_t key_dim, uint64_t value_dim, uint64_t kernel, float l2_epsilon, float norm_epsilon, float query_scale,
    uint32_t dtype, uint32_t bf16, float* conv_state, float* recurrent) {
    atlas_flow_wait(gate);
    gated_delta_net_body<Cached, false, Fused>(rows, states, GdnSnaps{}, conv, a_log, dt_bias, norm, key_heads, value_heads,
                                        key_dim, value_dim, kernel, l2_epsilon, norm_epsilon, query_scale, dtype, bf16,
                                        conv_state, recurrent);
    atlas_flow_done(gate);
}

// `gated_delta_net` for a rows launch that also stores snapshots: a kernel of its own, so launches without
// snapshots keep the plain kernel's arguments and code.
template <bool Cached, bool Fused>
__global__ __launch_bounds__(kGdnWideThreads) void gated_delta_net_snap(
    FlowGate gate, const GdnRows rows, const GdnSnaps snaps, const unsigned char* conv, const unsigned char* a_log,
    const unsigned char* dt_bias, const unsigned char* norm, uint64_t key_heads, uint64_t value_heads,
    uint64_t key_dim, uint64_t value_dim, uint64_t kernel, float l2_epsilon, float norm_epsilon, float query_scale,
    uint32_t dtype, uint32_t bf16, float* conv_state, float* recurrent) {
    atlas_flow_wait(gate);
    gated_delta_net_body<Cached, true, Fused>(rows, GdnStates{}, snaps, conv, a_log, dt_bias, norm, key_heads, value_heads,
                                       key_dim, value_dim, kernel, l2_epsilon, norm_epsilon, query_scale, dtype, bf16,
                                       conv_state, recurrent);
    atlas_flow_done(gate);
}
// Early copy of `gated_delta_net`: loads the state column and the conv tail
// on the early gate, before the full gate; every operation and its order match `gated_delta_net<Cached, Fused>`.
template <bool Cached, bool Fused>
__device__ __forceinline__ void gated_delta_net_early_body(const GdnRows rows, const GdnStates states,
                                const unsigned char* conv, const unsigned char* a_log, const unsigned char* dt_bias,
                                const unsigned char* norm, uint64_t key_heads, uint64_t value_heads,
                                uint64_t key_dim, uint64_t value_dim, uint64_t kernel, float l2_epsilon,
                                float norm_epsilon, float query_scale, uint32_t dtype, uint32_t bf16,
                                float* conv_state, float* recurrent, const FlowGate& gate) {
    const uint32_t first = states.count > 0u ? blockIdx.y : 0u;
    const uint32_t last = states.count > 0u ? blockIdx.y + 1u : rows.count;
    if (states.count > 0u) {
        conv_state = states.conv[first];
        recurrent = states.recurrent[first];
    }
    __shared__ __attribute__((aligned(16))) float q[kMaxDim];
    __shared__ __attribute__((aligned(16))) float k[kMaxDim];
    __shared__ float v[kMaxDim];
    __shared__ __attribute__((aligned(16))) float head_out[kMaxDim];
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
        // The state column was last written by this layer's launch of an earlier step, which finished before the
        // gated launch preceding this one, so it is loaded while that producer still runs.
        atlas_flow_wait_early(gate);
        if (active) {
#pragma unroll
            for (uint32_t i = 0; i < kCachedDim; ++i) column[i] = state[i * value_dim + j];
        }
    }
    const uint64_t items = 2u * key_dim + v_items;
    const auto channel_of = [&](uint64_t item) -> uint64_t {
        if (item < key_dim) return kh * key_dim + item;
        if (item < 2u * key_dim) return key_width + kh * key_dim + (item - key_dim);
        return 2u * key_width + kh * v_items + (item - 2u * key_dim);
    };
    // The conv tail (state of an earlier step, like the column) and the conv weights of this thread's first item, the
    // norm weight and the gate inputs that do not come from the producer, loaded before the gate.
    const bool ahead = Cached && keep == kAheadTaps && threadIdx.x < items;
    float ahead_taps[kAheadTaps];
    float ahead_weights[kAheadTaps + 1u];
    if (ahead) {
        const uint64_t channel = channel_of(threadIdx.x);
        const float* tail = conv_state + channel * keep;
#pragma unroll
        for (uint32_t t = 0; t < kAheadTaps; ++t) ahead_taps[t] = tail[t];
#pragma unroll
        for (uint32_t t = 0; t <= kAheadTaps; ++t) ahead_weights[t] = atlas_q4_weight(conv, channel * kernel + t, dtype);
    }
    atlas_flow_wait(gate);
    const uint64_t gate_base =
        blockDim.x > atlas_q4_threads && repeat <= kGdnGateLanes ? blockDim.x - kGdnGateLanes : 0u;
    for (uint32_t r = first; r < last; ++r) {
    const float* qkv = rows.qkv[r];
    const float* z = rows.z[r];
    const float* beta_logits = rows.beta[r];
    const float* alpha = rows.alpha[r];
    float* output = rows.output[r];
    if (r > first) __syncthreads();

    // The z gate and norm weight are loaded before the conv so their latency overlaps it.
    float z_gate = 0.0f;
    float norm_weight = 0.0f;
    if (active) {
        z_gate = atlas_q4_sigmoid(z[head * value_dim + j]);
        norm_weight = atlas_q4_weight(norm, j, dtype);
    }

    // Gate and decay (double exp) formed once per value head, by the last wave when the block is wide (else by
    // the first lanes), in parallel with the conv; barriers after the conv publish them.
    if (threadIdx.x >= gate_base && threadIdx.x < gate_base + repeat) {
        const uint64_t t = threadIdx.x - gate_base;
        const uint64_t h = kh * repeat + t;
        head_beta[t] = atlas_q4_round(atlas_q4_sigmoid(beta_logits[h]), bf16);
        const float rate = __fmul_rn(-atlas_exp_rounded(atlas_q4_weight(a_log, h, dtype)),
                                     softplus(__fadd_rn(alpha[h], atlas_q4_weight(dt_bias, h, dtype))));
        head_decay[t] = atlas_exp_rounded(rate);
    }

    // Causal depthwise conv + SiLU of this block's channels; the tail shifts in place.
    for (uint64_t item = threadIdx.x; item < items; item += blockDim.x) {
        const uint64_t channel = channel_of(item);
        float taps[kMaxTaps];
        float* tail = conv_state + channel * keep;
        float accumulator = 0.0f;
        float x;
        // x first: it comes from the producer, the rest may already be in registers.
        x = qkv[channel];
        float wx;
        if (ahead && r == first && item == threadIdx.x) {
#pragma unroll
            for (uint32_t t = 0; t < kAheadTaps; ++t) {
                taps[t] = ahead_taps[t];
                accumulator = __fadd_rn(accumulator, __fmul_rn(taps[t], ahead_weights[t]));
            }
            wx = ahead_weights[kAheadTaps];
        } else {
            for (uint64_t t = 0; t < keep; ++t) {
                taps[t] = tail[t];
                accumulator = __fadd_rn(accumulator, __fmul_rn(taps[t], atlas_q4_weight(conv, channel * kernel + t, dtype)));
            }
            wx = atlas_q4_weight(conv, channel * kernel + keep, dtype);
        }
        accumulator = __fadd_rn(accumulator, __fmul_rn(x, wx));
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
        if constexpr (Cached) {
            const float4* s4 = reinterpret_cast<const float4*>(source);
#pragma unroll
            for (uint32_t i = 0; i < kCachedDim / 4u; ++i) {
                const float4 t = s4[i];
                sum = __fadd_rn(sum, __fmul_rn(t.x, t.x));
                sum = __fadd_rn(sum, __fmul_rn(t.y, t.y));
                sum = __fadd_rn(sum, __fmul_rn(t.z, t.z));
                sum = __fadd_rn(sum, __fmul_rn(t.w, t.w));
            }
        } else {
            for (uint64_t i = 0; i < key_dim; ++i) sum = __fadd_rn(sum, __fmul_rn(source[i], source[i]));
        }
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
        if constexpr (Cached && Fused) {
            result = gdn_fused_step(column, gdn_spread(k), gdn_spread(q), v[threadIdx.x], beta, decay);
        } else if constexpr (Cached) {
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
        if (Cached && value_dim == kCachedDim) {
            const float4* h4 = reinterpret_cast<const float4*>(head_out + local * kCachedDim);
#pragma unroll
            for (uint32_t i = 0; i < kCachedDim / 4u; ++i) {
                const float4 t = h4[i];
                sum = __fadd_rn(sum, __fmul_rn(t.x, t.x));
                sum = __fadd_rn(sum, __fmul_rn(t.y, t.y));
                sum = __fadd_rn(sum, __fmul_rn(t.z, t.z));
                sum = __fadd_rn(sum, __fmul_rn(t.w, t.w));
            }
        } else {
            for (uint64_t i = 0; i < value_dim; ++i) {
                const float value = head_out[local * value_dim + i];
                sum = __fadd_rn(sum, __fmul_rn(value, value));
            }
        }
        const float scale = __fdiv_rn(1.0f, sqrtf(__fadd_rn(__fdiv_rn(sum, static_cast<float>(value_dim)), norm_epsilon)));
        const float normed = atlas_q4_round(__fmul_rn(head_out[threadIdx.x], scale), bf16);
        const float scaled = atlas_q4_round(__fmul_rn(norm_weight, normed), bf16);
        output[head * value_dim + j] = atlas_q4_round(__fmul_rn(scaled, z_gate), bf16);
    }
    }
    if constexpr (Cached) {
        if (active) {
#pragma unroll
            for (uint32_t i = 0; i < kCachedDim; ++i) state[i * value_dim + j] = column[i];
        }
    }
}

template <bool Cached, bool Fused>
__global__ __launch_bounds__(kGdnWideThreads) void gated_delta_net_early(
    FlowGate gate, const GdnRows rows, const GdnStates states, const unsigned char* conv, const unsigned char* a_log,
    const unsigned char* dt_bias, const unsigned char* norm, uint64_t key_heads, uint64_t value_heads,
    uint64_t key_dim, uint64_t value_dim, uint64_t kernel, float l2_epsilon, float norm_epsilon, float query_scale,
    uint32_t dtype, uint32_t bf16, float* conv_state, float* recurrent) {
    gated_delta_net_early_body<Cached, Fused>(rows, states, conv, a_log, dt_bias, norm, key_heads, value_heads, key_dim, value_dim,
                                 kernel, l2_epsilon, norm_epsilon, query_scale, dtype, bf16, conv_state, recurrent,
                                 gate);
    atlas_flow_done(gate);
}

}  // namespace

namespace {
// The rows entry points. With `scratch`, tokens without snapshots run in the chunk stages where they apply.
int32_t gdn_rows(
    const void* const* qkv, const uint64_t* qkv_offsets, const void* const* z, const uint64_t* z_offsets,
    const void* const* beta, const uint64_t* beta_offsets, const void* const* alpha, const uint64_t* alpha_offsets,
    const void* conv, uint64_t conv_offset, const void* a_log, uint64_t a_log_offset, const void* dt_bias,
    uint64_t dt_bias_offset, const void* norm, uint64_t norm_offset, uint64_t key_heads, uint64_t value_heads,
    uint64_t key_dim, uint64_t value_dim, uint64_t kernel, float l2_epsilon, float norm_epsilon, float query_scale,
    uint32_t dtype, uint32_t bf16_rounding, void* conv_state, uint64_t conv_state_offset, void* recurrent,
    uint64_t recurrent_offset, void* const* outputs, const uint64_t* output_offsets, void* const* snap_convs,
    const uint64_t* snap_conv_offsets, void* const* snap_recurrents, const uint64_t* snap_recurrent_offsets,
    uint32_t used, void* scratch, uint64_t scratch_bytes, uint32_t fused) {
    const uint64_t element = dtype == 2u ? 2u : 4u;
    if ((dtype != 1u && dtype != 2u) || bf16_rounding > 1u || key_heads == 0u || value_heads == 0u ||
        value_heads % key_heads != 0u || key_dim == 0u || key_dim > kMaxDim || value_dim == 0u ||
        value_heads / key_heads > kMaxDim / value_dim || kernel < 2u || kernel > kMaxTaps + 1u ||
        !atlas_positive_finite(l2_epsilon) || !atlas_positive_finite(norm_epsilon) || !std::isfinite(query_scale) ||
        value_heads > UINT64_MAX / (value_dim * key_dim) || used == 0u || qkv == nullptr || qkv_offsets == nullptr ||
        z == nullptr || z_offsets == nullptr || beta == nullptr || beta_offsets == nullptr || alpha == nullptr ||
        alpha_offsets == nullptr || outputs == nullptr || output_offsets == nullptr ||
        (snap_convs == nullptr) != (snap_recurrents == nullptr) ||
        (snap_convs != nullptr && (snap_conv_offsets == nullptr || snap_recurrent_offsets == nullptr))) {
        return atlas_q4_invalid();
    }
    const uint64_t key_width = key_heads * key_dim;
    const uint64_t value_width = value_heads * value_dim;
    const uint64_t channels = 2u * key_width + value_width;
    if (!atlas_q4_valid_span(conv, conv_offset, channels * kernel, element) ||
        !atlas_q4_valid_span(a_log, a_log_offset, value_heads, element) ||
        !atlas_q4_valid_span(dt_bias, dt_bias_offset, value_heads, element) ||
        !atlas_q4_valid_span(norm, norm_offset, value_dim, element) ||
        !atlas_q4_valid_span(conv_state, conv_state_offset, channels * (kernel - 1u), 4u) ||
        !atlas_q4_valid_span(recurrent, recurrent_offset, value_heads * key_dim * value_dim, 4u)) {
        return atlas_q4_invalid();
    }
    for (uint32_t n = 0; n < used; ++n) {
        if (!atlas_q4_valid_span(qkv[n], qkv_offsets[n], channels, 4u) ||
            !atlas_q4_valid_span(z[n], z_offsets[n], value_width, 4u) ||
            !atlas_q4_valid_span(beta[n], beta_offsets[n], value_heads, 4u) ||
            !atlas_q4_valid_span(alpha[n], alpha_offsets[n], value_heads, 4u) ||
            !atlas_q4_valid_span(outputs[n], output_offsets[n], value_width, 4u)) {
            return atlas_q4_invalid();
        }
        if (snap_convs == nullptr || (snap_convs[n] == nullptr && snap_recurrents[n] == nullptr)) continue;
        if (!atlas_q4_valid_span(snap_convs[n], snap_conv_offsets[n], channels * (kernel - 1u), 4u) ||
            !atlas_q4_valid_span(snap_recurrents[n], snap_recurrent_offsets[n], value_heads * key_dim * value_dim, 4u)) {
            return atlas_q4_invalid();
        }
    }
    if (scratch != nullptr && snap_convs == nullptr && used >= kGdnChunkMin && key_dim == kCachedDim &&
        value_dim == kCachedDim && kernel == kGdnChunkKernel) {
        const GdnShape shape = {key_heads, value_heads, key_width, value_width, channels};
        const GdnChunk chunk = {atlas_bytes_at(conv, conv_offset),     atlas_bytes_at(a_log, a_log_offset),
                                atlas_bytes_at(dt_bias, dt_bias_offset), atlas_bytes_at(norm, norm_offset),
                                atlas_output_at(conv_state, conv_state_offset),
                                atlas_output_at(recurrent, recurrent_offset), l2_epsilon, norm_epsilon, query_scale,
                                dtype, bf16_rounding, fused != 0u};
        const uint64_t most = used < kGdnChunkRows ? used : kGdnChunkRows;
        if (gdn_chunk_stride(shape) * most > scratch_bytes / 4u) return atlas_q4_invalid();
        for (uint32_t base = 0; base < used; base += kGdnChunkRows) {
            const uint32_t count = used - base < kGdnChunkRows ? used - base : kGdnChunkRows;
            const GdnViews views = {qkv + base,    qkv_offsets + base, z + base,       z_offsets + base,
                                    beta + base,   beta_offsets + base, alpha + base,  alpha_offsets + base,
                                    outputs + base, output_offsets + base};
            const int32_t status = launch_gdn_chunk(shape, chunk, views, static_cast<float*>(scratch), count);
            if (status != 0) return status;
        }
        return 0;
    }
    const bool cached = key_dim == kCachedDim;
    // The fused step shares k and q over whole rows of 16 lanes.
    const bool in_fused = fused != 0u && cached && value_dim == kCachedDim;
    const auto run = !cached ? gated_delta_net<false, false> : in_fused ? gated_delta_net<true, true> : gated_delta_net<true, false>;
    const auto run_early = !cached    ? gated_delta_net_early<false, false>
                           : in_fused ? gated_delta_net_early<true, true>
                                      : gated_delta_net_early<true, false>;
    const auto run_snap = !cached    ? gated_delta_net_snap<false, false>
                          : in_fused ? gated_delta_net_snap<true, true>
                                     : gated_delta_net_snap<true, false>;
    const uint32_t threads = key_dim == kCachedDim ? kGdnWideThreads : atlas_q4_threads;
    for (uint32_t start = 0; start < used; start += kGdnRowsMax) {
        GdnRows rows = {};
        GdnSnaps snaps = {};
        bool snapped = false;
        rows.count = used - start < kGdnRowsMax ? used - start : kGdnRowsMax;
        for (uint32_t r = 0; r < rows.count; ++r) {
            const uint32_t n = start + r;
            rows.qkv[r] = atlas_input_at(qkv[n], qkv_offsets[n]);
            rows.z[r] = atlas_input_at(z[n], z_offsets[n]);
            rows.beta[r] = atlas_input_at(beta[n], beta_offsets[n]);
            rows.alpha[r] = atlas_input_at(alpha[n], alpha_offsets[n]);
            rows.output[r] = atlas_output_at(outputs[n], output_offsets[n]);
            if (snap_convs != nullptr && snap_convs[n] != nullptr) {
                snaps.conv[r] = atlas_output_at(snap_convs[n], snap_conv_offsets[n]);
                snaps.recurrent[r] = atlas_output_at(snap_recurrents[n], snap_recurrent_offsets[n]);
                snapped = true;
            }
        }
        const dim3 grid(static_cast<uint32_t>(key_heads));
#define ATLAS_GDN_ROWS_ARGS                                                                                         \
    atlas_bytes_at(conv, conv_offset), atlas_bytes_at(a_log, a_log_offset), atlas_bytes_at(dt_bias, dt_bias_offset), \
        atlas_bytes_at(norm, norm_offset), key_heads, value_heads, key_dim, value_dim, kernel, l2_epsilon,           \
        norm_epsilon, query_scale, dtype, bf16_rounding, atlas_output_at(conv_state, conv_state_offset),             \
        atlas_output_at(recurrent, recurrent_offset)
        int32_t status;
        if (snapped) {
            status = ATLAS_HIP_FLOW(run_snap, grid, dim3(threads), 0, nullptr, rows, snaps, ATLAS_GDN_ROWS_ARGS);
        } else if (rows.count <= kGdnEarlyStreams) {
            // One row only: the early part reads only this layer's state, last written a
            // step ago, so it may run beside the input projection that directly precedes it, never beside another
            // launch (such as the previous rows chunk).
            status = ATLAS_HIP_FLOW_EARLY("parallel_linear_group_mixed", nullptr, run_early, grid, dim3(threads), 0,
                                          nullptr, rows, GdnStates{}, ATLAS_GDN_ROWS_ARGS);
        } else {
            status = ATLAS_HIP_FLOW(run, grid, dim3(threads), 0, nullptr, rows, GdnStates{}, ATLAS_GDN_ROWS_ARGS);
        }
#undef ATLAS_GDN_ROWS_ARGS
        if (status != 0) return status;
        if (in_fused) gdn_fused_steps_engaged.fetch_add(1u, std::memory_order_relaxed);
    }
    return 0;
}
}  // namespace

// `atlas_hip_gated_delta_net_rows_v1` that also stores the state after row n to `snap_convs[n]` and
// `snap_recurrents[n]` where those are non-null; null arrays store nothing. Both arrays are null or neither, and
// per row both entries are null or neither. `fused` runs the recurrence in the fused operations of the chunk stages.
extern "C" int32_t atlas_hip_gated_delta_net_rows_snap_v1(
    const void* const* qkv, const uint64_t* qkv_offsets, const void* const* z, const uint64_t* z_offsets,
    const void* const* beta, const uint64_t* beta_offsets, const void* const* alpha, const uint64_t* alpha_offsets,
    const void* conv, uint64_t conv_offset, const void* a_log, uint64_t a_log_offset, const void* dt_bias,
    uint64_t dt_bias_offset, const void* norm, uint64_t norm_offset, uint64_t key_heads, uint64_t value_heads,
    uint64_t key_dim, uint64_t value_dim, uint64_t kernel, float l2_epsilon, float norm_epsilon, float query_scale,
    uint32_t dtype, uint32_t bf16_rounding, void* conv_state, uint64_t conv_state_offset, void* recurrent,
    uint64_t recurrent_offset, void* const* outputs, const uint64_t* output_offsets, void* const* snap_convs,
    const uint64_t* snap_conv_offsets, void* const* snap_recurrents, const uint64_t* snap_recurrent_offsets,
    uint32_t used, uint32_t fused) {
    if (fused > 1u) return atlas_q4_invalid();
    return gdn_rows(qkv, qkv_offsets, z, z_offsets, beta, beta_offsets, alpha, alpha_offsets, conv, conv_offset,
                    a_log, a_log_offset, dt_bias, dt_bias_offset, norm, norm_offset, key_heads, value_heads, key_dim,
                    value_dim, kernel, l2_epsilon, norm_epsilon, query_scale, dtype, bf16_rounding, conv_state,
                    conv_state_offset, recurrent, recurrent_offset, outputs, output_offsets, snap_convs,
                    snap_conv_offsets, snap_recurrents, snap_recurrent_offsets, used, nullptr, 0u, fused);
}

// `atlas_hip_gated_delta_net_rows_v1` with `scratch_bytes` of device scratch for the chunk stages: up to
// kGdnChunkRows tokens of 2 * (key width + value width + value heads) floats each. `fused` runs the recurrence of
// the chunk stages in fused operations, whose results differ from the single launch in rounding.
extern "C" int32_t atlas_hip_gated_delta_net_chunk_v1(
    const void* const* qkv, const uint64_t* qkv_offsets, const void* const* z, const uint64_t* z_offsets,
    const void* const* beta, const uint64_t* beta_offsets, const void* const* alpha, const uint64_t* alpha_offsets,
    const void* conv, uint64_t conv_offset, const void* a_log, uint64_t a_log_offset, const void* dt_bias,
    uint64_t dt_bias_offset, const void* norm, uint64_t norm_offset, uint64_t key_heads, uint64_t value_heads,
    uint64_t key_dim, uint64_t value_dim, uint64_t kernel, float l2_epsilon, float norm_epsilon, float query_scale,
    uint32_t dtype, uint32_t bf16_rounding, void* conv_state, uint64_t conv_state_offset, void* recurrent,
    uint64_t recurrent_offset, void* const* outputs, const uint64_t* output_offsets, uint32_t used, void* scratch,
    uint64_t scratch_bytes, uint32_t fused) {
    if (scratch == nullptr || fused > 1u) return atlas_q4_invalid();
    return gdn_rows(qkv, qkv_offsets, z, z_offsets, beta, beta_offsets, alpha, alpha_offsets, conv, conv_offset,
                    a_log, a_log_offset, dt_bias, dt_bias_offset, norm, norm_offset, key_heads, value_heads, key_dim,
                    value_dim, kernel, l2_epsilon, norm_epsilon, query_scale, dtype, bf16_rounding, conv_state,
                    conv_state_offset, recurrent, recurrent_offset, outputs, output_offsets, nullptr, nullptr,
                    nullptr, nullptr, used, scratch, scratch_bytes, fused);
}

extern "C" int32_t atlas_hip_gated_delta_net_rows_v1(
    const void* const* qkv, const uint64_t* qkv_offsets, const void* const* z, const uint64_t* z_offsets,
    const void* const* beta, const uint64_t* beta_offsets, const void* const* alpha, const uint64_t* alpha_offsets,
    const void* conv, uint64_t conv_offset, const void* a_log, uint64_t a_log_offset, const void* dt_bias,
    uint64_t dt_bias_offset, const void* norm, uint64_t norm_offset, uint64_t key_heads, uint64_t value_heads,
    uint64_t key_dim, uint64_t value_dim, uint64_t kernel, float l2_epsilon, float norm_epsilon, float query_scale,
    uint32_t dtype, uint32_t bf16_rounding, void* conv_state, uint64_t conv_state_offset, void* recurrent,
    uint64_t recurrent_offset, void* const* outputs, const uint64_t* output_offsets, uint32_t used, uint32_t fused) {
    return atlas_hip_gated_delta_net_rows_snap_v1(
        qkv, qkv_offsets, z, z_offsets, beta, beta_offsets, alpha, alpha_offsets, conv, conv_offset, a_log,
        a_log_offset, dt_bias, dt_bias_offset, norm, norm_offset, key_heads, value_heads, key_dim, value_dim, kernel,
        l2_epsilon, norm_epsilon, query_scale, dtype, bf16_rounding, conv_state, conv_state_offset, recurrent,
        recurrent_offset, outputs, output_offsets, nullptr, nullptr, nullptr, nullptr, used, fused);
}

extern "C" int32_t atlas_hip_gated_delta_net_streams_v1(
    const void* const* qkv, const uint64_t* qkv_offsets, const void* const* z, const uint64_t* z_offsets,
    const void* const* beta, const uint64_t* beta_offsets, const void* const* alpha, const uint64_t* alpha_offsets,
    const void* conv, uint64_t conv_offset, const void* a_log, uint64_t a_log_offset, const void* dt_bias,
    uint64_t dt_bias_offset, const void* norm, uint64_t norm_offset, uint64_t key_heads, uint64_t value_heads,
    uint64_t key_dim, uint64_t value_dim, uint64_t kernel, float l2_epsilon, float norm_epsilon, float query_scale,
    uint32_t dtype, uint32_t bf16_rounding, void* const* conv_states, const uint64_t* conv_state_offsets,
    void* const* recurrents, const uint64_t* recurrent_offsets, void* const* outputs, const uint64_t* output_offsets,
    uint32_t used, uint32_t fused) {
    const uint64_t element = dtype == 2u ? 2u : 4u;
    if ((dtype != 1u && dtype != 2u) || bf16_rounding > 1u || key_heads == 0u || value_heads == 0u ||
        value_heads % key_heads != 0u || key_dim == 0u || key_dim > kMaxDim || value_dim == 0u ||
        value_heads / key_heads > kMaxDim / value_dim || kernel < 2u || kernel > kMaxTaps + 1u ||
        !atlas_positive_finite(l2_epsilon) || !atlas_positive_finite(norm_epsilon) || !std::isfinite(query_scale) ||
        value_heads > UINT64_MAX / (value_dim * key_dim) || used == 0u || qkv == nullptr || qkv_offsets == nullptr ||
        z == nullptr || z_offsets == nullptr || beta == nullptr || beta_offsets == nullptr || alpha == nullptr ||
        alpha_offsets == nullptr || outputs == nullptr || output_offsets == nullptr || conv_states == nullptr ||
        conv_state_offsets == nullptr || recurrents == nullptr || recurrent_offsets == nullptr || fused > 1u) {
        return atlas_q4_invalid();
    }
    const uint64_t key_width = key_heads * key_dim;
    const uint64_t value_width = value_heads * value_dim;
    const uint64_t channels = 2u * key_width + value_width;
    if (!atlas_q4_valid_span(conv, conv_offset, channels * kernel, element) ||
        !atlas_q4_valid_span(a_log, a_log_offset, value_heads, element) ||
        !atlas_q4_valid_span(dt_bias, dt_bias_offset, value_heads, element) ||
        !atlas_q4_valid_span(norm, norm_offset, value_dim, element)) {
        return atlas_q4_invalid();
    }
    for (uint32_t n = 0; n < used; ++n) {
        if (!atlas_q4_valid_span(qkv[n], qkv_offsets[n], channels, 4u) ||
            !atlas_q4_valid_span(z[n], z_offsets[n], value_width, 4u) ||
            !atlas_q4_valid_span(beta[n], beta_offsets[n], value_heads, 4u) ||
            !atlas_q4_valid_span(alpha[n], alpha_offsets[n], value_heads, 4u) ||
            !atlas_q4_valid_span(outputs[n], output_offsets[n], value_width, 4u) ||
            !atlas_q4_valid_span(conv_states[n], conv_state_offsets[n], channels * (kernel - 1u), 4u) ||
            !atlas_q4_valid_span(recurrents[n], recurrent_offsets[n], value_heads * key_dim * value_dim, 4u)) {
            return atlas_q4_invalid();
        }
    }
    const bool cached = key_dim == kCachedDim;
    // The fused step shares k and q over whole rows of 16 lanes.
    const bool in_fused = fused != 0u && cached && value_dim == kCachedDim;
    const auto run = !cached ? gated_delta_net<false, false> : in_fused ? gated_delta_net<true, true> : gated_delta_net<true, false>;
    const auto run_early = !cached    ? gated_delta_net_early<false, false>
                           : in_fused ? gated_delta_net_early<true, true>
                                      : gated_delta_net_early<true, false>;
    for (uint32_t start = 0; start < used; start += kGdnRowsMax) {
        GdnRows rows = {};
        GdnStates states = {};
        rows.count = used - start < kGdnRowsMax ? used - start : kGdnRowsMax;
        states.count = rows.count;
        const bool narrow = rows.count >= kGdnNarrowFirst && rows.count <= (fused != 0u ? kGdnFusedNarrowLast : kGdnNarrowLast);
        const uint32_t threads = key_dim == kCachedDim && !narrow ? kGdnWideThreads : atlas_q4_threads;
        for (uint32_t r = 0; r < rows.count; ++r) {
            const uint32_t n = start + r;
            rows.qkv[r] = atlas_input_at(qkv[n], qkv_offsets[n]);
            rows.z[r] = atlas_input_at(z[n], z_offsets[n]);
            rows.beta[r] = atlas_input_at(beta[n], beta_offsets[n]);
            rows.alpha[r] = atlas_input_at(alpha[n], alpha_offsets[n]);
            rows.output[r] = atlas_output_at(outputs[n], output_offsets[n]);
            states.conv[r] = atlas_output_at(conv_states[n], conv_state_offsets[n]);
            states.recurrent[r] = atlas_output_at(recurrents[n], recurrent_offsets[n]);
        }
#define ATLAS_GDN_STREAMS_ARGS                                                                                      \
    rows, states, atlas_bytes_at(conv, conv_offset), atlas_bytes_at(a_log, a_log_offset), atlas_bytes_at(dt_bias, dt_bias_offset), \
        atlas_bytes_at(norm, norm_offset), key_heads, value_heads, key_dim, value_dim, kernel, l2_epsilon,           \
        norm_epsilon, query_scale, dtype, bf16_rounding, nullptr, nullptr
        // One row only: as in the rows entry, the early part may run beside the input
        // projection that directly precedes it, never beside another launch.
        const dim3 grid(static_cast<uint32_t>(key_heads), states.count);
        const int32_t status = states.count <= kGdnEarlyStreams
                                   ? ATLAS_HIP_FLOW_EARLY("parallel_linear_group_mixed", nullptr, run_early, grid,
                                                          dim3(threads), 0, nullptr, ATLAS_GDN_STREAMS_ARGS)
                                   : ATLAS_HIP_FLOW(run, grid, dim3(threads), 0, nullptr, ATLAS_GDN_STREAMS_ARGS);
#undef ATLAS_GDN_STREAMS_ARGS
        if (status != 0) return status;
        if (in_fused) gdn_fused_steps_engaged.fetch_add(1u, std::memory_order_relaxed);
    }
    return 0;
}

extern "C" int32_t atlas_hip_gated_delta_net_v1(
    const void* qkv, uint64_t qkv_offset, const void* z, uint64_t z_offset, const void* beta, uint64_t beta_offset,
    const void* alpha, uint64_t alpha_offset, const void* conv, uint64_t conv_offset, const void* a_log,
    uint64_t a_log_offset, const void* dt_bias, uint64_t dt_bias_offset, const void* norm, uint64_t norm_offset,
    uint64_t key_heads, uint64_t value_heads, uint64_t key_dim, uint64_t value_dim, uint64_t kernel,
    float l2_epsilon, float norm_epsilon, float query_scale, uint32_t dtype, uint32_t bf16_rounding,
    void* conv_state, uint64_t conv_state_offset, void* recurrent, uint64_t recurrent_offset, void* output,
    uint64_t output_offset, uint32_t fused) {
    return atlas_hip_gated_delta_net_rows_v1(&qkv, &qkv_offset, &z, &z_offset, &beta, &beta_offset, &alpha,
                                             &alpha_offset, conv, conv_offset, a_log, a_log_offset, dt_bias,
                                             dt_bias_offset, norm, norm_offset, key_heads, value_heads, key_dim,
                                             value_dim, kernel, l2_epsilon, norm_epsilon, query_scale, dtype,
                                             bf16_rounding, conv_state, conv_state_offset, recurrent,
                                             recurrent_offset, &output, &output_offset, 1u, fused);
}

extern "C" uint64_t atlas_hip_gdn_fused_engaged_v1(void) { return gdn_fused_engaged.load(std::memory_order_relaxed); }

extern "C" uint64_t atlas_hip_gdn_fused_steps_engaged_v1(void) { return gdn_fused_steps_engaged.load(std::memory_order_relaxed); }
