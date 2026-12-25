#include "atlas_hip_block_dot.h"
#include "atlas_hip_bridge.h"
#include "atlas_hip_helpers.h"
#include "atlas_hip_launch.h"
#include "atlas_hip_math.h"
#include <hip/hip_runtime.h>
#include <cmath>
#include <limits>

// The gated Engram add in reference order: every operation is separately rounded and every long sum
// adds 128-element partials in ascending order, exactly like the CPU reference. Only the exponential
// may differ from it, in rare double-rounding cases.
#pragma clang fp contract(off)

namespace {
constexpr uint32_t kThreads = ATLAS_DOT_THREADS;

struct GateWeight {
    const void* values;
    uint32_t bf16;
    __device__ float at(uint64_t index) const {
        if (bf16 == 0u) return static_cast<const float*>(values)[index];
        return __uint_as_float(static_cast<uint32_t>(static_cast<const uint16_t*>(values)[index]) << 16);
    }
};

__device__ float inverse_rms(const float* x, uint64_t n, float eps) {
    const float mean = __fdiv_rn(atlas_dot_blocked(x, x, n), static_cast<float>(n));
    // sqrtf, not __fsqrt_rn: only sqrtf is correctly rounded in this toolchain.
    return __fdiv_rn(1.0f, sqrtf(__fadd_rn(mean, eps)));
}

// One block per stream. Without key values the query weight already is the product of both.
__global__ void engram_gate(const float* streams, const float* projected, GateWeight query, GateWeight key,
                            uint64_t stream_count, uint64_t hidden, float eps, float width_scale, float* output) {
    const uint64_t first = static_cast<uint64_t>(blockIdx.x) * hidden;
    const float* h = streams + first;
    const float* k = projected + first;
    const float* value = projected + stream_count * hidden;
    const float total = atlas_block_dot(hidden, [=](uint64_t i) {
        const float weight = key.values == nullptr ? query.at(first + i)
                                                   : __fmul_rn(query.at(first + i), key.at(first + i));
        return __fmul_rn(__fmul_rn(h[i], weight), k[i]);
    });
    const float stream_norm = inverse_rms(h, hidden, eps);
    const float key_norm = inverse_rms(k, hidden, eps);
    const float score = __fmul_rn(__fmul_rn(total, __fmul_rn(stream_norm, key_norm)), width_scale);
    const float root = copysignf(sqrtf(fmaxf(fabsf(score), 1e-6f)), score);
    const float gate = __fdiv_rn(1.0f, __fadd_rn(1.0f, atlas_exp_rounded(-root)));
    for (uint64_t i = threadIdx.x; i < hidden; i += blockDim.x) {
        output[first + i] = __fadd_rn(h[i], __fmul_rn(gate, value[i]));
    }
}

bool span(const void* p, uint64_t offset, uint64_t count, uint64_t element) {
    const uint64_t max = static_cast<uint64_t>(std::numeric_limits<size_t>::max());
    return p != nullptr && count != 0u && offset <= max && count <= (max - offset) / element;
}
}

extern "C" int32_t atlas_hip_engram_gate_v1(
    const void* streams, uint64_t streams_offset, const void* projected, uint64_t projected_offset,
    const void* query, uint64_t query_offset, const void* key, uint64_t key_offset, uint32_t bf16_weights,
    uint64_t stream_count, uint64_t hidden, float eps, void* output, uint64_t output_offset) {
    if (stream_count == 0u || hidden == 0u || stream_count >= UINT64_MAX / hidden || bf16_weights > 1u ||
        !atlas_positive_finite(eps)) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    const uint64_t flat = stream_count * hidden;
    const uint64_t element = bf16_weights != 0u ? 2u : 4u;
    if (flat > UINT64_MAX - hidden || !span(streams, streams_offset, flat, 4u) ||
        !span(projected, projected_offset, flat + hidden, 4u) || !span(query, query_offset, flat, element) ||
        (key != nullptr && !span(key, key_offset, flat, element)) || !span(output, output_offset, flat, 4u)) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    if (stream_count > UINT32_MAX) return static_cast<int32_t>(hipErrorInvalidConfiguration);
    const float width_scale = static_cast<float>(std::pow(static_cast<double>(hidden), -0.5));
    const GateWeight q{atlas_bytes_at(query, query_offset), bf16_weights};
    const GateWeight k{key == nullptr ? nullptr : atlas_bytes_at(key, key_offset), bf16_weights};
    return ATLAS_HIP_LAUNCH(engram_gate, dim3(static_cast<uint32_t>(stream_count)), dim3(kThreads), 0, nullptr,
        atlas_input_at(streams, streams_offset), atlas_input_at(projected, projected_offset), q, k,
        stream_count, hidden, eps, width_scale, atlas_output_at(output, output_offset));
}
