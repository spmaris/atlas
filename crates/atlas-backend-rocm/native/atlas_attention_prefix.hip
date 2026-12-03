#include "atlas_hip_bridge.h"
#include "atlas_hip_block_dot.h"
#include "atlas_hip_math.h"
#include <hip/hip_runtime.h>
#include <cmath>
#include <limits>

namespace {
// Reference-order kernels, no fusion. `rms` and `residual` are parallel but bit-identical to the
// sequential form: `residual` is elementwise correctly rounded addition, so thread order is
// irrelevant; `rms` takes its sum of squares from `atlas_block_dot`, which keeps the reference
// 128-element sequential partials and ascending partial order, and only then writes elements
// (elementwise), so the output may alias the input. `rotary` and `attention` stay scalar.
// One block of ATLAS_DOT_THREADS threads, as `atlas_block_dot` requires.
__global__ void rms(const float* x, const unsigned char* w, uint64_t n,
                    uint32_t dtype, float epsilon, float* y) {
    const float sum = atlas_block_dot(n, [&](uint64_t k) { return __fmul_rn(x[k], x[k]); });
    const float scale = 1.0f / sqrtf(sum / static_cast<float>(n) + epsilon);
    for (uint64_t i = threadIdx.x; i < n; i += blockDim.x) {
        const float weight = dtype == 1u ? reinterpret_cast<const float*>(w)[i]
            : __uint_as_float(static_cast<uint32_t>(reinterpret_cast<const uint16_t*>(w)[i]) << 16u);
        y[i] = __fmul_rn(__fmul_rn(x[i], scale), weight);
    }
}
__global__ void rotary(const float* x, uint64_t n, uint64_t width,
                       uint64_t dims, float base, uint64_t position, float* y) {
    for (uint64_t i = 0; i < n; ++i) {
        const uint64_t col = i % width;
        if (col >= dims) { y[i] = x[i]; continue; }
        const uint64_t pair = col / 2u * 2u;
        const float angle = static_cast<float>(position) * powf(base, -static_cast<float>(pair) / static_cast<float>(dims));
        const float sine = atlas_sin_rounded(angle), cosine = atlas_cos_rounded(angle);
        const uint64_t first = i - col + pair;
        y[i] = col % 2u == 0u
            ? __fsub_rn(__fmul_rn(x[first], cosine), __fmul_rn(x[first + 1u], sine))
            : __fadd_rn(__fmul_rn(x[first], sine), __fmul_rn(x[first + 1u], cosine));
    }
}
__global__ void attention(const float* q, const float* k, const float* v,
                          uint64_t heads, uint64_t width, float* y) {
    for (uint64_t h = 0; h < heads; ++h) {
        float score = 0.0f;
        for (uint64_t c = 0; c < width; ++c) score = __fadd_rn(score, __fmul_rn(q[h*width+c], k[h*width+c]));
        score /= sqrtf(static_cast<float>(width));
        const float maximum = score;
        const float numerator = atlas_exp_rounded(score - maximum);
        const float denominator = numerator;
        const float weight = numerator / denominator;
        for (uint64_t c = 0; c < width; ++c) y[h*width+c] = __fmul_rn(weight, v[h*width+c]);
    }
}
__global__ void residual(const float* l, const float* r, uint64_t n, float* y) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
        y[i] = __fadd_rn(l[i], r[i]);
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
}
extern "C" int32_t atlas_hip_rms_v1(const void* input, uint64_t io, const void* weights,
    uint64_t wo, uint64_t n, uint32_t dtype, float epsilon, void* output, uint64_t oo) {
    if ((dtype != 1u && dtype != 2u) || !std::isfinite(epsilon) || epsilon <= 0.0f ||
        !valid_span(input,io,n,4u) || !valid_span(weights,wo,n,dtype == 1u ? 4u : 2u) || !valid_span(output,oo,n,4u)) return static_cast<int32_t>(hipErrorInvalidValue);
    hipLaunchKernelGGL(rms,dim3(1),dim3(ATLAS_DOT_THREADS),0,nullptr,input_at(input,io),static_cast<const unsigned char*>(weights)+wo,n,dtype,epsilon,output_at(output,oo));
    return static_cast<int32_t>(hipGetLastError());
}
extern "C" int32_t atlas_hip_rotary_v1(const void* input, uint64_t io, uint64_t heads,
    uint64_t width, uint64_t dims, float base, uint64_t position, void* output, uint64_t oo) {
    if (heads == 0u || width == 0u || heads > UINT64_MAX / width || dims == 0u || dims % 2u != 0u || dims > width || !std::isfinite(base) || base <= 1.0f || position > 16777216u) return static_cast<int32_t>(hipErrorInvalidValue);
    const uint64_t n = heads * width;
    if (!valid_span(input,io,n,4u) || !valid_span(output,oo,n,4u)) return static_cast<int32_t>(hipErrorInvalidValue);
    hipLaunchKernelGGL(rotary,dim3(1),dim3(1),0,nullptr,input_at(input,io),n,width,dims,base,position,output_at(output,oo));
    return static_cast<int32_t>(hipGetLastError());
}
extern "C" int32_t atlas_hip_attention_prefix_v1(const void* q, uint64_t qo,
    const void* k, uint64_t ko, const void* v, uint64_t vo, uint64_t heads,
    uint64_t width, void* output, uint64_t oo) {
    if (heads == 0u || width == 0u || heads > UINT64_MAX / width) return static_cast<int32_t>(hipErrorInvalidValue);
    const uint64_t n = heads * width;
    if (!valid_span(q,qo,n,4u) || !valid_span(k,ko,n,4u) || !valid_span(v,vo,n,4u) || !valid_span(output,oo,n,4u)) return static_cast<int32_t>(hipErrorInvalidValue);
    hipLaunchKernelGGL(attention,dim3(1),dim3(1),0,nullptr,input_at(q,qo),input_at(k,ko),input_at(v,vo),heads,width,output_at(output,oo));
    return static_cast<int32_t>(hipGetLastError());
}
extern "C" int32_t atlas_hip_residual_v1(const void* left, uint64_t lo,
    const void* right, uint64_t ro, uint64_t n, void* output, uint64_t oo) {
    if (!valid_span(left,lo,n,4u) || !valid_span(right,ro,n,4u) || !valid_span(output,oo,n,4u)) return static_cast<int32_t>(hipErrorInvalidValue);
    constexpr uint32_t threads = 256u;
    const uint64_t wanted = n / threads + (n % threads != 0u ? 1u : 0u);
    const uint32_t grid = static_cast<uint32_t>(wanted < 65535u ? wanted : 65535u);
    hipLaunchKernelGGL(residual,dim3(grid),dim3(threads),0,nullptr,input_at(left,lo),input_at(right,ro),n,output_at(output,oo));
    return static_cast<int32_t>(hipGetLastError());
}
extern "C" int32_t atlas_hip_synchronize_numerical_v1(void) {
    return static_cast<int32_t>(hipDeviceSynchronize());
}
