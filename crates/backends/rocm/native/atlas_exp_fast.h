#ifndef ATLAS_EXP_FAST_H
#define ATLAS_EXP_FAST_H
// (float)exp((double)x), bit for bit, without double arithmetic on the common path.
// Fast path: k = rint(x * 64 / ln2) = 64 m + j and r = x - k ln2 / 64 as a float pair, then
// exp(x) = 2^m * T[j] * exp(r) with T[j] = 2^(j/64) as a float pair and exp(r) - 1 a degree-4 series. The result
// V = vh + vl has a relative error below kExpFastBound. vh is returned when exp(x) cannot lie across a float
// rounding boundary from V (vl is further from the nearest midpoint than the bound). Every other input, and every x
// outside [-87, 88] or NaN, takes the double path.
// The error terms need every multiply and add rounded separately: the build passes -ffp-contract=off.
#include <hip/hip_runtime.h>

namespace atlas_exp_fast {
__device__ __constant__ float kAtlasExpTable[64][2] = {
#include "atlas_exp_fast_table.inc"
};
constexpr float kInv = 0x1.715476p+6f;      // 64 / ln2
constexpr float kC1 = 0x1.62cp-7f;          // ln2 / 64, 11 significant bits
constexpr float kC2 = 0x1.217f7ep-18f;
constexpr float kC3 = -0x1.c610cap-43f;
#ifndef ATLAS_EXP_FAST_BOUND
#define ATLAS_EXP_FAST_BOUND 0x1p-36f
#endif
constexpr float kExpFastBound = ATLAS_EXP_FAST_BOUND;
}  // namespace atlas_exp_fast

__device__ inline float atlas_exp_double_rounded(float x) { return static_cast<float>(exp(static_cast<double>(x))); }

__device__ inline float atlas_exp_fast_rounded(float x) {
    using namespace atlas_exp_fast;
    if (!(x >= -87.0f && x <= 88.0f)) return atlas_exp_double_rounded(x);
    const float kf = rintf(__fmul_rn(x, kInv));
    const int k = static_cast<int>(kf);
    const float r1 = __fmaf_rn(-kf, kC1, x);                     // exact
    const float p2 = __fmul_rn(kf, kC2);
    const float e2 = __fmaf_rn(kf, kC2, -p2);                     // p2 + e2 = kf * kC2 exactly
    // (rh, rl) = r1 - p2 by TwoSum, then the small terms.
    const float s = __fsub_rn(r1, p2);
    const float bb = __fsub_rn(s, r1);
    const float err = __fadd_rn(__fsub_rn(r1, __fsub_rn(s, bb)), __fsub_rn(-p2, bb));
    const float rl0 = __fsub_rn(__fsub_rn(err, e2), __fmul_rn(kf, kC3));
    const float rh = __fadd_rn(s, rl0);
    const float rl = __fsub_rn(rl0, __fsub_rn(rh, s));
    // exp(r) - 1 - rh = rl + rh rl + rh^2 (1/2 + rh (1/6 + rh / 24))
    const float poly = __fmaf_rn(rh, __fmaf_rn(rh, 0x1.555556p-5f, 0x1.555556p-3f), 0.5f);
    const float p = __fadd_rn(__fmaf_rn(rh, rl, rl), __fmul_rn(__fmul_rn(rh, rh), poly));
    const int j = k & 63;
    const int m = k >> 6;
    const float th = kAtlasExpTable[j][0];
    const float tl = kAtlasExpTable[j][1];
    const float ah = __fmul_rn(th, rh);
    const float al = __fmaf_rn(th, rh, -ah);
    const float low = __fadd_rn(__fadd_rn(al, __fmul_rn(th, p)), __fmaf_rn(tl, rh, tl));
    // th + ah by TwoSum, plus low.
    const float sh = __fadd_rn(th, ah);
    const float sb = __fsub_rn(sh, th);
    const float sl = __fadd_rn(__fadd_rn(__fsub_rn(th, __fsub_rn(sh, sb)), __fsub_rn(ah, sb)), low);
    const float vh = __fadd_rn(sh, sl);
    const float vl = __fsub_rn(sl, __fsub_rn(vh, sh));
    const uint32_t bits = __float_as_uint(vh);
    const float ulp = __uint_as_float((bits & 0x7F800000u) - (23u << 23));
    const float half = (vl < 0.0f && (bits & 0x007FFFFFu) == 0u) ? __fmul_rn(ulp, 0.25f) : __fmul_rn(ulp, 0.5f);
    if (__fsub_rn(half, fabsf(vl)) > __fmul_rn(kExpFastBound, vh)) return ldexpf(vh, m);
    return atlas_exp_double_rounded(x);
}
#endif
