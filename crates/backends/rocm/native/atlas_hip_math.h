#ifndef ATLAS_HIP_MATH_H
#define ATLAS_HIP_MATH_H

#include <hip/hip_runtime.h>

// Device single-precision expf/sinf/cosf may differ from the host's in the last
// bit, and QAT rounding (BF16, FP8/FP4 fake-quant) amplifies a 1-ulp difference
// into a full quantisation step. The double-precision result rounded to float
// agrees with the host except in rare double-rounding cases.
#include "atlas_exp_fast.h"
// (float)exp((double)x) for every float input, in double only near rounding ties and outside [-87, 88].
__device__ inline float atlas_exp_rounded(float x) { return atlas_exp_fast_rounded(x); }
__device__ inline float atlas_sin_rounded(float x) { return static_cast<float>(sin(static_cast<double>(x))); }
__device__ inline float atlas_cos_rounded(float x) { return static_cast<float>(cos(static_cast<double>(x))); }

#endif
