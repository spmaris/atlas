#include "atlas_hip_bridge.h"
#include "atlas_hip_launch.h"
#include "atlas_hip_math.h"
#include <hip/hip_runtime.h>
#include <cmath>
#include <limits>
#pragma clang fp contract(off)

// One expert over many prompt rows. Every output bit equals that of the single-row kernels in
// atlas_expert.hip, whatever the number of rows and whatever other rows share the launch.
namespace {
// The most rows of one call; equals `MAX_EXPERT_ROWS` in atlas-backend. More are refused below.
constexpr uint32_t kMaxRows = 64u;
// Input rows that one thread carries at once; a launch covers a call in pieces of this many. The sums of a piece
// advance together, so that no addition has to wait for the one before it. More rows per piece decode the weights
// less often but leave too few threads to fill the card: pieces of 8 and 16 were slower for 16, 64 and 512 rows.
constexpr uint32_t kPieceRows = 4u;
constexpr uint32_t kBlock = 32u;
constexpr uint32_t kThreads = 64u;
constexpr uint32_t kElementThreads = 256u;

// Passed by value with the launch, so that a call needs no upload and no wait.
struct RowNumbers {
    uint32_t row[kMaxRows];
};
struct RowScales {
    float scale[kMaxRows];
};

// The E2M1 value of the low four bits of `code`: read as the top bits of a float the magnitude is 2^-126 times
// too small (code 1 is subnormal), which one exact multiplication corrects. Code 8 is -0.0, as in the table form.
__device__ __forceinline__ float e2m1(uint32_t code) {
    return __fmul_rn(__uint_as_float(((code & 7u) << 22u) | ((code & 8u) << 28u)), 0x1p126f);
}

// The matrix scale, as in `packed_f4`.
__device__ __forceinline__ float e8m0(uint32_t encoded) {
    if (encoded == 0u) return __uint_as_float(0x00400000u);
    if (encoded == 255u) return __uint_as_float(0x7fc00000u);
    return __uint_as_float(encoded << 23u);
}

// One thread forms one output row for `N` input rows. It walks the 32-column blocks in ascending order, and per input
// row does what `packed_f4` does: the block's products added in ascending column order from 0.0f, times the
// activation scale, times the weight scale, added to that row's sum, which starts at 0.0f.
// All threads of a GPU block read the same activations at the same time, so these are scalar loads that every thread
// shares, and a weight is decoded once for `N` rows. `x`, `a` and `y` never overlap (`__restrict__`): the caller
// holds the output as its only borrow.
template <uint32_t N>
__global__ void packed_f4_rows(const float* __restrict__ x, const float* __restrict__ a, uint32_t activation_block,
                               const unsigned char* __restrict__ w, const unsigned char* __restrict__ s,
                               uint32_t columns, uint32_t rows, RowNumbers numbers, uint32_t used,
                               float* __restrict__ y) {
    const uint32_t row = blockIdx.x * kThreads + threadIdx.x;
    if (row >= rows) return;
    const uint32_t piece = blockIdx.y * kPieceRows;
    const uint32_t blocks = columns / kBlock;
    const float* xr[N];
    const float* ar[N];
    float sum[N];
#pragma unroll
    for (uint32_t k = 0; k < N; ++k) {
        // A piece with fewer rows repeats its last one; the copies are not stored.
        const uint32_t number = numbers.row[piece + k < used ? piece + k : used - 1u];
        xr[k] = x + static_cast<uint64_t>(number) * columns;
        ar[k] = a == nullptr ? nullptr : a + static_cast<uint64_t>(number) * (columns / activation_block);
        sum[k] = 0.0f;
    }
    const uint4* codes = reinterpret_cast<const uint4*>(w + static_cast<uint64_t>(row) * (columns / 2u));
    const unsigned char* scales = s + static_cast<uint64_t>(row) * blocks;
    const uint32_t blocks_per_scale = activation_block / kBlock;
    uint32_t scale_index = 0u, step = 0u;
    for (uint32_t block = 0; block < blocks; ++block) {
        const uint4 q = codes[block];
        const uint32_t words[4] = {q.x, q.y, q.z, q.w};
        float v[kBlock];
#pragma unroll
        for (uint32_t c = 0; c < kBlock; ++c) v[c] = e2m1(words[c / 8u] >> (4u * (c % 8u)));
        const float scale = e8m0(scales[block]);
        float partial[N];
#pragma unroll
        for (uint32_t k = 0; k < N; ++k) partial[k] = 0.0f;
#pragma unroll
        for (uint32_t c = 0; c < kBlock; ++c) {
#pragma unroll
            for (uint32_t k = 0; k < N; ++k) {
                partial[k] = __fadd_rn(partial[k], __fmul_rn(xr[k][block * kBlock + c], v[c]));
            }
        }
#pragma unroll
        for (uint32_t k = 0; k < N; ++k) {
            if (a != nullptr) partial[k] = __fmul_rn(partial[k], ar[k][scale_index]);
            sum[k] = __fadd_rn(sum[k], __fmul_rn(partial[k], scale));
        }
        if (++step == blocks_per_scale) {
            step = 0u;
            ++scale_index;
        }
    }
#pragma unroll
    for (uint32_t k = 0; k < N; ++k) {
        if (piece + k < used) y[static_cast<uint64_t>(piece + k) * rows + row] = sum[k];
    }
}

// `gated_product` with one scale per row of `n` values.
__global__ void gated_product_rows(const float* x, const float* r, uint64_t n, uint32_t rows, float limit,
                                   RowScales scales, float* y) {
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint32_t row = blockIdx.y;
    if (i >= n || row >= rows) return;
    const uint64_t at = row * n + i;
    const float g = limit > 0.0f && x[at] > limit ? limit : x[at];
    const float silu = g / (1.0f + atlas_exp_rounded(-g));
    const float v = limit > 0.0f ? (r[at] > limit ? limit : (r[at] < -limit ? -limit : r[at])) : r[at];
    y[at] = __fmul_rn(__fmul_rn(silu, v), scales.scale[row]);
}

// Row `k` of the contributions is copied to sum row `target[k]` when bit `k` of `first` is set, else added to it.
// The copy keeps -0.0, which 0.0f + -0.0f would lose. The target rows are distinct.
__global__ void accumulate_rows(const float* c, uint64_t n, uint32_t rows, RowNumbers targets, uint64_t first,
                                float* sums) {
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint32_t row = blockIdx.y;
    if (i >= n || row >= rows) return;
    float* sum = sums + targets.row[row] * n + i;
    const float value = c[row * n + i];
    *sum = ((first >> row) & 1u) != 0u ? value : __fadd_rn(*sum, value);
}

const float* floats_at(const void* base, uint64_t offset) {
    return reinterpret_cast<const float*>(static_cast<const unsigned char*>(base) + offset);
}
float* floats_at(void* base, uint64_t offset) {
    return reinterpret_cast<float*>(static_cast<unsigned char*>(base) + offset);
}
// Whether `count` values of `size` bytes from `offset` can be addressed.
bool span(const void* base, uint64_t offset, uint64_t count, uint64_t size) {
    const uint64_t max = static_cast<uint64_t>(std::numeric_limits<size_t>::max());
    return base != nullptr && count != 0u && offset <= max && count <= (max - offset) / size;
}
// Whether `rows` rows of `features` values are a valid call of the elementwise row kernels.
bool elementwise(uint64_t features, uint32_t rows) {
    return features != 0u && rows != 0u && rows <= kMaxRows && features <= UINT32_MAX;
}

template <uint32_t N>
int32_t launch_rows(const float* x, const float* a, uint32_t activation_block, const unsigned char* w,
                    const unsigned char* s, uint32_t columns, uint32_t rows, const RowNumbers& numbers, uint32_t used,
                    float* y) {
    const dim3 grid((rows - 1u) / kThreads + 1u, (used - 1u) / kPieceRows + 1u);
    return ATLAS_HIP_LAUNCH(packed_f4_rows<N>, grid, dim3(kThreads), 0, nullptr, x, a, activation_block, w, s, columns,
                            rows, numbers, used, y);
}

// The call as single-row launches, for what `packed_f4_rows` does not cover or does slower.
int32_t launch_one_by_one(const void* input, uint64_t io, const void* activation_scales, uint64_t ao,
                          uint64_t activation_block, const void* weights, uint64_t wo, const void* scales, uint64_t so,
                          uint64_t columns, uint64_t rows, const uint32_t* numbers, uint32_t used, void* output,
                          uint64_t oo) {
    for (uint32_t k = 0; k < used; ++k) {
        const uint64_t x = io + numbers[k] * columns * 4u;
        const uint64_t y = oo + k * rows * 4u;
        const int32_t status =
            activation_scales == nullptr
                ? atlas_hip_packed_f4_v1(input, x, weights, wo, scales, so, columns, rows, output, y)
                : atlas_hip_packed_f4_scaled_v1(input, x, activation_scales,
                                                ao + numbers[k] * (columns / activation_block) * 4u, activation_block,
                                                weights, wo, scales, so, columns, rows, output, y);
        if (status != 0) return status;
    }
    return 0;
}
}  // namespace

extern "C" int32_t atlas_hip_packed_f4_rows_v1(const void* input, uint64_t io, const void* activation_scales,
                                               uint64_t ao, uint64_t activation_block, const void* weights, uint64_t wo,
                                               const void* scales, uint64_t so, uint64_t columns, uint64_t rows,
                                               uint64_t input_rows, const uint32_t* numbers, uint32_t used, void* output,
                                               uint64_t oo) {
    const int32_t refused = static_cast<int32_t>(hipErrorInvalidValue);
    // The bounds keep every product below in 64 bits.
    if (columns == 0u || columns % 2u != 0u || rows == 0u || columns > UINT32_MAX / rows || input_rows == 0u ||
        input_rows > UINT32_MAX || numbers == nullptr || used == 0u || used > kMaxRows) {
        return refused;
    }
    if (activation_scales != nullptr &&
        (activation_block == 0u || activation_block % kBlock != 0u || columns % activation_block != 0u ||
         !span(activation_scales, ao, input_rows * (columns / activation_block), 4u))) {
        return refused;
    }
    const uint64_t blocks = columns / kBlock + (columns % kBlock != 0u);
    if (!span(input, io, input_rows * columns, 4u) || !span(output, oo, used * rows, 4u) ||
        !span(weights, wo, rows * (columns / 2u), 1u) || !span(scales, so, rows * blocks, 1u)) {
        return refused;
    }
    RowNumbers list = {};
    for (uint32_t k = 0; k < used; ++k) {
        if (numbers[k] >= input_rows) return refused;
        list.row[k] = numbers[k];
    }
    const unsigned char* w = static_cast<const unsigned char*>(weights) + wo;
    // The codes are read 16 bytes at a time, one whole block.
    if (used == 1u || columns % kBlock != 0u || reinterpret_cast<uintptr_t>(w) % 16u != 0u) {
        return launch_one_by_one(input, io, activation_scales, ao, activation_block, weights, wo, scales, so, columns,
                                 rows, numbers, used, output, oo);
    }
    const auto launch = used == 2u ? launch_rows<2u> : launch_rows<kPieceRows>;
    return launch(floats_at(input, io), activation_scales == nullptr ? nullptr : floats_at(activation_scales, ao),
                  activation_scales == nullptr ? 0u : static_cast<uint32_t>(activation_block), w,
                  static_cast<const unsigned char*>(scales) + so, static_cast<uint32_t>(columns),
                  static_cast<uint32_t>(rows), list, used, floats_at(output, oo));
}

extern "C" int32_t atlas_hip_gated_product_rows_v1(const void* gate, uint64_t go, const void* up, uint64_t uo,
                                                   uint64_t features, const float* row_scales, uint32_t rows,
                                                   float limit, void* output, uint64_t oo) {
    if (!elementwise(features, rows) || row_scales == nullptr || !std::isfinite(limit) || limit < 0.0f ||
        !span(gate, go, rows * features, 4u) || !span(up, uo, rows * features, 4u) ||
        !span(output, oo, rows * features, 4u)) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    RowScales list = {};
    for (uint32_t k = 0; k < rows; ++k) {
        if (!std::isfinite(row_scales[k])) return static_cast<int32_t>(hipErrorInvalidValue);
        list.scale[k] = row_scales[k];
    }
    const dim3 grid(static_cast<uint32_t>((features - 1u) / kElementThreads + 1u), rows);
    return ATLAS_HIP_LAUNCH(gated_product_rows, grid, dim3(kElementThreads), 0, nullptr, floats_at(gate, go),
                            floats_at(up, uo), features, rows, limit, list, floats_at(output, oo));
}

extern "C" int32_t atlas_hip_accumulate_rows_v1(const void* contributions, uint64_t co, uint64_t features,
                                                const uint32_t* targets, uint64_t first, uint32_t rows, void* sums,
                                                uint64_t so, uint64_t sum_rows) {
    if (!elementwise(features, rows) || targets == nullptr || sum_rows == 0u || sum_rows > UINT32_MAX ||
        !span(contributions, co, rows * features, 4u) || !span(sums, so, sum_rows * features, 4u)) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    RowNumbers list = {};
    for (uint32_t k = 0; k < rows; ++k) {
        if (targets[k] >= sum_rows) return static_cast<int32_t>(hipErrorInvalidValue);
        list.row[k] = targets[k];
    }
    const dim3 grid(static_cast<uint32_t>((features - 1u) / kElementThreads + 1u), rows);
    return ATLAS_HIP_LAUNCH(accumulate_rows, grid, dim3(kElementThreads), 0, nullptr, floats_at(contributions, co),
                            features, rows, list, first, floats_at(sums, so));
}
