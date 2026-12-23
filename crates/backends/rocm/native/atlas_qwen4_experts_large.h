#ifndef ATLAS_QWEN4_EXPERTS_LARGE_H
#define ATLAS_QWEN4_EXPERTS_LARGE_H

#include "atlas_qwen4_lane_rows.h"
#include "atlas_qwen4_route.h"

#pragma clang fp contract(off)

// Routed experts of many tokens, grouped by expert on the device: one block runs one expert on up to eight of its
// (token, expert) slots and a tile of output rows, one lane per row, so an expert's weights are read once per
// group instead of once per token. `down` leaves one contribution per slot and `large_reduce` adds each token's
// in ascending expert id with the rounding of `rows_down_wide`, so every output is bit-equal to the rows kernels.
namespace {
constexpr uint32_t kLargeRows = 512u;
constexpr uint32_t kLargeSlots = kLargeRows * kExpertsMax;
constexpr uint32_t kLargeThreads = 128u;  // output rows of one block
constexpr uint32_t kLargeUpload = 64u;    // tokens whose pointers one launch stores

// The arguments of the large kernels; every per-slot and per-token table is in device memory.
struct LargeArgs {
    const uint32_t* ids;      // [slot] expert, in ascending id within a token
    const float* weights;     // [slot] router weight
    uint32_t* count;          // groups made by `large_group`
    uint32_t* order;          // slots sorted by expert, stably
    uint2* groups;            // (expert | size << 16, first position in `order`), sizes 8, then 4, 2, 1
    const float* const* inputs;  // the three pointer tables are one array, in this order
    float* const* activations;
    float* const* outputs;
    float* contributions;     // [slot][hidden]
    const ExpertPointers* experts;
    uint64_t hidden;
    uint64_t intermediate;
    uint32_t slots;
    uint32_t top_k;
    uint32_t candidates;
    uint32_t bf16;
};

typedef float LargeInput __attribute__((ext_vector_type(16)));

// Scalar loads: every address is the same for the whole block.
__device__ __forceinline__ LargeInput scalar_load16(const float* p) {
    typedef const __attribute__((address_space(4))) LargeInput __attribute__((aligned(4)))* C;
    return *(C)(p);
}

// The pointers of the tokens [first, first + count): input, activation scratch, output.
struct LargePointers {
    uint64_t token[3][kLargeUpload];
};

// Stores them in the device tables. A kernel, so that the launch path never waits for the stream.
__global__ __launch_bounds__(kLargeUpload) void large_pointers(FlowGate gate, LargePointers from,
                                                               uint64_t* to, uint32_t rows, uint32_t first,
                                                               uint32_t count) {
    atlas_flow_wait(gate);
    const uint32_t t = threadIdx.x;
    if (t < count) {
        for (uint32_t k = 0; k < 3u; ++k) to[k * rows + first + t] = from.token[k][t];
    }
    atlas_flow_done(gate);
}

// A stable counting sort of the slots by expert, then the group table. One block: thread t owns the experts
// t, t + 256, ... and scans every key for each of them. With `Tiles` the table is the fast kernels' instead:
// `tiles` of up to 16 slots of one expert, (expert | slots << 16, first position), and in `groups` the items of
// one or two of an expert's tiles, (expert | tiles << 16, first tile), the two-tile items first.
template <bool Tiles>
__global__ __launch_bounds__(256) void large_group(FlowGate gate, LargeArgs a, uint2* tiles) {
    atlas_flow_wait(gate);
    __shared__ __attribute__((aligned(16))) uint32_t key[kLargeSlots];
    __shared__ uint32_t first[kCandidatesMax + 1u];
    __shared__ uint32_t before[4][kCandidatesMax];  // groups of 8, 4, 2 and 1 of the lower experts
    __shared__ uint32_t total[3];                   // groups of 8, 4 and 2 of all experts
    const uint32_t t = threadIdx.x;
    const uint32_t quads = (a.slots + 3u) / 4u;
    for (uint32_t i = t; i < quads * 4u; i += 256u) {
        // An id outside the table (ids not written after a timed-out flow wait) runs as expert 0.
        const uint32_t id = i < a.slots ? a.ids[i] : 0xFFFFFFFFu;
        key[i] = i < a.slots && id >= a.candidates ? 0u : id;
    }
    __syncthreads();
    const uint4* wide = reinterpret_cast<const uint4*>(key);
    for (uint32_t e = t; e < a.candidates; e += 256u) {
        uint32_t n = 0u;
        for (uint32_t q = 0; q < quads; ++q) {
            const uint4 v = wide[q];
            n += (v.x == e ? 1u : 0u) + (v.y == e ? 1u : 0u) + (v.z == e ? 1u : 0u) + (v.w == e ? 1u : 0u);
        }
        first[e] = n;
    }
    __syncthreads();
    if (Tiles && t == 0u) {
        uint32_t start = 0u, pairs = 0u, singles = 0u, packed = 0u;
        for (uint32_t e = 0; e < a.candidates; ++e) {
            const uint32_t n = first[e];
            first[e] = start;
            before[0][e] = pairs;
            before[1][e] = singles;
            before[2][e] = packed;
            start += n;
            pairs += (n + 15u) / 32u;
            singles += (n % 32u) != 0u && (n % 32u) <= 16u ? 1u : 0u;
            packed += (n + 15u) / 16u;
        }
        first[a.candidates] = start;
        total[0] = pairs;
        a.count[0] = pairs + singles;
        a.count[1] = packed;
    } else if (t == 0u) {
        uint32_t start = 0u, eights = 0u, fours = 0u, twos = 0u, ones = 0u;
        for (uint32_t e = 0; e < a.candidates; ++e) {
            const uint32_t n = first[e];
            first[e] = start;
            before[0][e] = eights;
            before[1][e] = fours;
            before[2][e] = twos;
            before[3][e] = ones;
            start += n;
            eights += n / 8u;
            fours += (n >> 2) & 1u;
            twos += (n >> 1) & 1u;
            ones += n & 1u;
        }
        first[a.candidates] = start;
        total[0] = eights;
        total[1] = fours;
        total[2] = twos;
        a.count[0] = eights + fours + twos + ones;
    }
    __syncthreads();
    for (uint32_t e = t; e < a.candidates; e += 256u) {
        const uint32_t start = first[e];
        const uint32_t n = first[e + 1u] - start;
        if (n == 0u) continue;
        uint32_t at = start;
        for (uint32_t q = 0; q < quads; ++q) {
            const uint4 v = wide[q];
            if (v.x == e) a.order[at++] = 4u * q;
            if (v.y == e) a.order[at++] = 4u * q + 1u;
            if (v.z == e) a.order[at++] = 4u * q + 2u;
            if (v.w == e) a.order[at++] = 4u * q + 3u;
        }
        if constexpr (Tiles) {
            const uint32_t tile = before[2][e];
            for (uint32_t k = 0; k < (n + 15u) / 16u; ++k) {
                const uint32_t left = n - 16u * k;
                tiles[tile + k] = make_uint2(e | ((left < 16u ? left : 16u) << 16), start + 16u * k);
            }
            const uint32_t pairs = (n + 15u) / 32u;
            for (uint32_t i = 0; i < pairs; ++i) a.groups[before[0][e] + i] = make_uint2(e | (2u << 16), tile + 2u * i);
            if ((n % 32u) != 0u && (n % 32u) <= 16u) {
                a.groups[total[0] + before[1][e]] = make_uint2(e | (1u << 16), tile + 2u * pairs);
            }
            continue;
        }
        for (uint32_t g = 0; g < n / 8u; ++g) a.groups[before[0][e] + g] = make_uint2(e | (8u << 16), start + 8u * g);
        uint32_t base = total[0];
        if ((n & 4u) != 0u) a.groups[base + before[1][e]] = make_uint2(e | (4u << 16), start + (n & ~7u));
        base += total[1];
        if ((n & 2u) != 0u) a.groups[base + before[2][e]] = make_uint2(e | (2u << 16), start + (n & ~3u));
        base += total[2];
        if ((n & 1u) != 0u) a.groups[base + before[3][e]] = make_uint2(e | (1u << 16), start + n - 1u);
    }
    atlas_flow_done(gate);
}

// The rows blockIdx.y * 128 + lane of one expert's gate and up (`Up`) or down matrix for T slots: the inputs are
// scalar loads and the eight lane accumulators of every slot stay in registers. Order per row and slot is the
// wide kernels': p left to right in the block, acc[b % 8] += s_eff * p in increasing b, then the adjacent tree.
// Past kLaneInputsAhead slots, a slot's input load waits for the dot product of the slot that many before it.
template <uint32_t T, bool Up>
__device__ __forceinline__ void large_body(const LargeArgs& a, uint32_t expert, uint32_t start) {
    const ExpertPointers* table = a.experts + expert;
    const unsigned char* codes = scalar_load(Up ? &table->gate_up_codes : &table->down_codes);
    const unsigned char* scales = scalar_load(Up ? &table->gate_up_scales : &table->down_scales);
    const float ts = scalar_load(scalar_load(Up ? &table->gate_up_tensor_scale : &table->down_tensor_scale));
    const uint64_t cols = Up ? a.hidden : a.intermediate;
    const uint64_t rows = Up ? a.intermediate : a.hidden;
    static_assert(T <= kLaneInputsAhead || T % kLaneInputsAhead == 0u, "whole batches of input loads");
    const uint32_t chunks = static_cast<uint32_t>(cols / 128u);
    uint32_t slot[T];
    const float* x[T];
#pragma unroll
    for (uint32_t t = 0; t < T; ++t) {
        const uint32_t s = scalar_load(a.order + start + t);
        slot[t] = s < a.slots ? s : 0u;
        const uint32_t token = slot[t] / a.top_k;
        x[t] = Up ? scalar_load(a.inputs + token)
                  : scalar_load(a.activations + token) + static_cast<uint64_t>(slot[t] % a.top_k) * a.intermediate;
    }
    const uint32_t row = blockIdx.y * kLargeThreads + threadIdx.x;
    float value[Up ? 2 : 1][T];
#pragma unroll
    for (uint32_t side = 0; side < (Up ? 2u : 1u); ++side) {
        const uint64_t r = row + side * rows;
        const unsigned char* row_codes = codes + r * (cols / 2u);
        const unsigned char* row_scales = scales + r * (cols / kBlock);
        float acc[T][8];
#pragma unroll
        for (uint32_t t = 0; t < T; ++t)
#pragma unroll
            for (uint32_t j = 0; j < 8u; ++j) acc[t][j] = 0.0f;
#pragma unroll 1
        for (uint32_t m = 0; m < chunks; ++m) {
            uint4 words[4];
#pragma unroll
            for (uint32_t q = 0; q < 4u; ++q) {
                words[q] = weight_load<false>(reinterpret_cast<const uint4*>(row_codes) + 4u * m + q);
            }
            const uint2 sw = weight_load<false>(reinterpret_cast<const uint2*>(row_scales) + m);
#pragma unroll
            for (uint32_t j = 0; j < 8u; ++j) {
                float e[16];
                float half[8];
                e2m1_word_values((j & 1u) != 0u ? words[j / 2u].z : words[j / 2u].x, half);
#pragma unroll
                for (uint32_t k = 0; k < 8u; ++k) e[k] = half[k];
                e2m1_word_values((j & 1u) != 0u ? words[j / 2u].w : words[j / 2u].y, half);
#pragma unroll
                for (uint32_t k = 0; k < 8u; ++k) e[8u + k] = half[k];
                const float s = __fmul_rn(e4m3_value(((j < 4u ? sw.x : sw.y) >> (8u * (j % 4u))) & 0xFFu), ts);
                // The weights held opaque keep multiply and add plain two-source operations, which dual-issue.
#pragma unroll
                for (uint32_t k = 0; k < 16u; ++k) asm("" : "+v"(e[k]));
                float p[T];
#pragma unroll
                for (uint32_t first = 0; first < T; first += kLaneInputsAhead) {
                    constexpr uint32_t N = T < kLaneInputsAhead ? T : kLaneInputsAhead;
                    LargeInput v[N];
#pragma unroll
                    for (uint32_t n = 0; n < N; ++n) {
                        const float* in = x[first + n];
                        if (first != 0u) in = pointer_after(in, p[first + n - kLaneInputsAhead]);
                        v[n] = scalar_load16(in + (m * 8u + j) * kBlock);
                        p[first + n] = 0.0f;
                    }
#pragma unroll
                    for (uint32_t k = 0; k < 16u; ++k)
#pragma unroll
                        for (uint32_t n = 0; n < N; ++n)
                            p[first + n] = __fadd_rn(p[first + n], __fmul_rn(e[k], v[n][k]));
                }
#pragma unroll
                for (uint32_t t = 0; t < T; ++t) acc[t][j] = __fadd_rn(acc[t][j], __fmul_rn(s, p[t]));
                __builtin_amdgcn_sched_barrier(0);
            }
        }
#pragma unroll
        for (uint32_t t = 0; t < T; ++t) {
            const float sum = __fadd_rn(
                __fadd_rn(__fadd_rn(acc[t][0], acc[t][1]), __fadd_rn(acc[t][2], acc[t][3])),
                __fadd_rn(__fadd_rn(acc[t][4], acc[t][5]), __fadd_rn(acc[t][6], acc[t][7])));
            value[side][t] = atlas_q4_round(sum, a.bf16);
        }
    }
#pragma unroll
    for (uint32_t t = 0; t < T; ++t) {
        if constexpr (Up) {
            float* out = scalar_load(a.activations + slot[t] / a.top_k) +
                         static_cast<uint64_t>(slot[t] % a.top_k) * a.intermediate;
            out[row] = glu_value(value[0][t], value[1][t], a.bf16);
        } else {
            const float weight = scalar_load(a.weights + slot[t]);
            a.contributions[static_cast<uint64_t>(slot[t]) * a.hidden + row] =
                atlas_q4_round(__fmul_rn(value[0][t], weight), a.bf16);
        }
    }
}

// Grid (bound on the group count, rows / 128). One launch for all sizes, largest first, so that the short groups
// fill in behind the long ones; blocks past the real count only count themselves done.
template <bool Up>
__global__ __launch_bounds__(kLargeThreads) void large_expert(FlowGate gate, LargeArgs a) {
    atlas_flow_wait(gate);
    if (blockIdx.x < scalar_load(a.count)) {
        const uint2 group = __builtin_bit_cast(uint2, scalar_load(reinterpret_cast<const uint64_t*>(a.groups + blockIdx.x)));
        const uint32_t expert = (group.x & 0xFFFFu) < a.candidates ? group.x & 0xFFFFu : 0u;
        const uint32_t size = group.x >> 16;
        const uint32_t start = group.y < a.slots ? group.y : 0u;
        if (size == 8u && start + 8u <= a.slots) {
            large_body<8u, Up>(a, expert, start);
        } else if (size == 4u && start + 4u <= a.slots) {
            large_body<4u, Up>(a, expert, start);
        } else if (size == 2u && start + 2u <= a.slots) {
            large_body<2u, Up>(a, expert, start);
        } else {
            large_body<1u, Up>(a, expert, start);
        }
    }
    atlas_flow_done(gate);
}

// Grid (tokens, ceil(hidden / 256)): the token's contributions in ascending expert id, rounded after each add.
__global__ __launch_bounds__(256) void large_reduce(FlowGate gate, LargeArgs a) {
    atlas_flow_wait(gate);
    const uint64_t col = static_cast<uint64_t>(blockIdx.y) * 256u + threadIdx.x;
    if (col < a.hidden) {
        const float* part = a.contributions + static_cast<uint64_t>(blockIdx.x) * a.top_k * a.hidden + col;
        float sum = 0.0f;
        for (uint32_t e = 0; e < a.top_k; ++e) sum = atlas_q4_round(__fadd_rn(sum, part[e * a.hidden]), a.bf16);
        scalar_load(a.outputs + blockIdx.x)[col] = sum;
    }
    atlas_flow_done(gate);
}

bool large_applies(const AtlasHipRoutedRowsV1& x) {
    // Bits 1 and 2: every expert's scale rows are 4-byte aligned.
    return x.rows <= kLargeRows && x.hidden % 128u == 0u && x.intermediate % 128u == 0u && (x.flags & 6u) == 6u;
}

// Every group holds at least one slot. An expert of n = 8 q + r slots makes q + popcount(r) groups, which is
// n / 8 + popcount(r) - r / 8, and the last two terms are largest at r = 7: at most (n + 17) / 8 groups.
uint32_t large_group_bound(uint32_t slots, uint32_t candidates) {
    const uint32_t experts = candidates < slots ? candidates : slots;
    const uint32_t bound = (slots + 17u * experts) / 8u;
    return bound < slots ? bound : slots;
}

// Lays the large tables out in `scratch`, which holds at least the bytes the caller's size function gives for
// kLargeRows tokens.
void large_layout(const AtlasHipRoutedRowsV1& x, unsigned char* scratch, LargeArgs& a) {
    const uint32_t slots = x.rows * x.top_k;
    const auto round16 = [](uint64_t bytes) { return (bytes + 15u) / 16u * 16u; };
    const uint64_t order = 16u;
    const uint64_t groups = order + round16(slots * 4ull);
    const uint64_t pointers = groups + round16(slots * 8ull);
    const uint64_t contributions = pointers + round16(x.rows * 24ull);
    uint64_t* table = reinterpret_cast<uint64_t*>(scratch + pointers);
    a.count = reinterpret_cast<uint32_t*>(scratch);
    a.order = reinterpret_cast<uint32_t*>(scratch + order);
    a.groups = reinterpret_cast<uint2*>(scratch + groups);
    a.inputs = reinterpret_cast<const float* const*>(table);
    a.activations = reinterpret_cast<float* const*>(table + x.rows);
    a.outputs = reinterpret_cast<float* const*>(table + 2u * x.rows);
    a.contributions = reinterpret_cast<float*>(scratch + contributions);
    a.experts = reinterpret_cast<const ExpertPointers*>(atlas_bytes_at(x.table, x.table_offset));
    a.hidden = x.hidden;
    a.intermediate = x.intermediate;
    a.slots = slots;
    a.top_k = x.top_k;
    a.candidates = x.candidates;
    a.bf16 = x.bf16_rounding;
}

int32_t launch_large_pointers(const AtlasHipRoutedRowsV1& x, const LargeArgs& a) {
    uint64_t* table = reinterpret_cast<uint64_t*>(const_cast<float**>(a.inputs));
    for (uint32_t first = 0; first < x.rows; first += kLargeUpload) {
        const uint32_t count = x.rows - first < kLargeUpload ? x.rows - first : kLargeUpload;
        LargePointers from = {};
        for (uint32_t t = 0; t < count; ++t) {
            const uint32_t r = first + t;
            from.token[0][t] = reinterpret_cast<uint64_t>(atlas_input_at(x.inputs[r], x.input_offsets[r]));
            from.token[1][t] = reinterpret_cast<uint64_t>(atlas_output_at(x.activations[r], x.activation_offsets[r]));
            from.token[2][t] = reinterpret_cast<uint64_t>(atlas_output_at(x.outputs[r], x.output_offsets[r]));
        }
        const int32_t status = ATLAS_HIP_FLOW(large_pointers, dim3(1), dim3(kLargeUpload), 0, nullptr, from, table,
                                              x.rows, first, count);
        if (status != 0) return status;
    }
    return 0;
}

// Grouping, gate-up, down and the per-token sum of a routed step; each waits for the one before it.
int32_t launch_large(const LargeArgs& a, uint32_t rows) {
    int32_t status = ATLAS_HIP_FLOW((large_group<false>), dim3(1), dim3(256), 0, nullptr, a, nullptr);
    if (status != 0) return status;
    const uint32_t bound = large_group_bound(a.slots, a.candidates);
    const dim3 up(bound, static_cast<uint32_t>(a.intermediate / kLargeThreads));
    status = ATLAS_HIP_FLOW((large_expert<true>), up, dim3(kLargeThreads), 0, nullptr, a);
    if (status != 0) return status;
    const dim3 down(bound, static_cast<uint32_t>(a.hidden / kLargeThreads));
    status = ATLAS_HIP_FLOW((large_expert<false>), down, dim3(kLargeThreads), 0, nullptr, a);
    if (status != 0) return status;
    const dim3 sums(rows, static_cast<uint32_t>(atlas_ceil_div(a.hidden, 256u)));
    return ATLAS_HIP_FLOW(large_reduce, sums, dim3(256), 0, nullptr, a);
}
}  // namespace

#endif
