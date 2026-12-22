// The shared-expert tail (`glu_linear_gated_add`) for up to kRowsMax tokens per launch: the down weights are read
// once, and every token's output is the chain atlas_hip_glu_linear_gated_add_v1 computes for it alone.
namespace {
struct GluRowsTable {
    const float* gate[kRowsMax];
    const float* up[kRowsMax];
    const float* activation[kRowsMax];
    const float* base[kRowsMax];
    const float* logit[kRowsMax];
    float* output[kRowsMax];
    uint32_t used;
};

// The rounded GLU of every token's gate and up into its activation, grid (blocks, tokens).
__global__ void rounded_glu_rows(FlowGate gate_flow, GluRowsTable table, uint64_t n, uint32_t bf16) {
    atlas_flow_wait(gate_flow);
    const float* gate = table.gate[blockIdx.y];
    const float* up = table.up[blockIdx.y];
    float* output = const_cast<float*>(table.activation[blockIdx.y]);
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
        output[i] = glu_value(gate[i], up[i], bf16);
    }
    atlas_flow_done(gate_flow);
}

// `glu_linear_gated_add<16, 16, 512>` per token: the GLU on load, the gated add on store.
template <uint32_t R, uint32_t H, uint32_t T>
__device__ __forceinline__ void glu_linear_gated_add_rows_body(const GluRowsTable& table, const unsigned char* weights,
                                                               uint64_t columns, uint64_t rows, uint32_t bf16) {
    tiled_rows_multi<R, H, T>(
        weights, rows, static_cast<uint64_t>(blockIdx.x) * R, table.used, columns,
        [&](uint32_t n, uint64_t col) { return glu_value(table.gate[n][col], table.up[n][col], bf16); },
        [&](uint32_t n, uint64_t row, float sum) {
            const float gate = atlas_q4_round(atlas_q4_sigmoid(table.logit[n][0]), bf16);
            table.output[n][row] = gated_add_value(table.base[n][row], gate, atlas_q4_round(sum, bf16), bf16);
        });
}

template <uint32_t R, uint32_t H, uint32_t T>
__global__ __launch_bounds__(R* H) void glu_linear_gated_add_rows(FlowGate flow, GluRowsTable table,
                                                                  const unsigned char* weights, uint64_t columns,
                                                                  uint64_t rows, uint32_t bf16) {
    atlas_flow_wait(flow);
    glu_linear_gated_add_rows_body<R, H, T>(table, weights, columns, rows, bf16);
    atlas_flow_done(flow);
}

// `parallel_linear_gated_add` per token over the activations `rounded_glu_rows` wrote.
template <uint32_t Dtype>
__device__ __forceinline__ void parallel_linear_gated_add_rows_body(const GluRowsTable& table,
                                                                    const unsigned char* weights,
                                                                    const float* scales, uint64_t columns,
                                                                    uint64_t rows, uint32_t bf16) {
    const uint64_t row_bytes = columns * atlas_q4_element(Dtype);
    const uint32_t team = threadIdx.x / kSummationLanes;
    const uint32_t lane = threadIdx.x % kSummationLanes;
    const uint64_t step = static_cast<uint64_t>(gridDim.x) * kTeams;
    for (uint64_t row0 = static_cast<uint64_t>(blockIdx.x) * kTeams; row0 < rows; row0 += step) {
        const uint64_t row = row0 + team;
        float acc[kRowsMax];
        team_partial_rows<Dtype, kSummationLanes, kParallelWindow>(weights + (row < rows ? row : rows - 1u) * row_bytes,
                                                                    columns, table.activation, table.used, lane, acc);
#pragma unroll
        for (uint32_t n = 0; n < kRowsMax; ++n) {
            if (n >= table.used) continue;
            const float sum = team_sum<kSummationLanes, kParallelBlock>(acc[n]);
            if (lane == 0u && row < rows) {
                const float gate = atlas_q4_round(atlas_q4_sigmoid(table.logit[n][0]), bf16);
                const float rounded = atlas_q4_round(atlas_q4_scaled<Dtype>(sum, scales, row), bf16);
                table.output[n][row] = gated_add_value(table.base[n][row], gate, rounded, bf16);
            }
        }
    }
}

template <uint32_t Dtype>
__global__ __launch_bounds__(kParallelBlock) void parallel_linear_gated_add_rows(
    FlowGate flow, GluRowsTable table, const unsigned char* weights, const float* scales, uint64_t columns,
    uint64_t rows, uint32_t bf16) {
    atlas_flow_wait(flow);
    parallel_linear_gated_add_rows_body<Dtype>(table, weights, scales, columns, rows, bf16);
    atlas_flow_done(flow);
}

// The most tokens the gated-add team kernels serve; more go to the lane or wave kernels.
constexpr uint32_t kGatedAddFewMax = 3u;

// `parallel_linear_gated_add_rows` for int8 or BF16 vector rows against N (2 to kGatedAddFewMax) tokens, in the single-row
// team kernel shape with the weights read once for all.
template <uint32_t Dtype, uint32_t N>
__global__ __launch_bounds__(kParallelBlock) void parallel_linear_gated_add_few(FlowGate flow, GluRowsTable table,
                                                                                const unsigned char* weights,
                                                                                const float* scales, uint64_t columns,
                                                                                uint64_t rows, uint32_t bf16) {
    atlas_flow_wait(flow);
    const uint64_t row_bytes = columns * atlas_q4_element(Dtype);
    parallel_rows_few<Dtype, kSummationLanes, kParallelBlock, kWindowOf<Dtype>, N>(
        table.activation, columns, rows, static_cast<uint64_t>(blockIdx.x) * kTeams,
        static_cast<uint64_t>(gridDim.x) * kTeams, [&](uint64_t row) { return weights + row * row_bytes; },
        [&](uint32_t n, uint64_t row, float sum) {
            const float gate = atlas_q4_round(atlas_q4_sigmoid(table.logit[n][0]), bf16);
            const float rounded = atlas_q4_round(atlas_q4_scaled<Dtype>(sum, scales, row), bf16);
            table.output[n][row] = gated_add_value(table.base[n][row], gate, rounded, bf16);
        });
    atlas_flow_done(flow);
}

// `parallel_linear_gated_add_rows` for int8 or BF16 vector rows, a wave per kWaveRows rows.
template <uint32_t Dtype>
__device__ __forceinline__ void wave_linear_gated_add_rows_body(const GluRowsTable& table,
                                                                const unsigned char* weights, const float* scales,
                                                                uint64_t columns, uint64_t rows, uint32_t bf16) {
    const uint64_t row_bytes = columns * atlas_q4_element(Dtype);
    constexpr uint64_t step = kWaveBlockRows<kRowsMax>;
    wave_rows_from<Dtype, kRowsMax>(
        table.activation, table.used, columns, rows, static_cast<uint64_t>(blockIdx.x) * step,
        static_cast<uint64_t>(gridDim.x) * step, [&](uint64_t row) { return weights + row * row_bytes; },
        [&](uint32_t n, uint64_t row, float sum) {
            const float gate = atlas_q4_round(atlas_q4_sigmoid(table.logit[n][0]), bf16);
            const float rounded = atlas_q4_round(atlas_q4_scaled<Dtype>(sum, scales, row), bf16);
            table.output[n][row] = gated_add_value(table.base[n][row], gate, rounded, bf16);
        });
}

template <uint32_t Dtype>
__global__ __launch_bounds__(kWaveBlock) void wave_linear_gated_add_rows(FlowGate flow, GluRowsTable table,
                                                                         const unsigned char* weights,
                                                                         const float* scales, uint64_t columns,
                                                                         uint64_t rows, uint32_t bf16) {
    atlas_flow_wait(flow);
    wave_linear_gated_add_rows_body<Dtype>(table, weights, scales, columns, rows, bf16);
    atlas_flow_done(flow);
}

// `lane_rows_from` for int8 down rows of 512 columns against N (2 to 8) tokens: every block reads 32 rows once for
// all tokens.
template <uint32_t N>
__global__ __launch_bounds__(kLaneBlock<32u>) void lane_linear_gated_add_rows(FlowGate flow, GluRowsTable table,
                                                                            const unsigned char* weights,
                                                                            const float* scales, uint64_t rows,
                                                                            uint32_t bf16) {
    atlas_flow_wait(flow);
    lane_rows_from<3u, N, 32u, 2u, 1u>(
        table.activation, table.used, 512u, rows, static_cast<uint64_t>(blockIdx.x) * 32ull,
        static_cast<uint64_t>(gridDim.x) * 32ull, [&](uint64_t row) { return weights + row * 512u; },
        [&](uint32_t n, uint64_t row, float sum) {
            const float gate = atlas_q4_round(atlas_q4_sigmoid(table.logit[n][0]), bf16);
            const float rounded = atlas_q4_round(atlas_q4_scaled<3u>(sum, scales, row), bf16);
            table.output[n][row] = gated_add_value(table.base[n][row], gate, rounded, bf16);
        });
    atlas_flow_done(flow);
}

#if !ATLAS_Q4_ROWS_WIDE
// The rounded down product alone, left in `output` for `rows_down_wide_add`.
template <uint32_t N>
__global__ __launch_bounds__(kLaneBlock<32u>) void lane_linear_rounded_rows(FlowGate flow, GluRowsTable table,
                                                                          const unsigned char* weights,
                                                                          const float* scales, uint64_t rows,
                                                                          uint32_t bf16) {
    atlas_flow_wait(flow);
    lane_rows_from<3u, N, 32u, 2u, 1u>(
        table.activation, table.used, 512u, rows, static_cast<uint64_t>(blockIdx.x) * 32ull,
        static_cast<uint64_t>(gridDim.x) * 32ull, [&](uint64_t row) { return weights + row * 512u; },
        [&](uint32_t n, uint64_t row, float sum) {
            table.output[n][row] = atlas_q4_round(atlas_q4_scaled<3u>(sum, scales, row), bf16);
        });
    atlas_flow_done(flow);
}
#endif

int32_t launch_lane_gated_add(uint32_t used, const GluRowsTable& table, const unsigned char* w, const float* scales,
                              uint64_t rows, uint32_t bf16) {
    const uint64_t blocks = (rows + 31u) / 32u;
    const dim3 grid(static_cast<uint32_t>(blocks < atlas_max_grid ? blocks : atlas_max_grid));
    if (used <= 2u) {
        return ATLAS_HIP_FLOW((lane_linear_gated_add_rows<2u>), grid, dim3(kLaneBlock<32u>), 0, nullptr, table, w,
                              scales, rows, bf16);
    }
    if (used <= 4u) {
        return ATLAS_HIP_FLOW((lane_linear_gated_add_rows<4u>), grid, dim3(kLaneBlock<32u>), 0, nullptr, table, w,
                              scales, rows, bf16);
    }
    return ATLAS_HIP_FLOW((lane_linear_gated_add_rows<8u>), grid, dim3(kLaneBlock<32u>), 0, nullptr, table, w, scales,
                          rows, bf16);
}

// `parallel_linear_gated_add_few` for `used` (2 to kGatedAddFewMax) tokens of int8 or BF16 rows.
template <uint32_t Dtype>
int32_t launch_gated_add_few(uint32_t used, const GluRowsTable& table, const unsigned char* w, const float* scales,
                             uint64_t columns, uint64_t rows, uint32_t bf16) {
    const dim3 grid(atlas_q4_grid(rows, kTeams));
    switch (used) {
        case 2u:
            return ATLAS_HIP_FLOW((parallel_linear_gated_add_few<Dtype, 2u>), grid, dim3(kParallelBlock), 0, nullptr,
                                  table, w, scales, columns, rows, bf16);
        default:
            return ATLAS_HIP_FLOW((parallel_linear_gated_add_few<Dtype, 3u>), grid, dim3(kParallelBlock), 0, nullptr,
                                  table, w, scales, columns, rows, bf16);
    }
}

int32_t glu_rows_batch(const void* const* gates, const uint64_t* gate_offsets, const void* const* ups,
                       const uint64_t* up_offsets, const unsigned char* w, const float* scales, uint64_t columns,
                       uint64_t rows,
                       uint32_t dtype, uint32_t bf16, const void* const* bases, const uint64_t* base_offsets,
                       const void* const* logits, const uint64_t* logit_offsets, void* const* outputs,
                       const uint64_t* output_offsets, uint32_t used, float* scratch, uint32_t parallel) {
    GluRowsTable table = {};
    table.used = used;
    for (uint32_t n = 0; n < used; ++n) {
        table.gate[n] = atlas_input_at(gates[n], gate_offsets[n]);
        table.up[n] = atlas_input_at(ups[n], up_offsets[n]);
        table.activation[n] = scratch + static_cast<uint64_t>(n) * columns;
        table.base[n] = atlas_input_at(bases[n], base_offsets[n]);
        table.logit[n] = atlas_input_at(logits[n], logit_offsets[n]);
        table.output[n] = atlas_output_at(outputs[n], output_offsets[n]);
    }
    if (parallel == 0u) {
        return ATLAS_HIP_FLOW((glu_linear_gated_add_rows<16, 16, 256>), dim3(atlas_q4_grid(rows, 16)), dim3(256), 0,
                                nullptr, table, w, columns, rows, bf16);
    }
    const int32_t glu = ATLAS_HIP_FLOW(rounded_glu_rows, dim3(atlas_q4_grid(columns, atlas_q4_threads), used),
                                         dim3(atlas_q4_threads), 0, nullptr, table, columns, bf16);
    if (glu != 0) return glu;
    if (dtype == 3u && columns == 512u && used >= 2u && used <= 8u) {
        return launch_lane_gated_add(used, table, w, scales, rows, bf16);
    }
    if (used >= 2u && used <= kGatedAddFewMax && (dtype == 2u || dtype == 3u)) {
        return dtype == 3u ? launch_gated_add_few<3u>(used, table, w, scales, columns, rows, bf16)
                           : launch_gated_add_few<2u>(used, table, w, nullptr, columns, rows, bf16);
    }
    const dim3 wave_grid(atlas_q4_grid(rows, kWaveBlockRows<kRowsMax>));
    if (dtype == 3u) {
        return ATLAS_HIP_FLOW(wave_linear_gated_add_rows<3u>, wave_grid, dim3(kWaveBlock), 0, nullptr, table, w,
                                scales, columns, rows, bf16);
    }
    if (dtype == 2u) {
        return ATLAS_HIP_FLOW(wave_linear_gated_add_rows<2u>, wave_grid, dim3(kWaveBlock), 0, nullptr, table, w,
                                nullptr, columns, rows, bf16);
    }
    return ATLAS_HIP_FLOW(parallel_linear_gated_add_rows<1u>, dim3(atlas_q4_grid(rows, kTeams)), dim3(kParallelBlock),
                            0, nullptr, table, w, nullptr, columns, rows, bf16);
}
}  // namespace

extern "C" int32_t ATLAS_Q4_ROWS_ENTRY(atlas_hip_glu_linear_gated_add_rows_v1)(
    const void* const* gates, const uint64_t* gate_offsets, const void* const* ups, const uint64_t* up_offsets,
    const void* weights, uint64_t weight_offset, const void* scales, uint64_t scales_offset, uint64_t columns,
    uint64_t rows, uint32_t dtype, uint32_t bf16_rounding, const void* const* bases, const uint64_t* base_offsets,
    const void* const* logits, const uint64_t* logit_offsets, void* const* outputs, const uint64_t* output_offsets,
    uint32_t used, void* scratch, uint64_t scratch_bytes, uint32_t parallel) {
    const uint64_t element = atlas_q4_element(dtype);
    if (gates == nullptr || gate_offsets == nullptr || ups == nullptr || up_offsets == nullptr ||
        bases == nullptr || base_offsets == nullptr || logits == nullptr || logit_offsets == nullptr ||
        outputs == nullptr || output_offsets == nullptr || used == 0u || dtype < 1u || dtype > 3u ||
        !atlas_q4_valid_scales(dtype, scales, scales_offset, rows) ||
        bf16_rounding > 1u || parallel > 1u || columns == 0u || rows == 0u || rows > UINT64_MAX / columns ||
        columns > UINT64_MAX / 4u - rows || !atlas_q4_valid_span(weights, weight_offset, rows * columns, element)) {
        return atlas_q4_invalid();
    }
#if !ATLAS_Q4_ROWS_WIDE
    if (used > kRowsMax) {
        return atlas_hip_glu_linear_gated_add_rows_v1_wide(gates, gate_offsets, ups, up_offsets, weights, weight_offset,
                                                           scales, scales_offset, columns, rows, dtype, bf16_rounding, bases, base_offsets,
                                                           logits, logit_offsets, outputs, output_offsets, used,
                                                           scratch, scratch_bytes, parallel);
    }
#endif
    for (uint32_t n = 0; n < used; ++n) {
        if (!atlas_q4_valid_span(gates[n], gate_offsets[n], columns, 4u) ||
            !atlas_q4_valid_span(ups[n], up_offsets[n], columns, 4u) ||
            !atlas_q4_valid_span(bases[n], base_offsets[n], rows, 4u) ||
            !atlas_q4_valid_span(logits[n], logit_offsets[n], 1u, 4u) ||
            !atlas_q4_valid_span(outputs[n], output_offsets[n], rows, 4u)) {
            return atlas_q4_invalid();
        }
    }
    if (dtype == 3u) parallel = 1u;
    const unsigned char* w = atlas_bytes_at(weights, weight_offset);
    const float* row_scales = dtype == 3u ? atlas_input_at(scales, scales_offset) : nullptr;
    const uint64_t batch_floats = static_cast<uint64_t>(used < kRowsMax ? used : kRowsMax) * columns;
    const bool grouped = atlas_q4_vector_rows(w, columns, element) && (parallel != 0u || dtype == 2u) &&
                         (parallel == 0u || (scratch != nullptr && scratch_bytes / 4u >= batch_floats));
    for (uint32_t start = 0; start < used; start += kRowsMax) {
        const uint32_t batch = used - start < kRowsMax ? used - start : kRowsMax;
        int32_t status = 0;
        if (grouped) {
            status = glu_rows_batch(gates + start, gate_offsets + start, ups + start, up_offsets + start, w, row_scales, columns,
                                    rows, dtype, bf16_rounding, bases + start, base_offsets + start, logits + start,
                                    logit_offsets + start, outputs + start, output_offsets + start, batch,
                                    static_cast<float*>(scratch), parallel);
        } else {
            // One fused call per token, as the per-row path makes.
            for (uint32_t n = start; n < start + batch && status == 0; ++n) {
                status = atlas_hip_glu_linear_gated_add_v1(gates[n], gate_offsets[n], ups[n], up_offsets[n], weights,
                                                           weight_offset, scales, scales_offset, columns, rows, dtype, bf16_rounding,
                                                           bases[n], base_offsets[n], logits[n], logit_offsets[n],
                                                           outputs[n], output_offsets[n], scratch, scratch_bytes,
                                                           parallel);
            }
        }
        if (status != 0) return status;
    }
    return 0;
}

#if !ATLAS_Q4_ROWS_WIDE
extern "C" int32_t atlas_hip_qwen4_shared_down_rows_v1(const AtlasHipMoeLinearsV1* linears, uint32_t used, uint64_t rows,
                                                       uint32_t bf16_rounding, void* const* outputs,
                                                       const uint64_t* output_offsets) {
    if (linears == nullptr || linears->gate_up == nullptr || outputs == nullptr || output_offsets == nullptr ||
        used < 2u || used > 8u || rows == 0u || rows > UINT64_MAX / 512u || bf16_rounding > 1u ||
        linears->shared_width != 512u || linears->scratch == nullptr || linears->scratch_bytes / 4u < used * 512ull ||
        !atlas_q4_valid_scales(3u, linears->down_scales, linears->down_scales_offset, rows) ||
        !atlas_q4_valid_span(linears->down, linears->down_offset, rows * 512u, 1u)) {
        return atlas_q4_invalid();
    }
    const unsigned char* w = atlas_bytes_at(linears->down, linears->down_offset);
    if (!atlas_q4_vector_rows(w, 512u, 1u)) return atlas_q4_invalid();
    GluRowsTable table = {};
    table.used = used;
    for (uint32_t n = 0; n < used; ++n) {
        const AtlasHipLinearSegmentV1& gate = linears->gate_up[2u * n];
        const AtlasHipLinearSegmentV1& up = linears->gate_up[2u * n + 1u];
        if (!atlas_q4_valid_span(gate.output, gate.output_offset, 512u, 4u) ||
            !atlas_q4_valid_span(up.output, up.output_offset, 512u, 4u) ||
            !atlas_q4_valid_span(outputs[n], output_offsets[n], rows, 4u)) {
            return atlas_q4_invalid();
        }
        table.gate[n] = atlas_input_at(gate.output, gate.output_offset);
        table.up[n] = atlas_input_at(up.output, up.output_offset);
        table.activation[n] = static_cast<float*>(linears->scratch) + n * 512ull;
        table.output[n] = atlas_output_at(outputs[n], output_offsets[n]);
    }
    const float* scales = atlas_input_at(linears->down_scales, linears->down_scales_offset);
    const uint64_t columns = 512u;
    const int32_t glu = ATLAS_HIP_FLOW(rounded_glu_rows, dim3(atlas_q4_grid(columns, atlas_q4_threads), used),
                                       dim3(atlas_q4_threads), 0, nullptr, table, columns, bf16_rounding);
    if (glu != 0) return glu;
    const uint64_t blocks = (rows + 31u) / 32u;
    const dim3 grid(static_cast<uint32_t>(blocks < atlas_max_grid ? blocks : atlas_max_grid));
    if (used == 2u) {
        return ATLAS_HIP_FLOW((lane_linear_rounded_rows<2u>), grid, dim3(kLaneBlock<32u>), 0, nullptr, table, w, scales,
                              rows, bf16_rounding);
    }
    if (used <= 4u) {
        return ATLAS_HIP_FLOW((lane_linear_rounded_rows<4u>), grid, dim3(kLaneBlock<32u>), 0, nullptr, table, w, scales,
                              rows, bf16_rounding);
    }
    return ATLAS_HIP_FLOW((lane_linear_rounded_rows<8u>), grid, dim3(kLaneBlock<32u>), 0, nullptr, table, w, scales,
                          rows, bf16_rounding);
}
#endif
