// The grouped linear for more than 16 inputs, included by the wide compile of atlas_qwen4_linear_rows.hip: up to
// kChunkRows inputs per launch, so that the small BF16 matrices get enough blocks. Block (g, b) takes the inputs
// 8g..8g + 7 and the 32 weight rows of weight block b on the lane kernel's summation; x is the input group, so the
// blocks that read the same weight rows are dispatched together. The weight loads are plain ones for that reason.
namespace {
constexpr uint32_t kChunkRows = 64u;
// Fewer inputs than this keep the launches of up to kRowsMax.
constexpr uint32_t kChunkMin = 17u;
constexpr uint32_t kChunkSegments = 4u;
constexpr uint32_t kChunkInputs = 8u;       // per block
constexpr uint32_t kChunkWeightRows = 32u;  // per block: one per lane

struct ChunkSegment {
    const unsigned char* weights;
    const float* scales;
    uint64_t rows;
    uint64_t first_block;
};

struct ChunkTable {
    const float* inputs[kChunkRows];
    float* outputs[kChunkSegments][kChunkRows];
    ChunkSegment items[kChunkSegments];
    uint32_t count;
    uint32_t used;
};
// The table goes by value: HIP takes 4 KiB of kernel arguments.
static_assert(sizeof(FlowGate) + sizeof(ChunkTable) + sizeof(uint64_t) + sizeof(uint32_t) <= 4096u,
              "chunk_linear_group_rows arguments exceed the kernel argument limit");

template <uint32_t Dtype, uint32_t CH>
__global__ __launch_bounds__(kLaneBlock<32u>) void chunk_linear_group_rows(FlowGate gate, ChunkTable table,
                                                                         uint64_t columns, uint32_t bf16) {
    atlas_flow_wait(gate);
    uint32_t index = 0u;
    for (uint32_t i = 1u; i < table.count; ++i) {
        if (blockIdx.y >= table.items[i].first_block) index = i;
    }
    const ChunkSegment& segment = table.items[index];
    const uint32_t base = blockIdx.x * kChunkInputs;
    const uint32_t left = table.used - base;
    lane_rows_from<Dtype, kChunkInputs, 32u, 2u, CH, false>(
        table.inputs + base, left < kChunkInputs ? left : kChunkInputs, segment.rows,
        (blockIdx.y - segment.first_block) * static_cast<uint64_t>(kChunkWeightRows),
        static_cast<uint64_t>(gridDim.y) * kChunkWeightRows,
        [&](uint64_t row) { return segment.weights + row * columns * atlas_q4_element(Dtype); },
        [&](uint32_t n, uint64_t row, float sum) {
            table.outputs[index][base + n][row] =
                atlas_q4_round(atlas_q4_scaled<Dtype>(sum, segment.scales, row), bf16);
        });
    atlas_flow_done(gate);
}

// Takes the first min(`left`, kChunkRows) of the `left` remaining inputs on `chunk_linear_group_rows` and returns
// their number, with the validation or launch status in `status`. Returns 0 when it does not serve this call, which
// then goes to `linear_group_rows_batch`.
uint32_t launch_linear_group_chunk(const AtlasHipLinearSegmentV1* segments, uint32_t count, const void* const* inputs,
                                   const uint64_t* input_offsets, uint32_t left, uint64_t columns, uint32_t dtype,
                                   uint32_t bf16_rounding, uint32_t parallel, int32_t& status) {
    const uint32_t used = left < kChunkRows ? left : kChunkRows;
    // Int8 rows are summed in the parallel order whatever `parallel` says.
    const bool ordered = dtype == 3u || (dtype == 2u && parallel == 1u);
    if (used < kChunkMin || !ordered || parallel > 1u || bf16_rounding > 1u || (columns != 2048u && columns != 4096u) ||
        count == 0u || count > kChunkSegments) {
        return 0u;
    }
    status = atlas_q4_invalid();
    const uint64_t element = atlas_q4_element(dtype);
    ChunkTable table = {};
    table.count = count;
    table.used = used;
    for (uint32_t n = 0; n < used; ++n) {
        if (!atlas_q4_valid_span(inputs[n], input_offsets[n], columns, 4u)) return used;
        table.inputs[n] = atlas_input_at(inputs[n], input_offsets[n]);
    }
    uint64_t blocks = 0u;
    for (uint32_t i = 0; i < count; ++i) {
        const AtlasHipLinearSegmentV1& s = segments[i];
        if (s.rows == 0u || s.rows > UINT64_MAX / columns ||
            !atlas_q4_valid_span(s.weights, s.weights_offset, s.rows * columns, element) ||
            !atlas_q4_valid_scales(dtype, s.scales, s.scales_offset, s.rows)) {
            return used;
        }
        const unsigned char* w = atlas_bytes_at(s.weights, s.weights_offset);
        if (!atlas_q4_vector_rows(w, columns, element)) return 0u;
        table.items[i] = {w, dtype == 3u ? atlas_input_at(s.scales, s.scales_offset) : nullptr, s.rows, blocks};
        for (uint32_t n = 0; n < used; ++n) {
            const AtlasHipLinearSegmentV1& o = segments[n * count + i];
            if (o.weights != s.weights || o.weights_offset != s.weights_offset || o.rows != s.rows ||
                o.scales != s.scales || o.scales_offset != s.scales_offset ||
                !atlas_q4_valid_span(o.output, o.output_offset, s.rows, 4u)) {
                return used;
            }
            table.outputs[i][n] = atlas_output_at(o.output, o.output_offset);
        }
        blocks += atlas_ceil_div(s.rows, kChunkWeightRows);
    }
    if (blocks > atlas_max_grid) return 0u;
    const dim3 grid(static_cast<uint32_t>(atlas_ceil_div(used, kChunkInputs)), static_cast<uint32_t>(blocks));
    if (dtype == 3u) {
        status = columns == 2048u
                     ? ATLAS_HIP_FLOW((chunk_linear_group_rows<3u, 4u>), grid, dim3(kLaneBlock<32u>), 0, nullptr,
                                      table, columns, bf16_rounding)
                     : ATLAS_HIP_FLOW((chunk_linear_group_rows<3u, 8u>), grid, dim3(kLaneBlock<32u>), 0, nullptr,
                                      table, columns, bf16_rounding);
    } else {
        status = columns == 2048u
                     ? ATLAS_HIP_FLOW((chunk_linear_group_rows<2u, 4u>), grid, dim3(kLaneBlock<32u>), 0, nullptr,
                                      table, columns, bf16_rounding)
                     : ATLAS_HIP_FLOW((chunk_linear_group_rows<2u, 8u>), grid, dim3(kLaneBlock<32u>), 0, nullptr,
                                      table, columns, bf16_rounding);
    }
    return used;
}
}  // namespace
