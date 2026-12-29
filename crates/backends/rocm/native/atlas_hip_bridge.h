#ifndef ATLAS_HIP_BRIDGE_H
#define ATLAS_HIP_BRIDGE_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

int32_t atlas_hip_expert_pointwise_v1(uint32_t kind,const void* input,uint64_t input_offset,const void* right,uint64_t right_offset,uint64_t features,float scalar,void* output,uint64_t output_offset);
int32_t atlas_hip_expert_gated_product_v1(const void* gate,uint64_t gate_offset,const void* up,uint64_t up_offset,uint64_t features,float limit,uint32_t has_scale,float scale,void* output,uint64_t output_offset);
int32_t atlas_hip_packed_f4_v1(const void* input,uint64_t input_offset,const void* weights,uint64_t weight_offset,const void* scales,uint64_t scale_offset,uint64_t columns,uint64_t rows,void* output,uint64_t output_offset);
/* FP8 E4M3 weights [rows, columns] with one UE8M0 scale per square block of `block_edge` (32 or 128); F32 in/out.
 * Checked by safe Rust. */
int32_t atlas_hip_block_scaled_fp8_linear_v1(const void* input,uint64_t input_offset,const void* weights,uint64_t weight_offset,const void* scales,uint64_t scale_offset,uint64_t block_edge,uint64_t columns,uint64_t rows,void* output,uint64_t output_offset);

/* QAT activation numerics. F32 spans checked by safe Rust and re-checked here.
 * `activation_quant` writes `elements` decoded E4M3 values followed by
 * `elements / block` F32 scales; `kv_fake_quant` and `bf16_round` work in place. */
int32_t atlas_hip_activation_quant_v1(const void* input,uint64_t input_offset,uint64_t elements,uint64_t block,void* output,uint64_t output_offset);
int32_t atlas_hip_kv_fake_quant_v1(void* span,uint64_t offset,uint64_t elements,uint64_t block);
/* FP4 blocks; `scale_kind` 0: power-of-two scale, 1: E4M3 scale. */
int32_t atlas_hip_fp4_fake_quant_v1(void* span,uint64_t offset,uint64_t elements,uint64_t block,uint32_t scale_kind);
int32_t atlas_hip_bf16_round_v1(void* span,uint64_t offset,uint64_t elements);
/* The same FP8 and FP4 products over a quantized activation: `activation_scales` holds one F32 scale
 * per `block_edge` columns (FP8) or per `activation_block` columns (FP4). */
int32_t atlas_hip_block_scaled_fp8_linear_scaled_v1(const void* input,uint64_t input_offset,const void* activation_scales,uint64_t activation_scale_offset,const void* weights,uint64_t weight_offset,const void* scales,uint64_t scale_offset,uint64_t block_edge,uint64_t columns,uint64_t rows,void* output,uint64_t output_offset);
int32_t atlas_hip_packed_f4_scaled_v1(const void* input,uint64_t input_offset,const void* activation_scales,uint64_t activation_scale_offset,uint64_t activation_block,const void* weights,uint64_t weight_offset,const void* scales,uint64_t scale_offset,uint64_t columns,uint64_t rows,void* output,uint64_t output_offset);

/* One FP4 matrix over the `used` rows (at most 64) of `input` that `numbers` lists, output row k from row numbers[k].
 * `activation_scales` is null for an unquantized activation. Bits equal the single-row products. */
int32_t atlas_hip_packed_f4_rows_v1(const void* input,uint64_t input_offset,const void* activation_scales,uint64_t activation_scale_offset,uint64_t activation_block,const void* weights,uint64_t weight_offset,const void* scales,uint64_t scale_offset,uint64_t columns,uint64_t rows,uint64_t input_rows,const uint32_t* numbers,uint32_t used,void* output,uint64_t output_offset);
/* The gated product of `rows` rows (at most 64) with one scale per row. */
int32_t atlas_hip_gated_product_rows_v1(const void* gate,uint64_t gate_offset,const void* up,uint64_t up_offset,uint64_t features,const float* row_scales,uint32_t rows,float limit,void* output,uint64_t output_offset);
/* Row k of `contributions` is copied to sum row targets[k] when bit k of `first` is set, else added to it. The targets
 * (at most 64) are distinct. */
int32_t atlas_hip_accumulate_rows_v1(const void* contributions,uint64_t contribution_offset,uint64_t features,const uint32_t* targets,uint64_t first,uint32_t rows,void* sums,uint64_t sum_offset,uint64_t sum_rows);

/* mHC data-plane kernels. F32 only; every span, offset, geometry product and
 * epsilon is checked by safe Rust and re-checked here. Coefficients are
 * `pre[streams]`, `post[streams]`, then row-major `comb[j][k]`. */
int32_t atlas_hip_hyper_connection_coefficients_v1(const void* streams,uint64_t streams_offset,const void* hc_fn,uint64_t fn_offset,const void* base,uint64_t base_offset,const void* scale,uint64_t scale_offset,uint64_t stream_count,uint64_t hidden,uint32_t iterations,float norm_eps,float hc_eps,void* coefficients,uint64_t coefficient_offset);
int32_t atlas_hip_hyper_connection_mix_v1(const void* streams,uint64_t streams_offset,const void* coefficients,uint64_t coefficient_offset,uint64_t stream_count,uint64_t hidden,void* mixed,uint64_t mixed_offset);
int32_t atlas_hip_hyper_connection_post_v1(const void* sublayer,uint64_t sublayer_offset,const void* residual,uint64_t residual_offset,const void* coefficients,uint64_t coefficient_offset,uint64_t stream_count,uint64_t hidden,void* output,uint64_t output_offset);
int32_t atlas_hip_hyper_connection_head_v1(const void* streams,uint64_t streams_offset,const void* hc_fn,uint64_t fn_offset,const void* base,uint64_t base_offset,const void* scale,uint64_t scale_offset,uint64_t stream_count,uint64_t hidden,float norm_eps,float hc_eps,void* output,uint64_t output_offset);
/* Gated Engram add: `projected` is `[streams + 1, hidden]` F32, one key row per stream and then the value row;
 * the two `[streams, hidden]` weights are BF16 if `bf16_weights`, else F32. */
int32_t atlas_hip_engram_gate_v1(const void* streams,uint64_t streams_offset,const void* projected,uint64_t projected_offset,const void* query,uint64_t query_offset,const void* key,uint64_t key_offset,uint32_t bf16_weights,uint64_t stream_count,uint64_t hidden,float eps,void* output,uint64_t output_offset);

/* Latent-sink attention. F32 activations; every span, offset, geometry product and
 * scalar is checked by safe Rust and re-checked here. `inverse_frequencies` is a host
 * array of `pairs` floats copied by value into the kernel argument during the call.
 * `sink_dtype` is 1 for F32 and 2 for BF16. */
int32_t atlas_hip_unweighted_rms_v1(const void* input,uint64_t input_offset,uint64_t rows,uint64_t features,float epsilon,uint32_t bf16_rounding,void* output,uint64_t output_offset);
int32_t atlas_hip_tail_rotary_v1(const void* input,uint64_t input_offset,uint64_t rows,uint64_t width,uint64_t dims,const float* inverse_frequencies,uint64_t pairs,uint64_t position,uint32_t inverse,void* output,uint64_t output_offset);
int32_t atlas_hip_sink_attention_v1(const void* query,uint64_t query_offset,const void* keys,uint64_t key_offset,const void* sinks,uint64_t sink_offset,uint32_t sink_dtype,uint64_t heads,uint64_t head_dim,uint64_t key_count,float scale,uint32_t bf16_rounding,void* output,uint64_t output_offset);

/* Qwen4 kernels (atlas_qwen4_*.hip). F32 activations; `dtype` is 1 for F32, 2 for BF16 and 3 for int8 stored
 * weights (codes with one F32 scale per row in `scales`, always summed in the parallel order);
 * `bf16_rounding` selects activation rounding. Sums are plain left to right, as in the CPU
 * reference unless `parallel` is 1, which selects the fixed parallel summation order
 * (atlas_qwen4_parallel.h) in this and the two grouped linears below. Every span is re-checked here. */
int32_t atlas_hip_sequential_linear_v1(const void* input, uint64_t input_offset, const void* weights, uint64_t weight_offset, const void* scales, uint64_t scales_offset, uint64_t columns, uint64_t rows, uint32_t dtype, uint32_t bf16_rounding, void* output, uint64_t output_offset, uint32_t parallel);
/* 4-bit expert product (E2M1 codes, E4M3 block scales over 16 columns, one F32 tensor scale); the
 * definition is documented in atlas_qwen4_e2m1.hip. `columns` is a multiple of 16. */
typedef struct AtlasHipLinearSegmentV1 {
    const void* weights;
    uint64_t weights_offset;
    uint64_t rows;
    void* output;
    uint64_t output_offset;
    const void* scales;
    uint64_t scales_offset;
} AtlasHipLinearSegmentV1;
int32_t atlas_hip_sequential_linear_group_v1(const void* input, uint64_t input_offset, const AtlasHipLinearSegmentV1* segments, uint32_t count, uint64_t columns, uint32_t dtype, uint32_t bf16_rounding, uint32_t parallel);
/* The grouped linear for `used` inputs: segments[n * count + i] is segment i for input n, with the same weights
 * and rows for every n. Each output is bit-equal to the single-input call; defined in atlas_qwen4_linear_rows.hip. */
int32_t atlas_hip_sequential_linear_group_rows_v1(const AtlasHipLinearSegmentV1* segments, uint32_t count, const void* const* inputs, const uint64_t* input_offsets, uint32_t used, uint64_t columns, uint32_t dtype, uint32_t bf16_rounding, uint32_t parallel);
/* The fast (inexact) int8 grouped linear over many inputs: activations are rounded per 32-column block to int8;
 * defined in atlas_qwen4_fast_linear.hip. `scratch` is device memory of at least 2375680 bytes, reused by
 * successive calls. Returns -1 without launching for a group it does not serve. */
int32_t atlas_hip_fast_linear_group_rows_v1(const AtlasHipLinearSegmentV1* segments, uint32_t count, const void* const* inputs, const uint64_t* input_offsets, uint32_t used, uint64_t columns, uint32_t dtype, uint32_t bf16_rounding, void* scratch, uint64_t scratch_bytes);
/* The fast (inexact) shared-expert tail (GLU, int8 down product, gated add) over many tokens, with F16 activations;
 * defined in atlas_qwen4_fast_glu.hip. `scratch` is device memory of at least 2107392 bytes, reused by successive
 * calls. Returns -1 without launching for a call it does not serve. */
int32_t atlas_hip_fast_glu_linear_gated_add_rows_v1(const void* const* gates, const uint64_t* gate_offsets, const void* const* ups, const uint64_t* up_offsets, const void* weights, uint64_t weight_offset, const void* scales, uint64_t scales_offset, uint64_t columns, uint64_t rows, uint32_t bf16_rounding, const void* const* bases, const uint64_t* base_offsets, const void* const* logits, const uint64_t* logit_offsets, void* const* outputs, const uint64_t* output_offsets, uint32_t used, void* scratch, uint64_t scratch_bytes);
/* Calls of it launched so far; read by tests to prove the path ran. */
uint64_t atlas_hip_fast_glu_engaged_v1(void);
/* `atlas_hip_sequential_linear_group_v1` that also routes `logits` into `selection` (top_k u32 ids, then top_k f32
 * weights) in the same launch, which must not depend on the group's outputs; defined in atlas_qwen4_linear_routed.hip.
 * Returns -1 without launching when the group has no parallel-order kernel. */
int32_t atlas_hip_linear_group_routed_v1(const void* input, uint64_t input_offset, const AtlasHipLinearSegmentV1* segments, uint32_t count, uint64_t columns, uint32_t dtype, uint32_t bf16_rounding, uint32_t parallel, const void* logits, uint64_t logits_offset, uint32_t candidates, uint32_t top_k, void* selection, uint64_t selection_offset);
/* A grouped linear of two parts of different stored dtypes in one launch, optionally with the routing of
 * `atlas_hip_linear_group_routed_v1` (null `logits` means none; the logits must be an output of part A only).
 * Returns -1 without launching unless both parts run the parallel order with 16-byte rows. */
int32_t atlas_hip_linear_group_mixed_v1(const void* input, uint64_t input_offset, const AtlasHipLinearSegmentV1* segments_a, uint32_t count_a, uint32_t dtype_a, const AtlasHipLinearSegmentV1* segments_b, uint32_t count_b, uint32_t dtype_b, uint64_t columns, uint32_t bf16_rounding, uint32_t parallel, const void* logits, uint64_t logits_offset, uint32_t candidates, uint32_t top_k, void* selection, uint64_t selection_offset);
int32_t atlas_hip_glu_linear_gated_add_v1(const void* gate, uint64_t gate_offset, const void* up, uint64_t up_offset, const void* weights, uint64_t weight_offset, const void* scales, uint64_t scales_offset, uint64_t columns, uint64_t rows, uint32_t dtype, uint32_t bf16_rounding, const void* base, uint64_t base_offset, const void* logit, uint64_t logit_offset, void* output, uint64_t output_offset, void* scratch, uint64_t scratch_bytes, uint32_t parallel);
int32_t atlas_hip_block_scaled_e2m1_linear_v1(const void* input, uint64_t input_offset, const void* codes, uint64_t codes_offset, const void* scales, uint64_t scales_offset, const void* tensor_scale, uint64_t tensor_scale_offset, uint64_t columns, uint64_t rows, uint32_t bf16_rounding, void* output, uint64_t output_offset);
/* Routed experts of one token in two launches: per expert gate-up and activation, then down and the
 * weighted accumulation in expert order; the definition is documented in atlas_qwen4_experts.hip. Each
 * matrix is its E2M1 code, E4M3 scale and F32 tensor scale span, each a base pointer plus byte offset.
 * `hidden` and `intermediate` are multiples of 16, 1 to 16 experts, `activation` holds
 * expert_count * intermediate F32. */
typedef struct AtlasHipPackedMatrixV1 {
    const void* codes;
    uint64_t codes_offset;
    const void* scales;
    uint64_t scales_offset;
    const void* tensor_scale;
    uint64_t tensor_scale_offset;
} AtlasHipPackedMatrixV1;
typedef struct AtlasHipPackedExpertV1 {
    AtlasHipPackedMatrixV1 gate_up;
    AtlasHipPackedMatrixV1 down;
} AtlasHipPackedExpertV1;
int32_t atlas_hip_packed_routed_experts_v1(const void* input, uint64_t input_offset, const AtlasHipPackedExpertV1* experts, const float* weights, uint32_t expert_count, uint64_t hidden, uint64_t intermediate, uint32_t bf16_rounding, void* activation, uint64_t activation_offset, void* output, uint64_t output_offset);
int32_t atlas_hip_packed_routed_experts_rows_v1(const void* const* inputs, const uint64_t* input_offsets, const AtlasHipPackedExpertV1* experts, const float* weights, const uint32_t* counts, uint32_t rows, uint64_t hidden, uint64_t intermediate, uint32_t bf16_rounding, void* const* activations, const uint64_t* activation_offsets, void* const* outputs, const uint64_t* output_offsets);
int32_t atlas_hip_qwen4_expert_table_v1(const AtlasHipPackedExpertV1* experts, uint32_t count, uint64_t hidden, uint64_t intermediate, uint32_t top_k, void* table, uint64_t table_offset, uint64_t table_bytes, uint32_t* flags);
/* Calls of the entry below that ran the large kernels. */
uint64_t atlas_hip_qwen4_large_experts_engaged_v1(void);
uint64_t atlas_hip_qwen4_fast_experts_engaged_v1(void);
int32_t atlas_hip_qwen4_routed_experts_rows_v1(const void* logits, uint64_t logits_offset, uint32_t candidates, uint32_t top_k, const void* table, uint64_t table_offset, uint32_t flags, void* selection, uint64_t selection_offset, const void* const* inputs, const uint64_t* input_offsets, uint32_t rows, uint64_t hidden, uint64_t intermediate, uint32_t bf16_rounding, void* const* activations, const uint64_t* activation_offsets, void* const* outputs, const uint64_t* output_offsets, void* scratch, uint64_t scratch_offset, uint64_t scratch_bytes, uint32_t fast);
/* The operands of `atlas_hip_qwen4_routed_experts_rows_v1` but its large scratch, field for argument. */
typedef struct AtlasHipRoutedRowsV1 {
    const void* logits;
    uint64_t logits_offset;
    const void* table;
    uint64_t table_offset;
    void* selection;
    uint64_t selection_offset;
    const void* const* inputs;
    const uint64_t* input_offsets;
    void* const* activations;
    const uint64_t* activation_offsets;
    void* const* outputs;
    const uint64_t* output_offsets;
    uint64_t hidden;
    uint64_t intermediate;
    uint32_t candidates;
    uint32_t top_k;
    uint32_t flags;
    uint32_t rows;
    uint32_t bf16_rounding;
} AtlasHipRoutedRowsV1;
/* The linears around the routed experts of `rows` tokens. `router` has one segment per token, whose outputs are the
 * consecutive logits rows; `gate_up` two per token (the shared expert's gate, then up, `shared_width` wide); `logit`
 * one per token (one feature). `down` is the shared expert's int8 down matrix with its row scales. */
typedef struct AtlasHipMoeLinearsV1 {
    const AtlasHipLinearSegmentV1* router;
    const AtlasHipLinearSegmentV1* gate_up;
    const AtlasHipLinearSegmentV1* logit;
    const void* down;
    uint64_t down_offset;
    const void* down_scales;
    uint64_t down_scales_offset;
    void* scratch;
    uint64_t scratch_bytes;
    uint64_t shared_width;
    uint32_t router_dtype;
    uint32_t gate_up_dtype;
    uint32_t logit_dtype;
    uint32_t parallel;
} AtlasHipMoeLinearsV1;
/* The shared expert's GLU and rounded down products (without the gated add) into `outputs`, for 2 to 8 tokens, 512
 * columns and 16-byte-aligned int8 rows; defined in atlas_qwen4_linear_rows.hip. */
int32_t atlas_hip_qwen4_shared_down_rows_v1(const AtlasHipMoeLinearsV1* linears, uint32_t used, uint64_t rows, uint32_t bf16_rounding, void* const* outputs, const uint64_t* output_offsets);
/* A whole sparse-MoE step for 2 to 8 tokens: router, routed experts, shared expert and its gated add into `outputs`,
 * bit-equal to the separate calls, with the shared expert overlapping the routing and the experts' gate-up. No
 * writable span may overlap any other span. Returns -1 without launching when the geometry has no such path;
 * defined in atlas_qwen4_route.hip. */
int32_t atlas_hip_qwen4_moe_rows_v1(const AtlasHipRoutedRowsV1* routed, const AtlasHipMoeLinearsV1* linears);
/* Merged MoE steps launched so far; read by tests to prove the path ran. */
uint64_t atlas_hip_qwen4_moe_rows_engaged_v1(void);
int32_t atlas_hip_packed_routed_experts_device_v1(const void* input, uint64_t input_offset, const void* logits, uint64_t logits_offset, uint32_t candidates, uint32_t top_k, const void* table, uint64_t table_offset, uint32_t flags, uint64_t hidden, uint64_t intermediate, uint32_t bf16_rounding, void* activation, uint64_t activation_offset, void* selection, uint64_t selection_offset, void* output, uint64_t output_offset, uint32_t selected);
int32_t atlas_hip_low_rank_hyper_combine_rows_v1(const void* const* streams_data, const uint64_t* streams_offsets, const void* const* blocks, const uint64_t* block_offsets, const void* const* injects, const uint64_t* inject_offsets, uint32_t rows, uint64_t streams, uint64_t hidden, uint32_t bf16_rounding, void* const* outputs, const uint64_t* output_offsets);
int32_t atlas_hip_glu_linear_gated_add_rows_v1(const void* const* gates, const uint64_t* gate_offsets, const void* const* ups, const uint64_t* up_offsets, const void* weights, uint64_t weight_offset, const void* scales, uint64_t scales_offset, uint64_t columns, uint64_t rows, uint32_t dtype, uint32_t bf16_rounding, const void* const* bases, const uint64_t* base_offsets, const void* const* logits, const uint64_t* logit_offsets, void* const* outputs, const uint64_t* output_offsets, uint32_t used, void* scratch, uint64_t scratch_bytes, uint32_t parallel);
int32_t atlas_hip_rounded_glu_v1(const void* gate, uint64_t gate_offset, const void* up, uint64_t up_offset, uint64_t features, uint32_t bf16_rounding, void* output, uint64_t output_offset);
int32_t atlas_hip_rounded_add_v1(const void* left, uint64_t left_offset, const void* right, uint64_t right_offset, uint64_t features, uint32_t bf16_rounding, void* output, uint64_t output_offset);
int32_t atlas_hip_rounded_weighted_accumulate_v1(const void* contribution, uint64_t contribution_offset, float weight, uint64_t features, uint32_t bf16_rounding, void* accumulator, uint64_t accumulator_offset);
int32_t atlas_hip_rounded_gated_add_v1(const void* base, uint64_t base_offset, const void* gated, uint64_t gated_offset, const void* logit, uint64_t logit_offset, uint64_t features, uint32_t bf16_rounding, void* output, uint64_t output_offset);
int32_t atlas_hip_low_rank_hyper_mix_v1(const void* streams_data, uint64_t streams_offset, const void* norm, uint64_t norm_offset, const void* down, uint64_t down_offset, const void* up, uint64_t up_offset, const void* down_scales, uint64_t down_scales_offset, const void* up_scales, uint64_t up_scales_offset, const void* inject_weights, uint64_t inject_weights_offset, void* inject_output, uint64_t inject_output_offset, uint64_t streams, uint64_t hidden, uint64_t rank, float epsilon, uint32_t dtype, uint32_t bf16_rounding, void* scratch, uint64_t scratch_bytes, void* mixed, uint64_t mixed_offset, uint32_t parallel);
int32_t atlas_hip_low_rank_hyper_mix_rows_v1(const void* const* streams_data, const uint64_t* streams_offsets, const void* norm, uint64_t norm_offset, const void* down, uint64_t down_offset, const void* up, uint64_t up_offset, const void* down_scales, uint64_t down_scales_offset, const void* up_scales, uint64_t up_scales_offset, const void* inject_weights, uint64_t inject_weights_offset, void* const* inject_outputs, const uint64_t* inject_output_offsets, void* const* mixed, const uint64_t* mixed_offsets, uint32_t used, uint64_t streams, uint64_t hidden, uint64_t rank, float epsilon, uint32_t dtype, uint32_t bf16_rounding, void* scratch, uint64_t scratch_bytes, uint32_t parallel);
/* `atlas_hip_low_rank_hyper_mix_rows_v1` with fast (inexact) int8 down and up sums, up to 512 bundles per launch;
 * defined in atlas_qwen4_fast_mix.inc. `scratch` is device memory of at least 22032384 bytes, reused by successive
 * calls. Returns -1 without launching for a mix it does not serve. */
int32_t atlas_hip_fast_low_rank_hyper_mix_rows_v1(const void* const* streams_data, const uint64_t* streams_offsets, const void* norm, uint64_t norm_offset, const void* down, uint64_t down_offset, const void* up, uint64_t up_offset, const void* down_scales, uint64_t down_scales_offset, const void* up_scales, uint64_t up_scales_offset, const void* inject_weights, uint64_t inject_weights_offset, void* const* inject_outputs, const uint64_t* inject_output_offsets, void* const* mixed, const uint64_t* mixed_offsets, uint32_t used, uint64_t streams, uint64_t hidden, uint64_t rank, float epsilon, uint32_t dtype, uint32_t bf16_rounding, void* scratch, uint64_t scratch_bytes);
int32_t atlas_hip_low_rank_hyper_combine_v1(const void* streams_data, uint64_t streams_offset, const void* block, uint64_t block_offset, const void* inject, uint64_t inject_offset, uint64_t streams, uint64_t hidden, uint32_t bf16_rounding, void* output, uint64_t output_offset);
int32_t atlas_hip_gated_delta_net_v1(const void* qkv, uint64_t qkv_offset, const void* z, uint64_t z_offset, const void* beta, uint64_t beta_offset, const void* alpha, uint64_t alpha_offset, const void* conv, uint64_t conv_offset, const void* a_log, uint64_t a_log_offset, const void* dt_bias, uint64_t dt_bias_offset, const void* norm, uint64_t norm_offset, uint64_t key_heads, uint64_t value_heads, uint64_t key_dim, uint64_t value_dim, uint64_t kernel, float l2_epsilon, float norm_epsilon, float query_scale, uint32_t dtype, uint32_t bf16_rounding, void* conv_state, uint64_t conv_state_offset, void* recurrent, uint64_t recurrent_offset, void* output, uint64_t output_offset, uint32_t fused);
int32_t atlas_hip_gated_delta_net_rows_v1(const void* const* qkv, const uint64_t* qkv_offsets, const void* const* z, const uint64_t* z_offsets, const void* const* beta, const uint64_t* beta_offsets, const void* const* alpha, const uint64_t* alpha_offsets, const void* conv, uint64_t conv_offset, const void* a_log, uint64_t a_log_offset, const void* dt_bias, uint64_t dt_bias_offset, const void* norm, uint64_t norm_offset, uint64_t key_heads, uint64_t value_heads, uint64_t key_dim, uint64_t value_dim, uint64_t kernel, float l2_epsilon, float norm_epsilon, float query_scale, uint32_t dtype, uint32_t bf16_rounding, void* conv_state, uint64_t conv_state_offset, void* recurrent, uint64_t recurrent_offset, void* const* outputs, const uint64_t* output_offsets, uint32_t used, uint32_t fused);
int32_t atlas_hip_gated_delta_net_rows_snap_v1(const void* const* qkv, const uint64_t* qkv_offsets, const void* const* z, const uint64_t* z_offsets, const void* const* beta, const uint64_t* beta_offsets, const void* const* alpha, const uint64_t* alpha_offsets, const void* conv, uint64_t conv_offset, const void* a_log, uint64_t a_log_offset, const void* dt_bias, uint64_t dt_bias_offset, const void* norm, uint64_t norm_offset, uint64_t key_heads, uint64_t value_heads, uint64_t key_dim, uint64_t value_dim, uint64_t kernel, float l2_epsilon, float norm_epsilon, float query_scale, uint32_t dtype, uint32_t bf16_rounding, void* conv_state, uint64_t conv_state_offset, void* recurrent, uint64_t recurrent_offset, void* const* outputs, const uint64_t* output_offsets, void* const* snap_convs, const uint64_t* snap_conv_offsets, void* const* snap_recurrents, const uint64_t* snap_recurrent_offsets, uint32_t used, uint32_t fused);
int32_t atlas_hip_grouped_attention_v1(const void* gated_query, uint64_t gated_query_offset, const void* key, uint64_t key_offset, const void* value, uint64_t value_offset, const void* norm_query, uint64_t norm_query_offset, const void* norm_key, uint64_t norm_key_offset, uint64_t heads, uint64_t kv_heads, uint64_t head_dim, uint64_t rotary_dim, float epsilon, float rope_base, float scale, uint64_t position, uint64_t max_context, uint32_t dtype, uint32_t bf16_rounding, void* keys, uint64_t keys_offset, void* values, uint64_t values_offset, void* output, uint64_t output_offset);
int32_t atlas_hip_grouped_attention_selected_v1(const void* gated_query, uint64_t gated_query_offset, const void* key, uint64_t key_offset, const void* value, uint64_t value_offset, const void* norm_query, uint64_t norm_query_offset, const void* norm_key, uint64_t norm_key_offset, uint64_t heads, uint64_t kv_heads, uint64_t head_dim, uint64_t rotary_dim, float epsilon, float rope_base, float scale, uint64_t position, uint64_t max_context, uint32_t dtype, uint32_t bf16_rounding, const void* groups, uint64_t groups_offset, uint64_t count, uint64_t ratio, uint64_t tail_start, void* keys, uint64_t keys_offset, void* values, uint64_t values_offset, void* output, uint64_t output_offset);
int32_t atlas_hip_qwen4_indexer_append_v1(const void* key, uint64_t key_offset, const void* norm, uint64_t norm_offset, uint64_t head_dim, uint64_t ratio, uint64_t rotary_dim, float epsilon, float rope_base, uint64_t groups, uint64_t position, uint32_t dtype, uint32_t bf16_rounding, void* tail, uint64_t tail_offset, void* pooled, uint64_t pooled_offset);
int32_t atlas_hip_qwen4_indexer_score_v1(const void* query, uint64_t query_offset, const void* norm, uint64_t norm_offset, uint64_t heads, uint64_t head_dim, uint64_t ratio, uint64_t rotary_dim, float epsilon, float rope_base, uint64_t groups, uint64_t position, uint32_t dtype, uint32_t bf16_rounding, const void* pooled, uint64_t pooled_offset, void* scores, uint64_t scores_offset);
int32_t atlas_hip_qwen4_indexer_select_v1(const void* scores, uint64_t scores_offset, uint64_t groups, uint64_t count, void* chosen, uint64_t chosen_offset);
int32_t atlas_hip_ngram_embedding_v1(const void* streams_data, uint64_t streams_data_offset, const void* rows, uint64_t rows_offset, const void* key, uint64_t key_offset, const void* value, uint64_t value_offset, const void* key_scales, uint64_t key_scales_offset, const void* value_scales, uint64_t value_scales_offset, const void* norm_key, uint64_t norm_key_offset, const void* norm_query, uint64_t norm_query_offset, const void* norm_conv, uint64_t norm_conv_offset, const void* conv, uint64_t conv_offset, uint64_t streams, uint64_t hidden, uint64_t embed_dim, uint64_t kernel, uint64_t dilation, float epsilon, float gate_scale, uint32_t dtype, uint32_t bf16_rounding, void* history, uint64_t history_offset, void* scratch, uint64_t scratch_bytes, void* output, uint64_t output_offset);

#define ATLAS_HIP_DEVICE_INFO_ABI_V1 1u
#define ATLAS_HIP_TEXT_CAPACITY 256u
#define ATLAS_HIP_PCI_ADDRESS_CAPACITY 32u

typedef struct AtlasHipDeviceInfoV1 {
    uint32_t abi_version;
    uint32_t struct_size;
    uint32_t ordinal;
    uint8_t integrated;
    uint8_t reserved[3];
    uint64_t total_memory;
    char name[ATLAS_HIP_TEXT_CAPACITY];
    char architecture[ATLAS_HIP_TEXT_CAPACITY];
    /* "domain:bus:device.function" as hipDeviceGetPCIBusId writes it; empty when unknown. */
    char pci_address[ATLAS_HIP_PCI_ADDRESS_CAPACITY];
} AtlasHipDeviceInfoV1;

int32_t atlas_hip_device_count_v1(uint32_t* count);
int32_t atlas_hip_device_info_v1(uint32_t ordinal, AtlasHipDeviceInfoV1* output);
int32_t atlas_hip_error_details_v1(int32_t status, char* name, uint32_t name_capacity,
                                   char* message, uint32_t message_capacity);

/* Device-memory ownership.
 *
 * These entry points validate pointers and width conversions only. They cannot
 * know an allocation's length, so the caller is responsible for proving that
 * every requested span lies inside the allocation it names. */
int32_t atlas_hip_set_device_v1(uint32_t ordinal);
int32_t atlas_hip_allocate_v1(uint64_t byte_len, void** out_pointer);
int32_t atlas_hip_copy_h2d_v1(void* destination, uint64_t destination_offset,
                              const void* source, uint64_t byte_len);
/* Upload on a stream of its own (one per device), beside whatever runs on stream 0. The caller
 * guarantees that no launched, unfinished work uses the destination. Returns when the source is no
 * longer read. A later launch may use the bytes only after `atlas_hip_order_copies_v1` succeeded;
 * it makes stream 0 wait for the copies made before on the current device. */
int32_t atlas_hip_copy_h2d_idle_v1(void* destination, uint64_t destination_offset,
                                   const void* source, uint64_t byte_len);
int32_t atlas_hip_order_copies_v1(void);
int32_t atlas_hip_synchronize_v1(void);
int32_t atlas_hip_release_v1(void* pointer);
int32_t atlas_hip_copy_d2h_v1(void* destination, const void* source, uint64_t source_offset,
                              uint64_t byte_len);

/* Asynchronous readback. `host_*` is pinned host memory; the copy and the event record are
 * enqueued on stream 0 and return without waiting. The caller owns every pointer and must
 * keep the pinned buffer alive until the event has been synchronized. */
int32_t atlas_hip_host_allocate_v1(uint64_t byte_len, void** out_pointer);
int32_t atlas_hip_host_release_v1(void* pointer);
/*
 * Rows in pinned host memory that kernels address. Allocation asks for
 * non-coherent memory, verifies with HSA that it is coarse grained and not fine
 * grained, zero-fills it and reports HSA's global flags; it is freed with
 * atlas_hip_host_release_v1. Both copies synchronize the device first.
 */
int32_t atlas_hip_host_rows_allocate_v1(uint64_t byte_len, void** out_pointer, uint32_t* out_global_flags);
int32_t atlas_hip_host_rows_copy_in_v1(void* destination, uint64_t destination_offset, const void* source,
                                       uint64_t byte_len);
int32_t atlas_hip_host_rows_copy_out_v1(void* destination, const void* source, uint64_t source_offset,
                                        uint64_t byte_len);
int32_t atlas_hip_event_create_v1(void** out_event);
int32_t atlas_hip_event_destroy_v1(void* event);
int32_t atlas_hip_copy_d2h_async_v1(void* destination, const void* source, uint64_t source_offset,
                                    uint64_t byte_len);
int32_t atlas_hip_event_record_v1(void* event);
int32_t atlas_hip_event_synchronize_v1(void* event);

/* Focused embedding execution. All spans and device identity are validated by
 * the safe Rust caller before this narrow ABI is entered. dtype is 1 for F32,
 * 2 for BF16 and 3 for Q8Block32 (see the wide linear below). The rows entry takes 1 and 2 only. */
int32_t atlas_hip_embedding_to_f32_rows_v1(const void* rows, uint64_t rows_offset, uint64_t hidden_size,
                                           uint32_t dtype, uint32_t copies, void* const* outputs,
                                           const uint64_t* output_offsets, uint32_t count);

int32_t atlas_hip_embedding_to_f32_v1(const void* weights, uint64_t weights_offset,
                                      uint64_t vocabulary, uint64_t hidden_size,
                                      uint32_t dtype, uint64_t token, void* output,
                                      uint64_t output_offset);

/* Checked by the safe Rust caller: F32 input/output and row-major F32/BF16
 * weights; dtype 1 = F32, 2 = BF16. No model or checkpoint semantics. */
int32_t atlas_hip_linear_to_f32_v1(const void* input, uint64_t input_offset,
    const void* weights, uint64_t weight_offset, uint64_t columns, uint64_t rows,
    uint32_t dtype, void* output, uint64_t output_offset);
/* The same product with two extensions. dtype 3 = Q8Block32: a row is its int8 codes followed by
 * one F16 scale per 32 codes, and a weight is the exact F32 product of the two. A non-null
 * `activation_scales` holds one F32 per `activation_block` columns, 32 or 128, that multiplies the
 * partial sum of that block. */
int32_t atlas_hip_wide_linear_to_f32_v1(const void* input, uint64_t input_offset,
    const void* activation_scales, uint64_t activation_scales_offset, uint64_t activation_block,
    const void* weights, uint64_t weight_offset, uint64_t columns, uint64_t rows,
    uint32_t dtype, void* output, uint64_t output_offset);

/* Numerical spans, alignment, dtype and device are checked by safe Rust.
 * No ownership transfers across these entry points. */
int32_t atlas_hip_rms_v1(const void* input, uint64_t input_offset, const void* weights,
    uint64_t weight_offset, uint64_t features, uint32_t dtype, float epsilon,
    void* output, uint64_t output_offset);
int32_t atlas_hip_rotary_v1(const void* input, uint64_t input_offset, uint64_t heads,
    uint64_t width, uint64_t rotary, float base, uint64_t position,
    void* output, uint64_t output_offset);
int32_t atlas_hip_attention_prefix_v1(const void* query, uint64_t query_offset,
    const void* key, uint64_t key_offset, const void* value, uint64_t value_offset,
    uint64_t heads, uint64_t width, void* output, uint64_t output_offset);
/* Attention of one query row over `key_count` cached key rows and value rows of
 * `heads * head_dim` F32 values; spans are checked by safe Rust. */
int32_t atlas_hip_prefix_attention_v1(const void* query, uint64_t query_offset,
    const void* keys, uint64_t key_offset, const void* values, uint64_t value_offset,
    uint64_t heads, uint64_t head_dim, uint64_t key_count, void* output, uint64_t output_offset);
/* Pools `ratio` rows of `width` F32 values with F32 scores and a position bias that is
 * F32 (`bias_bf16` 0), BF16 (1) or absent (null) into one F32 row of `width`; spans are checked by safe Rust. */
int32_t atlas_hip_compressor_pool_v1(const void* values, uint64_t value_offset,
    const void* scores, uint64_t score_offset, const void* bias, uint64_t bias_offset,
    uint32_t bias_bf16, uint64_t ratio, uint64_t width, void* output, uint64_t output_offset);
/* Overlapped (coefficient 2) pooling of `ratio` rows of `2 * head_dim` into one F32 row of `head_dim`.
 * The previous group's pointers are null for group 0. Spans are checked by safe Rust. */
int32_t atlas_hip_overlapped_compressor_pool_v1(const void* previous_values, uint64_t previous_value_offset,
    const void* previous_scores, uint64_t previous_score_offset, const void* values, uint64_t value_offset,
    const void* scores, uint64_t score_offset, const void* bias, uint64_t bias_offset, uint32_t bias_bf16,
    uint64_t ratio, uint64_t head_dim, void* output, uint64_t output_offset);
/* In-place Hadamard rotation (`scale` is row_len^-0.5) of `rows` rows of `row_len` F32, then FP4 fake
 * quantization when `qat` is 1. `row_len` is a power of two of at most 1024. */
int32_t atlas_hip_hadamard_fp4_v1(void* span, uint64_t offset, uint64_t rows, uint64_t row_len,
    float scale, uint32_t qat);
/* Scores `row_count` index rows of `head_dim` F32 against `heads` query heads; `qat` selects BF16 rounding. */
int32_t atlas_hip_indexer_score_v1(const void* query, uint64_t query_offset, const void* weights,
    uint64_t weight_offset, const void* rows, uint64_t rows_offset, uint64_t heads, uint64_t head_dim,
    uint64_t row_count, uint32_t qat, void* output, uint64_t output_offset);
/* Bit-copies source row `indices[i]` into destination row `i`, `count` (at most 512) rows of `row_bytes`.
 * Every index is re-checked against `source_rows` before launch. */
int32_t atlas_hip_row_gather_v1(const void* source, uint64_t source_offset, uint64_t source_rows,
    const uint32_t* indices, uint64_t count, uint64_t row_bytes, void* destination, uint64_t destination_offset);
/* Per row of `vocabulary` F32 logits (below 2^31 - 1) and per `part` consecutive values of it (the last may be
 * shorter), writes three u32 at `output`: a non-finite flag, the index in the row (the lowest NaN or infinity, else
 * the lowest maximum) and that value's bits. */
int32_t atlas_hip_argmax_rows_v2(const void* logits, uint64_t logits_offset, uint64_t vocabulary,
    uint64_t part, uint64_t rows, void* output, uint64_t output_offset);
/* Per row of `vocabulary` F32 logits (at most 2^32 - 2), writes four u32 at `output`: the argmax words (flag,
 * index, bits) and the F32 bits of the top value's softmax probability, zero when flagged. `work` is a
 * 16-byte aligned device workspace of `work_bytes` (at least rows * ceil(vocabulary / 2048) * 24), distinct
 * from the logits and the output; at most 65535 rows. */
int32_t atlas_hip_top1_rows_v2(const void* logits, uint64_t logits_offset, uint64_t vocabulary,
    uint64_t rows, void* output, uint64_t output_offset, void* work, uint64_t work_bytes);
int32_t atlas_hip_device_copy_v1(const void* source, uint64_t source_offset,
    void* destination, uint64_t destination_offset, uint64_t byte_len);
int32_t atlas_hip_residual_v1(const void* left, uint64_t left_offset,
    const void* right, uint64_t right_offset, uint64_t features,
    void* output, uint64_t output_offset);

/* Sets the profile mode (0 off, 1 host-side call time, 2 also synchronize after each launch) and clears
 * the accumulated entries. Entry `index` is the label, call count and total nanoseconds since the last
 * mode call; a non-zero status means the index is past the last entry. */
void atlas_hip_profile_mode_v1(int32_t mode);
int32_t atlas_hip_profile_entry_v1(uint32_t index, char* name, uint32_t name_capacity,
    uint64_t* calls, uint64_t* nanoseconds);

#ifdef __cplusplus
}
#endif

#endif
