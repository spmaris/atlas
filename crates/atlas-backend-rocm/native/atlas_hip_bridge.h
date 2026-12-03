#ifndef ATLAS_HIP_BRIDGE_H
#define ATLAS_HIP_BRIDGE_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

int32_t atlas_hip_expert_pointwise_v1(uint32_t kind,const void* input,uint64_t input_offset,const void* right,uint64_t right_offset,uint64_t features,float scalar,void* output,uint64_t output_offset);
int32_t atlas_hip_expert_gated_product_v1(const void* gate,uint64_t gate_offset,const void* up,uint64_t up_offset,uint64_t features,float limit,uint32_t has_scale,float scale,void* output,uint64_t output_offset);
int32_t atlas_hip_packed_f4_v1(const void* input,uint64_t input_offset,const void* weights,uint64_t weight_offset,const void* scales,uint64_t scale_offset,uint64_t columns,uint64_t rows,void* output,uint64_t output_offset);
/* FP8 E4M3 weights [rows, columns] with UE8M0 128x128 block scales; F32 in/out. Checked by safe Rust. */
int32_t atlas_hip_block_scaled_fp8_linear_v1(const void* input,uint64_t input_offset,const void* weights,uint64_t weight_offset,const void* scales,uint64_t scale_offset,uint64_t columns,uint64_t rows,void* output,uint64_t output_offset);

/* QAT activation numerics. F32 spans checked by safe Rust and re-checked here.
 * `activation_quant` writes `elements` decoded E4M3 values followed by
 * `elements / block` F32 scales; `kv_fake_quant` and `bf16_round` work in place. */
int32_t atlas_hip_activation_quant_v1(const void* input,uint64_t input_offset,uint64_t elements,uint64_t block,void* output,uint64_t output_offset);
int32_t atlas_hip_kv_fake_quant_v1(void* span,uint64_t offset,uint64_t elements,uint64_t block);
int32_t atlas_hip_bf16_round_v1(void* span,uint64_t offset,uint64_t elements);
/* The same FP8 and FP4 products over a quantized activation: `activation_scales` holds one F32 scale
 * per 128-column K block (FP8) or per `activation_block` columns (FP4). */
int32_t atlas_hip_block_scaled_fp8_linear_scaled_v1(const void* input,uint64_t input_offset,const void* activation_scales,uint64_t activation_scale_offset,const void* weights,uint64_t weight_offset,const void* scales,uint64_t scale_offset,uint64_t columns,uint64_t rows,void* output,uint64_t output_offset);
int32_t atlas_hip_packed_f4_scaled_v1(const void* input,uint64_t input_offset,const void* activation_scales,uint64_t activation_scale_offset,uint64_t activation_block,const void* weights,uint64_t weight_offset,const void* scales,uint64_t scale_offset,uint64_t columns,uint64_t rows,void* output,uint64_t output_offset);

/* mHC data-plane kernels. F32 only; every span, offset, geometry product and
 * epsilon is checked by safe Rust and re-checked here. Coefficients are
 * `pre[streams]`, `post[streams]`, then row-major `comb[j][k]`. */
int32_t atlas_hip_hyper_connection_coefficients_v1(const void* streams,uint64_t streams_offset,const void* hc_fn,uint64_t fn_offset,const void* base,uint64_t base_offset,const void* scale,uint64_t scale_offset,uint64_t stream_count,uint64_t hidden,uint32_t iterations,float norm_eps,float hc_eps,void* coefficients,uint64_t coefficient_offset);
int32_t atlas_hip_hyper_connection_mix_v1(const void* streams,uint64_t streams_offset,const void* coefficients,uint64_t coefficient_offset,uint64_t stream_count,uint64_t hidden,void* mixed,uint64_t mixed_offset);
int32_t atlas_hip_hyper_connection_post_v1(const void* sublayer,uint64_t sublayer_offset,const void* residual,uint64_t residual_offset,const void* coefficients,uint64_t coefficient_offset,uint64_t stream_count,uint64_t hidden,void* output,uint64_t output_offset);
int32_t atlas_hip_hyper_connection_head_v1(const void* streams,uint64_t streams_offset,const void* hc_fn,uint64_t fn_offset,const void* base,uint64_t base_offset,const void* scale,uint64_t scale_offset,uint64_t stream_count,uint64_t hidden,float norm_eps,float hc_eps,void* output,uint64_t output_offset);

/* Latent-sink attention. F32 activations; every span, offset, geometry product and
 * scalar is checked by safe Rust and re-checked here. `inverse_frequencies` is a host
 * array of `pairs` floats copied by value into the kernel argument during the call.
 * `sink_dtype` is 1 for F32 and 2 for BF16. */
int32_t atlas_hip_unweighted_rms_v1(const void* input,uint64_t input_offset,uint64_t rows,uint64_t features,float epsilon,uint32_t bf16_rounding,void* output,uint64_t output_offset);
int32_t atlas_hip_tail_rotary_v1(const void* input,uint64_t input_offset,uint64_t rows,uint64_t width,uint64_t dims,const float* inverse_frequencies,uint64_t pairs,uint64_t position,uint32_t inverse,void* output,uint64_t output_offset);
int32_t atlas_hip_sink_attention_v1(const void* query,uint64_t query_offset,const void* keys,uint64_t key_offset,const void* sinks,uint64_t sink_offset,uint32_t sink_dtype,uint64_t heads,uint64_t head_dim,uint64_t key_count,float scale,uint32_t bf16_rounding,void* output,uint64_t output_offset);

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
int32_t atlas_hip_synchronize_v1(void);
int32_t atlas_hip_release_v1(void* pointer);
int32_t atlas_hip_copy_d2h_v1(void* destination, const void* source, uint64_t source_offset,
                              uint64_t byte_len);

/* Focused embedding execution. All spans and device identity are validated by
 * the safe Rust caller before this narrow ABI is entered. dtype is 1 for F32
 * and 2 for BF16. */
int32_t atlas_hip_embedding_to_f32_v1(const void* weights, uint64_t weights_offset,
                                      uint64_t vocabulary, uint64_t hidden_size,
                                      uint32_t dtype, uint64_t token, void* output,
                                      uint64_t output_offset);
int32_t atlas_hip_synchronize_embedding_v1(void);

/* Checked by the safe Rust caller: F32 input/output and row-major F32/BF16
 * weights; dtype 1 = F32, 2 = BF16. No model or checkpoint semantics. */
int32_t atlas_hip_linear_to_f32_v1(const void* input, uint64_t input_offset,
    const void* weights, uint64_t weight_offset, uint64_t columns, uint64_t rows,
    uint32_t dtype, void* output, uint64_t output_offset);
int32_t atlas_hip_synchronize_linear_v1(void);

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
 * F32 (`bias_bf16` 0) or BF16 (1) into one F32 row of `width`; spans are checked by safe Rust. */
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
int32_t atlas_hip_device_copy_v1(const void* source, uint64_t source_offset,
    void* destination, uint64_t destination_offset, uint64_t byte_len);
int32_t atlas_hip_residual_v1(const void* left, uint64_t left_offset,
    const void* right, uint64_t right_offset, uint64_t features,
    void* output, uint64_t output_offset);
int32_t atlas_hip_synchronize_numerical_v1(void);

#ifdef __cplusplus
}
#endif

#endif
