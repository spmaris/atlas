use std::os::raw::{c_char, c_void};

pub(crate) const ABI_VERSION: u32 = 1;
pub(crate) const TEXT_CAPACITY: usize = 256;
pub(crate) const PCI_ADDRESS_CAPACITY: usize = 32;

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct RawRocmDeviceV1 {
    pub(crate) abi_version: u32,
    pub(crate) struct_size: u32,
    pub(crate) ordinal: u32,
    pub(crate) integrated: u8,
    pub(crate) reserved: [u8; 3],
    pub(crate) total_memory: u64,
    pub(crate) name: [c_char; TEXT_CAPACITY],
    pub(crate) architecture: [c_char; TEXT_CAPACITY],
    pub(crate) pci_address: [c_char; PCI_ADDRESS_CAPACITY],
}

impl RawRocmDeviceV1 {
    pub(crate) fn empty() -> Self {
        let size = std::mem::size_of::<Self>() as u32;
        Self {
            abi_version: ABI_VERSION,
            struct_size: size,
            ordinal: 0,
            integrated: 0,
            reserved: [0; 3],
            total_memory: 0,
            name: [0; TEXT_CAPACITY],
            architecture: [0; TEXT_CAPACITY],
            pci_address: [0; PCI_ADDRESS_CAPACITY],
        }
    }
}

// SAFETY: every signature below must match its definition in
// native/atlas_hip_bridge.h (and the .cpp/.hip files that implement it), which
// build.rs compiles with hipcc and links into this crate: same symbol, same
// argument order and C types (`uint64_t`/`uint32_t`/`int32_t`/`float` map to
// `u64`/`u32`/`i32`/`f32`, `void*` to `*mut c_void`/`*const c_void`), and the
// `int32_t` HIP status return. Declaring the block is not itself a promise
// that calls are safe: each call site states why its pointers, offsets and
// lengths are valid. Every kernel-launch wrapper reports the status of its own
// launch only, never a stale error from an earlier HIP call
// (native/atlas_hip_launch.h).
unsafe extern "C" {
    pub(crate) fn atlas_hip_unweighted_rms_v1(
        input: *const c_void,
        input_offset: u64,
        rows: u64,
        features: u64,
        epsilon: f32,
        bf16_rounding: u32,
        output: *mut c_void,
        output_offset: u64,
    ) -> i32;
    pub(crate) fn atlas_hip_tail_rotary_v1(
        input: *const c_void,
        input_offset: u64,
        rows: u64,
        width: u64,
        dims: u64,
        inverse_frequencies: *const f32,
        pairs: u64,
        position: u64,
        inverse: u32,
        output: *mut c_void,
        output_offset: u64,
    ) -> i32;
    pub(crate) fn atlas_hip_sink_attention_v1(
        query: *const c_void,
        query_offset: u64,
        keys: *const c_void,
        key_offset: u64,
        sinks: *const c_void,
        sink_offset: u64,
        sink_dtype: u32,
        heads: u64,
        head_dim: u64,
        key_count: u64,
        scale: f32,
        bf16_rounding: u32,
        output: *mut c_void,
        output_offset: u64,
    ) -> i32;
    pub(crate) fn atlas_hip_hyper_connection_coefficients_v1(
        streams: *const c_void,
        streams_offset: u64,
        hc_fn: *const c_void,
        fn_offset: u64,
        base: *const c_void,
        base_offset: u64,
        scale: *const c_void,
        scale_offset: u64,
        stream_count: u64,
        hidden: u64,
        iterations: u32,
        norm_eps: f32,
        hc_eps: f32,
        coefficients: *mut c_void,
        coefficient_offset: u64,
    ) -> i32;
    pub(crate) fn atlas_hip_hyper_connection_mix_v1(
        streams: *const c_void,
        streams_offset: u64,
        coefficients: *const c_void,
        coefficient_offset: u64,
        stream_count: u64,
        hidden: u64,
        mixed: *mut c_void,
        mixed_offset: u64,
    ) -> i32;
    pub(crate) fn atlas_hip_hyper_connection_post_v1(
        sublayer: *const c_void,
        sublayer_offset: u64,
        residual: *const c_void,
        residual_offset: u64,
        coefficients: *const c_void,
        coefficient_offset: u64,
        stream_count: u64,
        hidden: u64,
        output: *mut c_void,
        output_offset: u64,
    ) -> i32;
    pub(crate) fn atlas_hip_hyper_connection_head_v1(
        streams: *const c_void,
        streams_offset: u64,
        hc_fn: *const c_void,
        fn_offset: u64,
        base: *const c_void,
        base_offset: u64,
        scale: *const c_void,
        scale_offset: u64,
        stream_count: u64,
        hidden: u64,
        norm_eps: f32,
        hc_eps: f32,
        output: *mut c_void,
        output_offset: u64,
    ) -> i32;
    pub(crate) fn atlas_hip_block_scaled_fp8_linear_v1(
        input: *const c_void,
        input_offset: u64,
        weights: *const c_void,
        weight_offset: u64,
        scales: *const c_void,
        scale_offset: u64,
        columns: u64,
        rows: u64,
        output: *mut c_void,
        output_offset: u64,
    ) -> i32;
    pub(crate) fn atlas_hip_block_scaled_fp8_linear_scaled_v1(
        input: *const c_void,
        input_offset: u64,
        activation_scales: *const c_void,
        activation_scale_offset: u64,
        weights: *const c_void,
        weight_offset: u64,
        scales: *const c_void,
        scale_offset: u64,
        columns: u64,
        rows: u64,
        output: *mut c_void,
        output_offset: u64,
    ) -> i32;
    pub(crate) fn atlas_hip_packed_f4_scaled_v1(
        input: *const c_void,
        input_offset: u64,
        activation_scales: *const c_void,
        activation_scale_offset: u64,
        activation_block: u64,
        weights: *const c_void,
        weight_offset: u64,
        scales: *const c_void,
        scale_offset: u64,
        columns: u64,
        rows: u64,
        output: *mut c_void,
        output_offset: u64,
    ) -> i32;
    pub(crate) fn atlas_hip_activation_quant_v1(
        input: *const c_void,
        input_offset: u64,
        elements: u64,
        block: u64,
        output: *mut c_void,
        output_offset: u64,
    ) -> i32;
    pub(crate) fn atlas_hip_kv_fake_quant_v1(
        span: *mut c_void,
        offset: u64,
        elements: u64,
        block: u64,
    ) -> i32;
    pub(crate) fn atlas_hip_bf16_round_v1(span: *mut c_void, offset: u64, elements: u64) -> i32;
    pub(crate) fn atlas_hip_packed_f4_v1(
        input: *const c_void,
        input_offset: u64,
        weights: *const c_void,
        weight_offset: u64,
        scales: *const c_void,
        scale_offset: u64,
        columns: u64,
        rows: u64,
        output: *mut c_void,
        output_offset: u64,
    ) -> i32;
    pub(crate) fn atlas_hip_expert_pointwise_v1(
        kind: u32,
        input: *const c_void,
        input_offset: u64,
        right: *const c_void,
        right_offset: u64,
        features: u64,
        scalar: f32,
        output: *mut c_void,
        output_offset: u64,
    ) -> i32;
    pub(crate) fn atlas_hip_expert_gated_product_v1(
        gate: *const c_void,
        gate_offset: u64,
        up: *const c_void,
        up_offset: u64,
        features: u64,
        limit: f32,
        has_scale: u32,
        scale: f32,
        output: *mut c_void,
        output_offset: u64,
    ) -> i32;
    pub(crate) fn atlas_hip_rms_v1(
        input: *const c_void,
        input_offset: u64,
        weights: *const c_void,
        weight_offset: u64,
        features: u64,
        dtype: u32,
        epsilon: f32,
        output: *mut c_void,
        output_offset: u64,
    ) -> i32;
    pub(crate) fn atlas_hip_rotary_v1(
        input: *const c_void,
        input_offset: u64,
        heads: u64,
        width: u64,
        rotary: u64,
        base: f32,
        position: u64,
        output: *mut c_void,
        output_offset: u64,
    ) -> i32;
    pub(crate) fn atlas_hip_attention_prefix_v1(
        query: *const c_void,
        query_offset: u64,
        key: *const c_void,
        key_offset: u64,
        value: *const c_void,
        value_offset: u64,
        heads: u64,
        width: u64,
        output: *mut c_void,
        output_offset: u64,
    ) -> i32;
    pub(crate) fn atlas_hip_prefix_attention_v1(
        query: *const c_void,
        query_offset: u64,
        keys: *const c_void,
        key_offset: u64,
        values: *const c_void,
        value_offset: u64,
        heads: u64,
        head_dim: u64,
        key_count: u64,
        output: *mut c_void,
        output_offset: u64,
    ) -> i32;
    pub(crate) fn atlas_hip_compressor_pool_v1(
        values: *const c_void,
        value_offset: u64,
        scores: *const c_void,
        score_offset: u64,
        bias: *const c_void,
        bias_offset: u64,
        bias_bf16: u32,
        ratio: u64,
        width: u64,
        output: *mut c_void,
        output_offset: u64,
    ) -> i32;
    pub(crate) fn atlas_hip_overlapped_compressor_pool_v1(
        previous_values: *const c_void,
        previous_value_offset: u64,
        previous_scores: *const c_void,
        previous_score_offset: u64,
        values: *const c_void,
        value_offset: u64,
        scores: *const c_void,
        score_offset: u64,
        bias: *const c_void,
        bias_offset: u64,
        bias_bf16: u32,
        ratio: u64,
        head_dim: u64,
        output: *mut c_void,
        output_offset: u64,
    ) -> i32;
    pub(crate) fn atlas_hip_hadamard_fp4_v1(
        span: *mut c_void,
        offset: u64,
        rows: u64,
        row_len: u64,
        scale: f32,
        qat: u32,
    ) -> i32;
    pub(crate) fn atlas_hip_indexer_score_v1(
        query: *const c_void,
        query_offset: u64,
        weights: *const c_void,
        weight_offset: u64,
        rows: *const c_void,
        rows_offset: u64,
        heads: u64,
        head_dim: u64,
        row_count: u64,
        qat: u32,
        output: *mut c_void,
        output_offset: u64,
    ) -> i32;
    pub(crate) fn atlas_hip_row_gather_v1(
        source: *const c_void,
        source_offset: u64,
        source_rows: u64,
        indices: *const u32,
        count: u64,
        row_bytes: u64,
        destination: *mut c_void,
        destination_offset: u64,
    ) -> i32;
    pub(crate) fn atlas_hip_device_copy_v1(
        source: *const c_void,
        source_offset: u64,
        destination: *mut c_void,
        destination_offset: u64,
        byte_len: u64,
    ) -> i32;
    pub(crate) fn atlas_hip_residual_v1(
        left: *const c_void,
        left_offset: u64,
        right: *const c_void,
        right_offset: u64,
        features: u64,
        output: *mut c_void,
        output_offset: u64,
    ) -> i32;
    pub(crate) fn atlas_hip_synchronize_numerical_v1() -> i32;
    pub(crate) fn atlas_hip_linear_to_f32_v1(
        input: *const c_void,
        input_offset: u64,
        weights: *const c_void,
        weight_offset: u64,
        columns: u64,
        rows: u64,
        dtype: u32,
        output: *mut c_void,
        output_offset: u64,
    ) -> i32;
    pub(crate) fn atlas_hip_synchronize_linear_v1() -> i32;
    pub(crate) fn atlas_hip_device_count_v1(count: *mut u32) -> i32;
    pub(crate) fn atlas_hip_device_info_v1(ordinal: u32, output: *mut RawRocmDeviceV1) -> i32;
    pub(crate) fn atlas_hip_error_details_v1(
        status: i32,
        name: *mut c_char,
        name_capacity: u32,
        message: *mut c_char,
        message_capacity: u32,
    ) -> i32;
    pub(crate) fn atlas_hip_set_device_v1(ordinal: u32) -> i32;
    pub(crate) fn atlas_hip_allocate_v1(byte_len: u64, out_pointer: *mut *mut c_void) -> i32;
    pub(crate) fn atlas_hip_copy_h2d_v1(
        destination: *mut c_void,
        destination_offset: u64,
        source: *const u8,
        byte_len: u64,
    ) -> i32;
    pub(crate) fn atlas_hip_synchronize_v1() -> i32;
    pub(crate) fn atlas_hip_release_v1(pointer: *mut c_void) -> i32;
    pub(crate) fn atlas_hip_copy_d2h_v1(
        destination: *mut u8,
        source: *const c_void,
        source_offset: u64,
        byte_len: u64,
    ) -> i32;
    pub(crate) fn atlas_hip_embedding_to_f32_v1(
        weights: *const c_void,
        weights_offset: u64,
        vocabulary: u64,
        hidden_size: u64,
        dtype: u32,
        token: u64,
        output: *mut c_void,
        output_offset: u64,
    ) -> i32;
    pub(crate) fn atlas_hip_synchronize_embedding_v1() -> i32;
}
