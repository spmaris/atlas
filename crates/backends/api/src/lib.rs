#![allow(
    clippy::question_mark,
    reason = "Atlas requires explicit match-based Result propagation at subsystem boundaries"
)]

mod async_readback;
mod attention;
mod attention_sums;
mod backend;
mod block_scaled_e2m1;
mod block_scaled_fp8;
mod compressor_pool;
mod device;
mod device_copy;
mod device_memory;
mod elementwise;
mod embedding;
mod engram_gate;
mod error;
mod expert;
mod fast_attention_scratch;
mod gated_delta_net;
mod gated_product_rows;
mod glu_linear_gated_add;
mod greedy;
mod grouped_attention;
mod hadamard_fp4;
mod host_copy;
mod host_rows;
mod hyper_connection;
mod indexer_score;
mod latent_attention;
mod linear;
mod linear_arithmetic;
mod low_rank_hyper_connection;
mod model_backend;
mod ngram_embedding;
mod ngram_hash;
mod normalization;
mod numerical;
mod overlapped_compressor_pool;
mod packed_f4;
mod packed_f4_rows;
mod packed_routed_experts;
mod prefix_attention;
mod quantization;
mod qwen4_indexer;
mod qwen4_rows;
mod readback;
mod recurrence_arithmetic;
mod rotary;
mod rounded_elementwise;
mod routed_moe_rows;
mod routing;
mod row_accumulation;
mod row_gather;
mod selection;
mod sequential_linear;
mod sequential_linear_group;
mod summation_order;

pub mod implementer;

pub use async_readback::{AsyncF32ReadbackBackend, AsyncReadbackOperation};
pub use attention::SingleTokenAttentionExecutionBackend;
pub use attention_sums::AttentionSumsBackend;
pub use backend::DeviceDiscovery;
pub use block_scaled_e2m1::{BlockScaledE2m1LinearBackend, E2M1_BLOCK, E2M1_LANES};
pub use block_scaled_fp8::{BlockScaledFp8Geometry, BlockScaledFp8LinearBackend};
pub use compressor_pool::{CompressorPoolExecutionBackend, CompressorPoolGeometry};
pub use device::{BackendKind, DeviceId, DeviceInfo, DeviceKind, DeviceSelection, MemoryModel};
pub use device_copy::DeviceCopyExecutionBackend;
pub use device_memory::{
    AllocationPlacement, DeviceAllocation, DeviceMemoryBackend, DeviceMemoryOperation,
};
pub use elementwise::ResidualExecutionBackend;
pub use embedding::{
    DeviceAllocationView, DeviceAllocationViewMut, EmbeddingExecutionBackend,
    EmbeddingExecutionOperation,
};
pub use engram_gate::{EngramGateGeometry, EngramGateInputs};
pub use error::BackendError;
pub use expert::{
    GatedProductExecutionBackend, MultiplyExecutionBackend, ScaleExecutionBackend,
    SiluExecutionBackend,
};
pub use fast_attention_scratch::{
    FAST_ATTENTION_GROUP_ROWS, FAST_ATTENTION_PASS_ROWS, FAST_ATTENTION_SCRATCH_STEP_ROWS,
    fast_attention_scratch_bytes,
};
pub use gated_delta_net::{
    GatedDeltaNetExecutionBackend, GatedDeltaNetGeometry, GatedDeltaNetInputs, GatedDeltaNetState,
    GatedDeltaNetWeights,
};
pub use gated_product_rows::execute_gated_product_rows_individually;
pub use glu_linear_gated_add::GluLinearGatedAddBackend;
pub use greedy::{GreedyPick, pick_greedy, pick_greedy_logit, pick_top1};
pub use grouped_attention::{
    GroupedAttentionCache, GroupedAttentionExecutionBackend, GroupedAttentionGeometry,
    GroupedAttentionInputs, GroupedAttentionNorms, GroupedAttentionRow,
    GroupedAttentionSequenceRow,
};
pub use hadamard_fp4::{
    FP4_QUANT_BLOCK, HadamardFp4ExecutionBackend, HadamardFp4Geometry, IndexerNumerics,
    MAX_HADAMARD_ROW,
};
pub use host_copy::HostCopyBackend;
pub use host_rows::HostRowsBackend;
pub use hyper_connection::{
    HyperConnectionExecutionBackend, HyperConnectionGeometry, StreamCollapseGeometry,
};
pub use indexer_score::{IndexerScoreExecutionBackend, IndexerScoreGeometry};
pub use latent_attention::{
    MAX_TAIL_ROTARY_PAIRS, SinkAttentionExecutionBackend, SinkAttentionGeometry,
    TailRotaryExecutionBackend, TailRotaryGeometry, UnweightedRmsGeometry,
    UnweightedRmsNormalizationExecutionBackend, YarnParameters,
};
pub use linear::{LinearExecutionBackend, LinearExecutionOperation, LinearGeometry, LinearSpan};
pub use linear_arithmetic::LinearArithmeticBackend;
pub use low_rank_hyper_connection::{
    HyperInject, LowRankHyperConnectionExecutionBackend, LowRankHyperGeometry, LowRankHyperWeights,
};
pub use model_backend::ModelBackend;
pub use ngram_embedding::{
    NgramEmbeddingExecutionBackend, NgramEmbeddingGeometry, NgramEmbeddingWeights,
};
pub use ngram_hash::{EngramHashTables, NgramHashTables, engram_row_indices, ngram_row_indices};
pub use normalization::RmsNormalizationExecutionBackend;
pub use numerical::{
    NumericalExecutionOperation, NumericalGeometryFailure, NumericalOperand, NumericalPrimitive,
};
pub use overlapped_compressor_pool::{
    OverlappedCompressorPoolExecutionBackend, OverlappedCompressorPoolGeometry, PreviousPoolGroup,
};
pub use packed_f4::{PackedF4ExecutionBackend, PackedF4Geometry};
pub use packed_f4_rows::{
    ActivationScaleRows, MAX_EXPERT_ROWS, PackedF4RowInput, PackedF4RowsGeometry,
    execute_packed_f4_rows_individually,
};
pub use packed_routed_experts::{
    FAST_LARGE_ROUTED_ROWS, LARGE_ROUTED_ROWS, MAX_FAST_LARGE_ROUTED_ROWS, MAX_LARGE_ROUTED_ROWS,
    MAX_PACKED_ROUTED_EXPERTS, PackedExpertTable, PackedExpertViews, PackedMatrixViews,
    PackedRoutedExpertsBackend, large_routed_rows, large_routed_scratch_bytes,
    max_large_routed_rows,
};
pub use prefix_attention::{PrefixAttentionExecutionBackend, PrefixAttentionGeometry};
pub use quantization::{
    ActivationQuantizationExecutionBackend, ActivationQuantizationGeometry,
    Bf16RoundingExecutionBackend, Bf16RoundingGeometry, FakeQuantizationFormat, Fp4Scale,
    KvFakeQuantizationExecutionBackend, KvFakeQuantizationGeometry,
};
pub use qwen4_indexer::{
    GroupedAttentionSelection, Qwen4IndexerAppendRow, Qwen4IndexerGeometry, Qwen4IndexerKeys,
};
pub use qwen4_rows::Qwen4RowsBackend;
pub use readback::BoundedF32ReadbackBackend;
pub use recurrence_arithmetic::RecurrenceArithmeticBackend;
pub use rotary::{RotaryExecutionBackend, RotaryParameters};
pub use rounded_elementwise::RoundedElementwiseExecutionBackend;
pub use routed_moe_rows::{MAX_ROUTED_MOE_ROWS, RoutedMoeRows, RoutedMoeRowsMut, StoredMatrix};
pub use routing::{RouterReadbackOperation, RouterScoreReadbackBackend};
pub use row_accumulation::{
    RowAccumulationExecutionBackend, RowAccumulationGeometry, RowContribution,
};
pub use row_gather::{MAX_GATHER_ROWS, RowGatherExecutionBackend, RowGatherGeometry};
pub use selection::select_device;
pub use sequential_linear::SequentialLinearExecutionBackend;
pub use sequential_linear_group::{
    GroupRoute, LinearGroupPart, MAX_LINEAR_SEGMENTS, MixedRoute, SequentialLinearGroupBackend,
    SequentialLinearSegment, execute_segments_individually,
};
pub use summation_order::SummationOrderBackend;
