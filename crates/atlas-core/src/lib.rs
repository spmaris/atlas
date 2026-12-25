#![allow(
    clippy::question_mark,
    reason = "Atlas requires explicit match-based Result propagation at subsystem boundaries"
)]

mod attention;
mod block_scaled_fp8;
mod dtype;
mod engram;
mod error;
mod expert;
mod grouped_attention;
mod hyper_connection;
mod id;
mod latent_attention;
mod latent_indexer;
mod latent_sources;
mod latent_window;
mod low_rank_hyper_connection;
mod member;
mod ngram_embedding;
mod normalization;
mod numerics;
mod plan;
mod residual_streams;
mod role_check;
mod routing;
mod scored_routing;
mod tensor;
mod token_mix;
mod weight_group;

pub use attention::{AttentionPlan, AttentionPlanError, DENSE_ATTENTION_ROLES, DenseAttentionPlan};
pub use block_scaled_fp8::{BlockScaledFp8Error, BlockScaledFp8Pair, Fp8BlockEdge};
pub use dtype::{Q8_BLOCK_BYTES, Q8_BLOCK_COLUMNS, StoredDType, f16_to_f32};
pub use engram::EngramPlan;
pub use error::PlanError;
pub use expert::{ExpertPlan, ExpertPlanError, RoutingWeightPlacement, RoutingWeightSource};
pub use grouped_attention::{GroupedAttentionPlan, GroupedIndexer};
pub use hyper_connection::{
    CarriedCollapsePlan, HyperConnectionEpsilon, HyperConnectionPlan, HyperConnectionPlanError,
    PreMixTiming, StreamCollapsePlan,
};
pub use id::{
    ActivationId, ExecutionContext, ExecutionTraceId, KvCacheId, TensorId, TokenId, TokenPosition,
    WeightGroupId,
};
pub use latent_attention::{
    AttentionCompression, CompressorGeometry, LatentSinkAttentionPlan, RopePlan, YarnPlan,
};
pub use latent_indexer::IndexerGeometry;
pub use latent_sources::{
    CandidateRole, CompressedSource, CompressorPooling, LatentIndexer, SelectionSource,
};
pub use low_rank_hyper_connection::LowRankHyperConnectionPlan;
pub use member::{MemberError, MemberView};
pub use ngram_embedding::{NgramEmbeddingPlan, NgramPlanError};
pub use normalization::{NormalizationPlan, NormalizationPlanError, RmsNormalizationPlan};
pub use numerics::{
    ActivationPrecision, AttentionSums, DynamicBlockFp8Ue8m0Policy, KvQuantizationSpan,
    LinearArithmetic, NumericsPolicyError, OutputRounding, QuantizedInputPolicy,
    RecurrenceArithmetic, SUMMATION_GROUP, SUMMATION_LANES, Summation,
};
pub use plan::{
    ModelPlan, Operation, OperationKind, PlanExclusion, PlanExclusionReason, RoutedWeightGroups,
};
pub use residual_streams::{ResidualStreams, ResidualStreamsError};
pub use routing::{
    DenseRoutingPlan, ExpertSelection, RoutingDecision, RoutingError, RoutingNormalization,
    RoutingPlan,
};
pub use scored_routing::{
    HashedRoutingPlan, RoutingScore, RoutingWeightNormalization, ScoredRoutingPlan, SumEpsilon,
};
pub use tensor::{
    LogicalElementKind, PackedElementOrder, PackedTensorLayout, QuantizationMetadata, TensorSpec,
};
pub use token_mix::{TokenMixPlan, TokenMixPlanError};
pub use weight_group::{
    HyperConnectionSite, TensorRole, WeightGroup, WeightGroupKind, WeightGroupMember,
};
