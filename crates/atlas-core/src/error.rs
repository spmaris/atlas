use crate::{LogicalElementKind, StoredDType, TensorId, TensorRole, WeightGroupId};
use thiserror::Error;

#[derive(Clone, Debug, Error, Eq, PartialEq)]
pub enum PlanError {
    #[error("hyper-connection operation {operation} is invalid")]
    HyperConnection {
        operation: usize,
        #[source]
        source: crate::HyperConnectionPlanError,
    },
    #[error("normalization operation {operation} has invalid metadata")]
    Normalization {
        operation: usize,
        #[source]
        source: crate::NormalizationPlanError,
    },
    #[error("expert operation {operation} has invalid metadata")]
    Expert {
        operation: usize,
        #[source]
        source: crate::ExpertPlanError,
    },
    #[error("token-mix operation {operation} is invalid")]
    TokenMix {
        operation: usize,
        #[source]
        source: crate::TokenMixPlanError,
    },
    #[error("n-gram embedding operation {operation} is invalid")]
    Ngram {
        operation: usize,
        #[source]
        source: crate::NgramPlanError,
    },
    #[error("routing operation {operation} has invalid metadata")]
    Routing {
        operation: usize,
        #[source]
        source: crate::RoutingError,
    },
    #[error("attention operation {operation} is invalid")]
    Attention {
        operation: usize,
        #[source]
        source: crate::AttentionPlanError,
    },
    #[error("duplicate tensor identifier {id:?}")]
    DuplicateTensor { id: TensorId },
    #[error("tensor identifier {id:?} collides between {first_name} and {second_name}")]
    TensorIdCollision {
        id: TensorId,
        first_name: String,
        second_name: String,
    },
    #[error("duplicate logical tensor name {name}")]
    DuplicateTensorName { name: String },
    #[error("duplicate weight-group identifier {id:?}")]
    DuplicateWeightGroup { id: WeightGroupId },
    #[error("weight group {group:?} references unknown tensor {tensor:?}")]
    UnknownTensor {
        group: WeightGroupId,
        tensor: TensorId,
    },
    #[error("weight group {group:?} member of tensor {tensor:?} is invalid")]
    InvalidMember {
        group: WeightGroupId,
        tensor: TensorId,
        #[source]
        source: crate::MemberError,
    },
    #[error("operation {operation} references unknown weight group {group:?}")]
    UnknownWeightGroup {
        operation: usize,
        group: WeightGroupId,
    },
    #[error("tensor {tensor:?} references unknown quantization scale {scale:?}")]
    UnknownQuantizationScale { tensor: TensorId, scale: TensorId },
    #[error(
        "quantized tensor {tensor:?} has logical rank {logical_rank}, but its block has rank {block_rank}"
    )]
    QuantizationRankMismatch {
        tensor: TensorId,
        logical_rank: usize,
        block_rank: usize,
    },
    #[error("quantized tensor {tensor:?} has zero block size on axis {axis}")]
    InvalidQuantizationBlockDimension { tensor: TensorId, axis: usize },
    #[error("quantization scale shape arithmetic overflowed for tensor {tensor:?} on axis {axis}")]
    QuantizationShapeOverflow { tensor: TensorId, axis: usize },
    #[error(
        "quantization scale {scale:?} for tensor {tensor:?} has rank {actual}, expected {expected}"
    )]
    QuantizationScaleRankMismatch {
        tensor: TensorId,
        scale: TensorId,
        expected: usize,
        actual: usize,
    },
    #[error(
        "quantization scale {scale:?} shape for tensor {tensor:?} is {actual:?}, expected {expected:?}"
    )]
    QuantizationScaleShapeMismatch {
        tensor: TensorId,
        scale: TensorId,
        expected: Vec<u64>,
        actual: Vec<u64>,
    },
    #[error("row scale {scale:?} for tensor {tensor:?} is {actual:?}, expected F32")]
    InvalidRowScaleDType {
        tensor: TensorId,
        scale: TensorId,
        actual: StoredDType,
    },
    #[error(
        "packed tensor {tensor:?} uses unsupported logical element kind {logical_element_kind:?}"
    )]
    InvalidPackedLogicalElementKind {
        tensor: TensorId,
        logical_element_kind: LogicalElementKind,
    },
    #[error("packed tensor {tensor:?} uses incompatible storage dtype {stored_dtype:?}")]
    InvalidPackedStorageDType {
        tensor: TensorId,
        stored_dtype: StoredDType,
    },
    #[error(
        "packed tensor {tensor:?} has stored rank {stored_rank} and logical rank {logical_rank}"
    )]
    PackedRankMismatch {
        tensor: TensorId,
        stored_rank: usize,
        logical_rank: usize,
    },
    #[error("packed tensor {tensor:?} axis {axis} is outside rank {rank}")]
    PackedAxisOutOfBounds {
        tensor: TensorId,
        axis: usize,
        rank: usize,
    },
    #[error(
        "packed tensor {tensor:?} stores {actual} logical elements per container element, expected {expected}"
    )]
    InvalidPackedElementCount {
        tensor: TensorId,
        expected: u8,
        actual: u8,
    },
    #[error("packed tensor {tensor:?} shape arithmetic overflowed on axis {axis}")]
    PackedShapeOverflow { tensor: TensorId, axis: usize },
    #[error(
        "packed tensor {tensor:?} logical dimension {logical_dimension} on axis {axis} does not match expected {expected_logical_dimension} from stored dimension {stored_dimension}"
    )]
    PackedShapeMismatch {
        tensor: TensorId,
        axis: usize,
        stored_dimension: u64,
        logical_dimension: u64,
        expected_logical_dimension: u64,
    },
    #[error("expert weight group {group:?} is missing required tensor role {role:?}")]
    MissingExpertTensorRole {
        group: WeightGroupId,
        role: TensorRole,
    },
    #[error("weight group {group:?} contains duplicate tensor role {role:?}")]
    DuplicateTensorRole {
        group: WeightGroupId,
        role: TensorRole,
    },
    #[error(
        "expert weight group {group:?} scale role {role:?} references {actual:?}, expected {expected:?}"
    )]
    ExpertScaleRoleMismatch {
        group: WeightGroupId,
        role: TensorRole,
        expected: TensorId,
        actual: TensorId,
    },
    #[error("operation {operation} repeats weight group {group:?}")]
    DuplicateOperationWeightGroup {
        operation: usize,
        group: WeightGroupId,
    },
    #[error("operation {operation} requires expert weight group {group:?} unconditionally")]
    ExpertGroupRequiredUnconditionally {
        operation: usize,
        group: WeightGroupId,
    },
    #[error("sparse-expert operation {operation} has no routed candidate set")]
    MissingRoutedWeightGroups { operation: usize },
    #[error("non-sparse operation {operation} carries a routed candidate set")]
    UnexpectedRoutedWeightGroups { operation: usize },
    #[error("operation {operation} routes non-expert weight group {group:?}")]
    NonExpertRoutedCandidate {
        operation: usize,
        group: WeightGroupId,
    },
    #[error(
        "operation {operation} lists routed candidate {group:?} (expert {expert}) after expert {previous}; candidates must be in strictly ascending expert order"
    )]
    UnorderedRoutedCandidates {
        operation: usize,
        group: WeightGroupId,
        expert: u32,
        previous: u32,
    },
    #[error("operation {operation} has an empty routed candidate set")]
    EmptyRoutedCandidates { operation: usize },
    #[error(
        "operation {operation} allows {max_active} active routed groups from only {candidates} candidates"
    )]
    InvalidRoutedLimit {
        operation: usize,
        max_active: usize,
        candidates: usize,
    },
    #[error("draft input operation {operation} is invalid")]
    DraftInput { operation: usize },
    #[error("the plan already carries a draft segment")]
    DuplicateDraft,
    #[error("the draft segment has no operations")]
    EmptyDraft,
}
