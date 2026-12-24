use crate::{BlockScaledFp8Error, LatentSinkAttentionPlan, StoredDType, TensorRole};
use thiserror::Error;

#[derive(Clone, Debug, Error, Eq, PartialEq)]
pub enum AttentionPlanError {
    #[error(
        "attention dimensions must be nonzero and heads times head width must equal hidden width"
    )]
    HeadGeometry,
    #[error("attention byte geometry overflowed")]
    GeometryOverflow,
    #[error("rotary width must be positive, even, and at most the head width")]
    RotaryGeometry,
    #[error(
        "normalization epsilon must be finite and positive and rotary base must be finite and greater than one"
    )]
    NumericalParameters,
    #[error("dense attention requires one matching attention weight group")]
    WeightGroup,
    #[error("dense attention requires exactly five distinct tensor roles")]
    RoleCount,
    #[error("dense attention has missing or repeated role {role:?}")]
    TensorRole { role: TensorRole },
    #[error("dense attention role {role:?} has invalid shape or quantization")]
    TensorShape { role: TensorRole },
    #[error("dense attention role {role:?} has unsupported dtype {dtype:?}")]
    TensorDType {
        role: TensorRole,
        dtype: StoredDType,
    },
    #[error(
        "grouped attention dimensions must be nonzero, kv heads must divide heads, and byte geometry must not overflow"
    )]
    GroupedGeometry,
    #[error("grouped attention rotary width must be positive, even, and at most the head width")]
    GroupedRotary,
    #[error(
        "grouped attention epsilon must be finite and positive and rotary base finite and greater than one"
    )]
    GroupedNumerical,
    #[error("grouped attention requires one matching attention weight group")]
    GroupedWeightGroup,
    #[error(
        "grouped attention role {role:?} is missing, repeated, unknown or has an invalid shape or dtype"
    )]
    GroupedTensorRole { role: TensorRole },
    #[error(
        "latent-sink attention dimensions must be nonzero, heads times head width and output groups must divide evenly, and byte geometry must not overflow"
    )]
    LatentGeometry,
    #[error("rotary width must be positive, even, and at most the head width")]
    LatentRotary,
    #[error("latent-sink output rank {output_rank} must be a multiple of the FP8 scale block edge")]
    OutputRankAlignment { output_rank: u64 },
    #[error("latent-sink epsilon, rotary base or YaRN parameters are invalid")]
    LatentNumericalParameters,
    #[error(
        "latent-sink compression geometry is invalid or inconsistent with the attention geometry"
    )]
    CompressionGeometry,
    #[error("latent-sink attention requires one matching attention weight group")]
    LatentWeightGroup,
    #[error("latent-sink attention requires exactly {expected} tensors, found {actual}")]
    LatentRoleCount { expected: usize, actual: usize },
    #[error("latent-sink attention has missing or repeated role {role:?}")]
    LatentTensorRole { role: TensorRole },
    #[error("latent-sink attention role {role:?} has invalid shape or quantization")]
    LatentTensorShape { role: TensorRole },
    #[error("latent-sink attention role {role:?} has unsupported dtype {dtype:?}")]
    LatentTensorDType {
        role: TensorRole,
        dtype: StoredDType,
    },
    #[error("latent-sink attention role {role:?} is not a valid block-scaled FP8 pair")]
    LatentFp8 {
        role: TensorRole,
        #[source]
        source: BlockScaledFp8Error,
    },
    #[error(
        "layer {layer} reads from layer {source_layer}, which is not an earlier latent-sink layer"
    )]
    SourceNotEarlier { layer: u32, source_layer: u32 },
    #[error("layer {layer} reads from layer {source_layer}, which does not own what is read")]
    SourceNotOwner { layer: u32, source_layer: u32 },
    #[error(
        "layer {layer} has compression ratio {ratio} but its source {source_layer} has {source_ratio}"
    )]
    SourceRatio {
        layer: u32,
        source_layer: u32,
        ratio: u32,
        source_ratio: u32,
    },
    #[error("layer {layer} and its source {source_layer} differ in key width or rotary embedding")]
    SourceGeometry { layer: u32, source_layer: u32 },
    #[error("layer {layer} takes a selection from layer {source_layer} over other compressed rows")]
    SelectionRows { layer: u32, source_layer: u32 },
    #[error("layer {layer} selects inside candidates of layer {source_layer}, which produces none")]
    MissingCandidates { layer: u32, source_layer: u32 },
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum AttentionPlan {
    DensePrefix(DenseAttentionPlan),
    LatentSink(LatentSinkAttentionPlan),
    Grouped(crate::GroupedAttentionPlan),
    Unsupported,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DenseAttentionPlan {
    hidden_size: u64,
    heads: u64,
    head_dimension: u64,
    rotary_dimensions: u64,
    epsilon_bits: u32,
    rotary_base_bits: u32,
}

impl DenseAttentionPlan {
    pub fn new(
        hidden_size: u64,
        heads: u64,
        head_dimension: u64,
        rotary_dimensions: u64,
        epsilon: f32,
        rotary_base: f32,
    ) -> Result<Self, AttentionPlanError> {
        if hidden_size == 0 || heads == 0 || head_dimension == 0 {
            return Err(AttentionPlanError::HeadGeometry);
        }
        let width = match heads.checked_mul(head_dimension) {
            Some(v) => v,
            None => return Err(AttentionPlanError::GeometryOverflow),
        };
        if width != hidden_size {
            return Err(AttentionPlanError::HeadGeometry);
        }
        match hidden_size
            .checked_mul(hidden_size)
            .and_then(|v| v.checked_mul(4))
        {
            Some(_) => {}
            None => return Err(AttentionPlanError::GeometryOverflow),
        }
        if rotary_dimensions == 0
            || !rotary_dimensions.is_multiple_of(2)
            || rotary_dimensions > head_dimension
        {
            return Err(AttentionPlanError::RotaryGeometry);
        }
        if !epsilon.is_finite() || epsilon <= 0. || !rotary_base.is_finite() || rotary_base <= 1. {
            return Err(AttentionPlanError::NumericalParameters);
        }
        Ok(Self {
            hidden_size,
            heads,
            head_dimension,
            rotary_dimensions,
            epsilon_bits: epsilon.to_bits(),
            rotary_base_bits: rotary_base.to_bits(),
        })
    }
    #[must_use]
    pub const fn hidden_size(self) -> u64 {
        self.hidden_size
    }
    #[must_use]
    pub const fn heads(self) -> u64 {
        self.heads
    }
    #[must_use]
    pub const fn head_dimension(self) -> u64 {
        self.head_dimension
    }
    #[must_use]
    pub const fn rotary_dimensions(self) -> u64 {
        self.rotary_dimensions
    }
    #[must_use]
    pub const fn epsilon(self) -> f32 {
        f32::from_bits(self.epsilon_bits)
    }
    #[must_use]
    pub const fn rotary_base(self) -> f32 {
        f32::from_bits(self.rotary_base_bits)
    }
}

pub const DENSE_ATTENTION_ROLES: [TensorRole; 5] = [
    TensorRole::Normalization,
    TensorRole::AttentionQueryWeight,
    TensorRole::AttentionKeyWeight,
    TensorRole::AttentionValueWeight,
    TensorRole::AttentionOutputWeight,
];

impl AttentionPlan {
    /// Whether execution needs state from earlier positions (a KV cache or
    /// compressor/indexer state). Such plans execute only at position 0 until a
    /// sequence-state store exists, and the runtime refuses later positions
    /// before staging anything.
    #[must_use]
    pub const fn requires_sequence_state(self) -> bool {
        match self {
            Self::LatentSink(_) | Self::Grouped(_) => true,
            Self::DensePrefix(_) | Self::Unsupported => false,
        }
    }
}
