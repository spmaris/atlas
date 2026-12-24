use atlas_core::{PlanError, StoredDType};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum ModelError {
    #[error(transparent)]
    GgufSettings(#[from] crate::GgufSettingsError),
    #[error("model configuration field {field} must be greater than zero")]
    InvalidZero { field: &'static str },
    #[error("top-k routing value {top_k} exceeds expert count {experts}")]
    InvalidTopK { top_k: u32, experts: u32 },
    #[error("quantization weight block dimensions must be nonzero, received {block_size:?}")]
    InvalidWeightBlock { block_size: [u32; 2] },
    #[error("tensor {weight} has a sibling scale but configuration has no weight block size")]
    MissingQuantizationBlock { weight: String },
    #[error("FP4 routed experts require a quantization configuration")]
    MissingExpertQuantizationConfig,
    #[error("tensor {name} has storage dtype {actual:?}, expected {expected:?}")]
    UnexpectedTensorDType {
        name: String,
        expected: StoredDType,
        actual: StoredDType,
    },
    #[error("tensor {name} has stored shape {actual:?}, expected model shape {expected:?}")]
    UnexpectedTensorShape {
        name: String,
        expected: Vec<u64>,
        actual: Vec<u64>,
    },
    #[error("packed FP4 expert tensor {name} has rank {actual}, expected {expected}")]
    InvalidPackedExpertRank {
        name: String,
        expected: usize,
        actual: usize,
    },
    #[error("packed FP4 expert tensor {name} logical shape overflows on axis {axis}")]
    PackedExpertShapeOverflow { name: String, axis: usize },
    #[error("required checkpoint tensor {name} is missing")]
    MissingTensor { name: String },
    #[error("required checkpoint tensor family {prefix} is missing")]
    MissingTensorFamily { prefix: String },
    #[error(
        "configured MTP layer count {configured_layers} does not match checkpoint namespaces {discovered_layers:?}"
    )]
    MtpLayerSetMismatch {
        configured_layers: u32,
        discovered_layers: Vec<u32>,
    },
    #[error("checkpoint tensor {name} does not use the required mtp.<layer>.<tensor> namespace")]
    InvalidMtpTensorName { name: String },
    #[error(
        "configuration has {actual} compression ratios, expected one for each of {expected} layers"
    )]
    InvalidCompressionRatioCount { expected: u64, actual: usize },
    #[error("configuration field {field} value {value} must be divisible by {divisor}")]
    InvalidDimensionDivisibility {
        field: &'static str,
        value: u32,
        divisor: u32,
    },
    #[error("hash-routed layer count {hash_layers} exceeds transformer layer count {layers}")]
    InvalidHashLayerCount { hash_layers: u32, layers: u32 },
    #[error("DeepSeek V4 Flash requires exactly one shared expert, received {count:?}")]
    UnsupportedSharedExpertCount { count: Option<u32> },
    #[error("model configuration field {field} is invalid: {reason}")]
    InvalidConfigValue {
        field: &'static str,
        reason: &'static str,
    },
    #[error("model configuration field {field} is {value}; only {expected} is supported")]
    UnsupportedConfigValue {
        field: &'static str,
        value: String,
        expected: &'static str,
    },
    #[error(
        "Engram table of layer {layer} is configured with {configured} rows, but its bucket ranges do not add up to that"
    )]
    EngramTableRows { layer: u32, configured: u64 },
    #[error("unsupported router scoring function {value:?}")]
    UnsupportedScoringFunction { value: String },
    #[error("unsupported rope scaling type {kind:?}; only yarn is executable")]
    UnsupportedRopeScaling { kind: String },
    #[error(
        "layer {layer} declares compression ratio {ratio}; the checkpoint format has 0, 4 or 128"
    )]
    UnsupportedCompressionRatio { layer: usize, ratio: u32 },
    #[error(
        "norm_topk_prob = {norm_topk_prob} contradicts scoring function {scoring_function:?}: the reference normalizes selected weights exactly when the score is not softmax"
    )]
    NormTopkProbDisagreesWithReference {
        scoring_function: crate::DeepSeekScoringFunction,
        norm_topk_prob: bool,
    },
    #[error("layer {layer} declares layer type {kind:?}, which is not executable")]
    UnsupportedLayerType { layer: usize, kind: String },
    #[error("configuration has {actual} layer types, expected one for each of {expected} layers")]
    InvalidLayerTypeCount { expected: u64, actual: usize },
    #[error("configuration field {field} has dtype {value:?}; only bfloat16 is executable")]
    UnsupportedDType { field: &'static str, value: String },
    #[error("checkpoint tensor {name} is neither a declared text tensor nor an excluded tensor")]
    UnexpectedTensor { name: String },
    #[error("checkpoint carries a draft head but lacks tensor {missing}")]
    IncompleteDraftHead { missing: String },
    #[error("weight group member of tensor {tensor} does not resolve")]
    InvalidMember {
        tensor: String,
        #[source]
        source: atlas_core::MemberError,
    },
    #[error("quantization manifest of the checkpoint could not be read")]
    QuantManifest(#[source] atlas_checkpoint::CheckpointError),
    #[error(
        "quantization manifest field {field} has unsupported value {value}; expected {expected}"
    )]
    UnsupportedQuantManifest {
        field: &'static str,
        value: String,
        expected: &'static str,
    },
    #[error("residual stream declaration is invalid")]
    ResidualStreams(#[source] atlas_core::ResidualStreamsError),
    #[error("weight-group identifier space is exhausted")]
    WeightGroupIdOverflow,
    #[error("model plan validation failed")]
    Plan(#[source] PlanError),
}
