use atlas_core::{PlanError, StoredDType};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum ModelError {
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
    #[error("weight-group identifier space is exhausted")]
    WeightGroupIdOverflow,
    #[error("model plan validation failed")]
    Plan(#[source] PlanError),
}
