use std::{io, path::PathBuf};

use thiserror::Error;

#[derive(Debug, Error)]
pub enum CheckpointError {
    #[error("checkpoint I/O failed for {path}")]
    Io {
        path: PathBuf,
        #[source]
        source: io::Error,
    },
    #[error("malformed JSON metadata in {path}")]
    MalformedJson {
        path: PathBuf,
        #[source]
        source: serde_json::Error,
    },
    #[error("manifest at {path} has no weight_map")]
    MissingWeightMap { path: PathBuf },
    #[error("manifest shard path {shard} escapes checkpoint root {root}")]
    ShardPathEscape { root: PathBuf, shard: PathBuf },
    #[error("SafeTensors prefix is truncated in {path}")]
    TruncatedPrefix { path: PathBuf },
    #[error(
        "SafeTensors header is truncated in {path}: declared {declared} bytes, available {available}"
    )]
    TruncatedHeader {
        path: PathBuf,
        declared: u64,
        available: u64,
    },
    #[error("SafeTensors header in {path} is too large: {length} bytes")]
    HeaderTooLarge { path: PathBuf, length: u64 },
    #[error("unsupported SafeTensors dtype {dtype} for tensor {tensor}")]
    UnsupportedDType { tensor: String, dtype: String },
    #[error("tensor {tensor} in {path} has invalid offsets {start}..{end}")]
    InvalidTensorOffsets {
        path: PathBuf,
        tensor: String,
        start: u64,
        end: u64,
    },
    #[error("tensors {first} and {second} have overlapping payload ranges in {path}")]
    OverlappingTensorRanges {
        path: PathBuf,
        first: String,
        second: String,
    },
    #[error("tensor {tensor} in {path} has a byte range past the shard end")]
    TensorRangePastEnd { path: PathBuf, tensor: String },
    #[error("tensor {tensor} byte length does not match dtype and shape")]
    TensorByteLengthMismatch { tensor: String },
    #[error("tensor {tensor} shape arithmetic overflowed")]
    ShapeOverflow { tensor: String },
    #[error("manifest tensor {tensor} is missing from declared shard {shard}")]
    ManifestTensorMissing { tensor: String, shard: PathBuf },
    #[error("tensor {tensor} appears in more than one indexed shard")]
    DuplicateTensor { tensor: String },
    #[error("manifest references no shards")]
    EmptyCheckpoint,
    #[error("checkpoint has too many shards to identify: {count}")]
    TooManyShards { count: usize },
    #[error("checkpoint has too many tensors to index: more than {count}")]
    TooManyTensors { count: u64 },
}
