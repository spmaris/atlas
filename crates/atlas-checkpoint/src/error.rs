use std::{collections::TryReserveError, io, path::PathBuf};

use crate::{ShardId, gguf::GgufError};

use thiserror::Error;

#[derive(Debug, Error)]
pub enum CheckpointError {
    #[error(transparent)]
    Gguf(GgufError),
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
    #[error("checkpoint tensor {tensor} is unknown")]
    UnknownTensor { tensor: String },
    #[error("checkpoint tensor {tensor} references unknown shard {shard:?}")]
    UnknownPayloadShard { tensor: String, shard: ShardId },
    #[error("checkpoint tensor {tensor} has an invalid indexed range {start}..{end}")]
    InvalidPayloadRange {
        tensor: String,
        start: u64,
        end: u64,
    },
    #[error(
        "checkpoint tensor {tensor} requested payload length {requested} does not match indexed length {indexed}"
    )]
    PayloadLengthMismatch {
        tensor: String,
        requested: u64,
        indexed: u64,
    },
    #[error(
        "checkpoint tensor {tensor} range of {length} bytes at offset {offset} does not fit its {tensor_bytes} bytes"
    )]
    PayloadRangeOutOfBounds {
        tensor: String,
        offset: u64,
        length: u64,
        tensor_bytes: u64,
    },
    #[error(
        "checkpoint tensor {tensor} is stored in blocks; {length} bytes at offset {offset} are not whole rows of it"
    )]
    PayloadRangeSplitsBlock {
        tensor: String,
        offset: u64,
        length: u64,
    },
    #[error("checkpoint tensors {codes} and {scales} are not the two halves of one stored matrix")]
    NotASharedPair { codes: String, scales: String },
    #[error("checkpoint tensor {tensor} payload length {length} cannot be represented in memory")]
    PayloadLengthConversion { tensor: String, length: u64 },
    #[error("checkpoint tensor {tensor} payload read offset overflowed from {offset} by {read}")]
    PayloadOffsetOverflow {
        tensor: String,
        offset: u64,
        read: u64,
    },
    #[error("a concurrent payload reader panicked before completing checkpoint tensor {tensor}")]
    PayloadReaderPanicked { tensor: String },
    #[error("failed to allocate {length} payload bytes for checkpoint tensor {tensor}")]
    PayloadAllocation {
        tensor: String,
        length: u64,
        #[source]
        source: TryReserveError,
    },
    #[error("checkpoint index retained more than one descriptor for shard {shard:?}")]
    DuplicateShardDescriptor { shard: ShardId },
    #[error("checkpoint tensor {tensor} has no retained descriptor for shard {shard:?}")]
    MissingRetainedShard { tensor: String, shard: ShardId },
    #[error(
        "positioned payload read failed for checkpoint tensor {tensor} in {path} at offset {offset}"
    )]
    PayloadRead {
        path: PathBuf,
        tensor: String,
        shard: ShardId,
        offset: u64,
        requested: u64,
        read: u64,
        #[source]
        source: io::Error,
    },
    #[error(
        "checkpoint tensor {tensor} payload was truncated in {path}: requested {requested} bytes, read {read}"
    )]
    PayloadShortRead {
        path: PathBuf,
        tensor: String,
        shard: ShardId,
        requested: u64,
        read: u64,
    },
}
