use std::path::PathBuf;

use thiserror::Error;

/// Why a GGUF file, or a set of split files, was refused.
#[derive(Debug, Error)]
pub enum GgufError {
    #[error("{path} does not start with the GGUF magic")]
    Magic { path: PathBuf },
    #[error("{path} is a big-endian GGUF file; only little-endian files are supported")]
    BigEndian { path: PathBuf },
    #[error("GGUF version {version} of {path} is not supported (2 and 3 are)")]
    Version { path: PathBuf, version: u32 },
    #[error("the GGUF header of {path} ends early while reading {what} at byte {offset}")]
    Truncated {
        path: PathBuf,
        what: &'static str,
        offset: u64,
    },
    #[error(
        "{path} declares {declared} for {what} at byte {offset}, more than its header can hold ({available} bytes left)"
    )]
    LengthOutOfBounds {
        path: PathBuf,
        what: &'static str,
        offset: u64,
        declared: u64,
        available: u64,
    },
    #[error("{what} at byte {offset} of {path} is empty, not valid UTF-8 or contains a NUL")]
    InvalidText {
        path: PathBuf,
        what: &'static str,
        offset: u64,
    },
    #[error("metadata key {key} of {path} has unknown value type {value_type}")]
    ValueType {
        path: PathBuf,
        key: String,
        value_type: u32,
    },
    #[error("metadata key {key} of {path} is an array of arrays")]
    NestedArray { path: PathBuf, key: String },
    #[error("metadata key {key} of {path} holds {value} where a boolean is 0 or 1")]
    InvalidBool {
        path: PathBuf,
        key: String,
        value: u8,
    },
    #[error("metadata key {key} appears twice in {path}")]
    DuplicateKey { path: PathBuf, key: String },
    #[error("general.alignment of {path} must be a u32 power of two of at least 8")]
    Alignment { path: PathBuf },
    #[error("tensor {tensor} of {path} has {dimensions} dimensions; GGUF allows 1 to 4")]
    DimensionCount {
        path: PathBuf,
        tensor: String,
        dimensions: u32,
    },
    #[error("tensor {tensor} of {path} has a zero, negative or overflowing size")]
    TensorSize { path: PathBuf, tensor: String },
    #[error("tensor {tensor} of {path} has unknown ggml type {ggml_type}")]
    TensorType {
        path: PathBuf,
        tensor: String,
        ggml_type: u32,
    },
    #[error("rows of {columns} columns of tensor {tensor} in {path} do not fill whole blocks")]
    PartialBlock {
        path: PathBuf,
        tensor: String,
        columns: u64,
    },
    #[error("tensor {tensor} of {path} starts at offset {offset}, not a multiple of {alignment}")]
    MisalignedTensor {
        path: PathBuf,
        tensor: String,
        offset: u64,
        alignment: u64,
    },
    #[error("{path} is a split GGUF part but is not named <prefix>-NNNNN-of-NNNNN.gguf")]
    SplitName { path: PathBuf },
    #[error("split metadata of {path} is missing or malformed: {key}")]
    SplitMetadata { path: PathBuf, key: &'static str },
    #[error("{path} says it is part {number} of {count}, its name says part {named} of {expected}")]
    SplitMismatch {
        path: PathBuf,
        number: u64,
        count: u64,
        named: u64,
        expected: u64,
    },
    #[error("the split GGUF files hold {actual} tensors, split.tensors.count says {expected}")]
    SplitTensorCount { expected: u64, actual: u64 },
    #[error(
        "{path} is missing, and the replacement file {replacement} does not hold all of its tensors"
    )]
    MissingPart { path: PathBuf, replacement: PathBuf },
    #[error("{path} holds no tensors, so it cannot replace any")]
    EmptyReplacement { path: PathBuf },
    #[error("GGUF tensor {tensor} is unknown")]
    UnknownTensor { tensor: String },
    #[error(
        "GGUF tensor {tensor} of type {ggml_type} and shape {shape:?} cannot be read as {view}"
    )]
    ViewMismatch {
        tensor: String,
        ggml_type: &'static str,
        shape: Vec<u64>,
        view: &'static str,
    },
}
