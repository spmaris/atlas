//! Typed oracle errors. `Display` and `Debug` never contain a filesystem path:
//! I/O failures keep only the `std::io::ErrorKind`, and shard file names are
//! never stored.
use std::fmt;

#[derive(Debug, Clone, PartialEq)]
pub enum OracleError {
    MissingEnv {
        var: &'static str,
    },
    InvalidEnv {
        var: &'static str,
        reason: &'static str,
    },
    Io {
        operation: &'static str,
        kind: std::io::ErrorKind,
    },
    Json {
        context: &'static str,
    },
    MalformedHeader {
        reason: &'static str,
    },
    TensorNotInIndex {
        name: String,
    },
    TensorMissingFromShard {
        name: String,
    },
    TensorOutOfBounds {
        name: String,
    },
    DtypeMismatch {
        name: String,
        expected: Vec<&'static str>,
        found: String,
    },
    ShapeMismatch {
        name: String,
        expected: Vec<usize>,
        found: Vec<usize>,
    },
    InvalidConfig {
        field: &'static str,
        reason: &'static str,
    },
    InvalidShape {
        what: &'static str,
    },
    InvalidRouting {
        reason: &'static str,
    },
    InvalidToken {
        token: u32,
        vocab_size: usize,
    },
    UnsupportedPosition {
        position: usize,
    },
    UnexpectedKeyCount {
        layer: usize,
        keys: usize,
    },
    EmptySequence,
    ChunkAfterStart {
        position: usize,
        tokens: usize,
    },
    ContextExceeded {
        position: usize,
        limit: usize,
    },
    SequenceKeyCount {
        layer: usize,
        position: usize,
        expected: usize,
        found: usize,
    },
    DumpDirInsideRepository,
}

impl fmt::Display for OracleError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MissingEnv { var } => {
                write!(f, "required environment variable {var} is not set")
            }
            Self::InvalidEnv { var, reason } => {
                write!(f, "environment variable {var} is invalid: {reason}")
            }
            Self::Io { operation, kind } => write!(f, "i/o failure during {operation}: {kind:?}"),
            Self::Json { context } => write!(f, "malformed json in {context}"),
            Self::MalformedHeader { reason } => write!(f, "malformed safetensors data: {reason}"),
            Self::TensorNotInIndex { name } => write!(f, "tensor {name} is not in the index"),
            Self::TensorMissingFromShard { name } => {
                write!(f, "tensor {name} is not in its shard header")
            }
            Self::TensorOutOfBounds { name } => {
                write!(f, "read outside the byte range of tensor {name}")
            }
            Self::DtypeMismatch {
                name,
                expected,
                found,
            } => write!(
                f,
                "tensor {name} has dtype {found}, expected one of {expected:?}"
            ),
            Self::ShapeMismatch {
                name,
                expected,
                found,
            } => write!(
                f,
                "tensor {name} has shape {found:?}, expected {expected:?}"
            ),
            Self::InvalidConfig { field, reason } => {
                write!(f, "model config field {field} is invalid: {reason}")
            }
            Self::InvalidShape { what } => write!(f, "inconsistent operand shape: {what}"),
            Self::InvalidRouting { reason } => write!(f, "invalid routing: {reason}"),
            Self::InvalidToken { token, vocab_size } => {
                write!(f, "token {token} is outside the vocabulary of {vocab_size}")
            }
            Self::UnsupportedPosition { position } => write!(
                f,
                "the oracle is position-0 only; position {position} needs sequence state"
            ),
            Self::UnexpectedKeyCount { layer, keys } => write!(
                f,
                "layer {layer} produced {keys} attention keys at position 0, expected 1"
            ),
            Self::EmptySequence => write!(f, "a sequence forward needs at least one token"),
            Self::ChunkAfterStart { position, tokens } => write!(
                f,
                "{tokens} tokens were given at position {position}; only one per call is possible after the start"
            ),
            Self::ContextExceeded { position, limit } => write!(
                f,
                "position {position} is beyond the supported context of {limit} tokens"
            ),
            Self::SequenceKeyCount {
                layer,
                position,
                expected,
                found,
            } => write!(
                f,
                "layer {layer} position {position} selected {found} attention keys, key plan expects {expected}"
            ),
            Self::DumpDirInsideRepository => write!(
                f,
                "the dump directory is inside a git work tree; choose one outside the repository"
            ),
        }
    }
}

impl std::error::Error for OracleError {}

impl OracleError {
    /// Translates an I/O error to its kind only, so no path can leak.
    pub fn io(operation: &'static str, error: &std::io::Error) -> Self {
        Self::Io {
            operation,
            kind: error.kind(),
        }
    }
}
