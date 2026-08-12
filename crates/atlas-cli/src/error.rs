use std::{io, num::ParseIntError, path::PathBuf};

use thiserror::Error;

#[derive(Debug, Error)]
pub enum CliError {
    #[error("invalid command arguments")]
    Arguments(#[source] clap::Error),
    #[error("checkpoint operation failed")]
    Checkpoint(#[source] atlas_checkpoint::CheckpointError),
    #[error("model adapter failed")]
    Model(#[source] atlas_models::ModelError),
    #[error("runtime composition failed")]
    Runtime(#[source] atlas_runtime::RuntimeError),
    #[error("backend operation failed")]
    Backend(#[source] atlas_backends::BackendError),
    #[cfg(not(feature = "rocm"))]
    #[error("ROCm support was not compiled into this binary")]
    RocmFeatureDisabled,
    #[error("device selection {value} is neither 'automatic' nor an ordinal")]
    InvalidSelection {
        value: String,
        #[source]
        source: ParseIntError,
    },
    #[error(
        "device ordinal selection for --backend all requires a backend-qualified device identity such as rocm:0"
    )]
    AmbiguousOrdinalSelection,
    #[error("unknown device backend {value}; expected cpu or rocm")]
    InvalidDeviceBackend { value: String },
    #[error("DeepSeek planning requires --config with the model config.json path")]
    MissingDeepSeekConfig,
    #[error("failed to read model config {path}")]
    ConfigIo {
        path: PathBuf,
        #[source]
        source: io::Error,
    },
    #[error("failed to parse model config {path}")]
    ConfigJson {
        path: PathBuf,
        #[source]
        source: serde_json::Error,
    },
    #[error("CLI output failed")]
    Output(#[source] io::Error),
}
