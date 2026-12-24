//! Models given as a GGUF file (the first part, if it is split) in place of a
//! checkpoint directory.

use std::path::{Path, PathBuf};

use atlas_checkpoint::{CheckpointIndex, Gguf};
use atlas_core::ModelPlan;
use atlas_models::{
    GgufSettingsError, ModelAdapter, ModelError,
    deepseek_v4::{
        DeepSeekV4FlashAdapter, DeepSeekV4FlashConfig, GGUF_ARCHITECTURE as DEEPSEEK_V4,
        map_gguf_tensors,
    },
};

use crate::{cli, error::CliError, model_family::ModelFamily};

pub(crate) fn is_gguf(path: &Path) -> bool {
    path.extension()
        .is_some_and(|extension| extension.eq_ignore_ascii_case("gguf"))
}

/// The directory that holds config.json and the tokenizer: the checkpoint
/// itself, or the directory of a GGUF file.
pub(crate) fn companion_directory(checkpoint: &Path) -> PathBuf {
    match checkpoint.parent() {
        Some(parent) if is_gguf(checkpoint) => parent.to_path_buf(),
        Some(_) | None => checkpoint.to_path_buf(),
    }
}

pub(crate) fn open(path: &Path) -> Result<Gguf, CliError> {
    match Gguf::open(path) {
        Ok(value) => Ok(value),
        Err(source) => Err(CliError::Checkpoint(source)),
    }
}

/// Decides the family from the architecture the file names.
pub(crate) fn detect(path: &Path) -> Result<ModelFamily, CliError> {
    let gguf = match open(path) {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    match gguf.metadata().architecture() {
        Some(DEEPSEEK_V4) => Ok(ModelFamily::DeepSeekV4),
        other => Err(CliError::UnsupportedGgufArchitecture {
            path: path.to_path_buf(),
            architecture: other.map(str::to_owned),
        }),
    }
}

/// Plans a DeepSeek V4 GGUF file. `config` is an explicit config.json; without
/// it, the one beside the file is read if the metadata is incomplete.
pub(crate) fn load_deepseek_v4(
    path: &Path,
    config: Option<&Path>,
) -> Result<(CheckpointIndex, ModelPlan), CliError> {
    let gguf = match open(path) {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    let from_metadata = match config {
        Some(config) => with_config(&gguf, config),
        None => match DeepSeekV4FlashConfig::from_gguf(&gguf, None) {
            Ok(value) => Ok(value),
            Err(error) => {
                let beside = companion_directory(path).join("config.json");
                let incomplete = matches!(
                    error,
                    ModelError::GgufSettings(GgufSettingsError::Missing { .. })
                );
                if incomplete && beside.is_file() {
                    with_config(&gguf, &beside)
                } else {
                    Err(CliError::Model(error))
                }
            }
        },
    };
    let read = match from_metadata {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    if !read.supplied_by_config.is_empty() {
        tracing::warn!(
            keys = ?read.supplied_by_config,
            "GGUF metadata lacks settings; config.json supplied them"
        );
    }
    let map = match map_gguf_tensors(&gguf, read.config.layers(), read.config.experts()) {
        Ok(value) => value,
        Err(source) => return Err(CliError::Model(source)),
    };
    if !map.unused.is_empty() {
        tracing::info!(
            count = map.unused.len(),
            tensors = ?map.unused,
            "GGUF tensors the plan does not use"
        );
    }
    let index = match CheckpointIndex::from_gguf(gguf, &map.views) {
        Ok(value) => value,
        Err(source) => return Err(CliError::Checkpoint(source)),
    };
    match DeepSeekV4FlashAdapter.build_plan(&read.config, &index) {
        Ok(plan) => Ok((index, plan)),
        Err(source) => Err(CliError::Model(source)),
    }
}

fn with_config(
    gguf: &Gguf,
    config: &Path,
) -> Result<atlas_models::deepseek_v4::GgufConfiguration, CliError> {
    let config = match cli::read_config::<DeepSeekV4FlashConfig>(config) {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    match DeepSeekV4FlashConfig::from_gguf(gguf, Some(&config)) {
        Ok(value) => Ok(value),
        Err(source) => Err(CliError::Model(source)),
    }
}

/// Prints the parts and the tensor directory of a GGUF file.
pub(crate) fn inspect(path: &Path) -> Result<(), CliError> {
    let gguf = match open(path) {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    if let Err(error) = cli::emit_line(&format!(
        "gguf={} architecture={} parts={} tensors={}",
        path.display(),
        gguf.metadata().architecture().unwrap_or("-"),
        gguf.paths().len(),
        gguf.tensors().len()
    )) {
        return Err(error);
    }
    for (name, tensor) in gguf.tensors() {
        let range = tensor.absolute_range();
        if let Err(error) = cli::emit_line(&format!(
            "{name} part={} range={}..{} type={} shape={:?}",
            tensor.part(),
            range.start,
            range.end,
            tensor.ggml_type().name(),
            tensor.shape()
        )) {
            return Err(error);
        }
    }
    Ok(())
}
