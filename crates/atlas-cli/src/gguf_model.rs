//! Models given as a GGUF file (the first part, if it is split) in place of a
//! checkpoint directory.

use std::{
    collections::BTreeSet,
    path::{Path, PathBuf},
};

use atlas_checkpoint::{CheckpointIndex, Gguf};
use atlas_core::ModelPlan;
use atlas_models::{
    GgufSettingsError, GgufTensorMap, ModelAdapter, ModelError,
    deepseek_v4::{self, DeepSeekV4FlashAdapter, DeepSeekV4FlashConfig},
    deepseek_v41::{self, DeepSeekV41Adapter, DeepSeekV41Config},
};
use atlas_tokenizer::Tokenizer;
use serde::de::DeserializeOwned;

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

/// What the user named as the model.
#[derive(Clone, Copy, Debug)]
pub struct ModelFiles<'a> {
    /// A checkpoint directory or the first part of a GGUF file.
    pub checkpoint: &'a Path,
    /// A GGUF file with the n-gram tables, in place of those of the checkpoint.
    pub tables: Option<&'a Path>,
}

impl<'a> ModelFiles<'a> {
    pub(crate) fn new(checkpoint: &'a Path, tables: Option<&'a PathBuf>) -> Self {
        Self {
            checkpoint,
            tables: tables.map(PathBuf::as_path),
        }
    }

    /// Refuses separate tables for a model that has none.
    pub(crate) fn without_tables(self) -> Result<&'a Path, CliError> {
        match self.tables {
            None => Ok(self.checkpoint),
            Some(path) => Err(CliError::SeparateTableUnsupported {
                path: path.to_path_buf(),
            }),
        }
    }
}

impl<'a> From<&'a Path> for ModelFiles<'a> {
    fn from(checkpoint: &'a Path) -> Self {
        Self::new(checkpoint, None)
    }
}

impl<'a> From<&'a PathBuf> for ModelFiles<'a> {
    fn from(checkpoint: &'a PathBuf) -> Self {
        Self::new(checkpoint, None)
    }
}

pub(crate) fn open(files: ModelFiles<'_>) -> Result<Gguf, CliError> {
    let opened = match files.tables {
        None => Gguf::open(files.checkpoint),
        Some(tables) => Gguf::open_with_replacement(files.checkpoint, tables),
    };
    match (opened, files.tables) {
        (Ok(gguf), Some(tables))
            if gguf.tensor_path(deepseek_v41::GGUF_ENGRAM_TABLES) != Some(tables) =>
        {
            Err(CliError::NotATableFile {
                path: tables.to_path_buf(),
                tensor: deepseek_v41::GGUF_ENGRAM_TABLES,
            })
        }
        (Ok(gguf), _) => Ok(gguf),
        (Err(source), _) => Err(CliError::Checkpoint(source)),
    }
}

/// Decides the family from the architecture the file names.
pub(crate) fn detect(files: ModelFiles<'_>) -> Result<ModelFamily, CliError> {
    let gguf = match open(files) {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    match gguf.metadata().architecture() {
        Some(deepseek_v4::GGUF_ARCHITECTURE) => match files.without_tables() {
            Ok(_) => Ok(ModelFamily::DeepSeekV4),
            Err(error) => Err(error),
        },
        Some(deepseek_v41::GGUF_ARCHITECTURE) => Ok(ModelFamily::DeepSeekV41),
        other => Err(CliError::UnsupportedGgufArchitecture {
            path: files.checkpoint.to_path_buf(),
            architecture: other.map(str::to_owned),
        }),
    }
}

/// Reads a configuration from the metadata with `read`, which takes the model's
/// config.json as an option. `config` is an explicit config.json; without it,
/// the one beside the file is read if the metadata is incomplete.
fn configured<C: DeserializeOwned, T>(
    path: &Path,
    config: Option<&Path>,
    read: impl Fn(Option<&C>) -> Result<T, ModelError>,
) -> Result<T, CliError> {
    let with_config = |config: &Path| match cli::read_config::<C>(config) {
        Ok(config) => read(Some(&config)).map_err(CliError::Model),
        Err(error) => Err(error),
    };
    if let Some(config) = config {
        return with_config(config);
    }
    match read(None) {
        Ok(value) => Ok(value),
        Err(error) => {
            let beside = companion_directory(path).join("config.json");
            let incomplete = matches!(
                error,
                ModelError::GgufSettings(GgufSettingsError::Missing { .. })
            );
            if incomplete && beside.is_file() {
                with_config(&beside)
            } else {
                Err(CliError::Model(error))
            }
        }
    }
}

fn warn_of_supplied_settings(keys: &BTreeSet<String>) {
    if !keys.is_empty() {
        tracing::warn!(
            ?keys,
            "GGUF metadata lacks settings; config.json supplied them"
        );
    }
}

fn index_of(
    gguf: Gguf,
    map: Result<GgufTensorMap, ModelError>,
) -> Result<CheckpointIndex, CliError> {
    let map = match map {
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
    match CheckpointIndex::from_gguf(gguf, &map.views) {
        Ok(value) => Ok(value),
        Err(source) => Err(CliError::Checkpoint(source)),
    }
}

/// Plans a DeepSeek V4 GGUF file; `config` as for [`configured`].
pub(crate) fn load_deepseek_v4(
    path: &Path,
    config: Option<&Path>,
) -> Result<(CheckpointIndex, ModelPlan), CliError> {
    let gguf = match open(path.into()) {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    let read = match configured(path, config, |config| {
        DeepSeekV4FlashConfig::from_gguf(&gguf, config)
    }) {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    warn_of_supplied_settings(&read.supplied_by_config);
    let map = deepseek_v4::map_gguf_tensors(&gguf, read.config.layers(), read.config.experts());
    let index = match index_of(gguf, map) {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    match DeepSeekV4FlashAdapter.build_plan(&read.config, &index) {
        Ok(plan) => Ok((index, plan)),
        Err(source) => Err(CliError::Model(source)),
    }
}

/// Plans a DeepSeek V4.1 GGUF file; `config` as for [`configured`].
pub(crate) fn load_deepseek_v41(
    files: ModelFiles<'_>,
    config: Option<&Path>,
) -> Result<(DeepSeekV41Config, CheckpointIndex, ModelPlan), CliError> {
    let gguf = match open(files) {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    let config = match deepseek_v41_config(files.checkpoint, &gguf, config) {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    let map = deepseek_v41::map_gguf_tensors(&gguf, &config);
    let index = match index_of(gguf, map) {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    match DeepSeekV41Adapter.build_plan(&config, &index) {
        Ok(plan) => Ok((config, index, plan)),
        Err(source) => Err(CliError::Model(source)),
    }
}

fn deepseek_v41_config(
    path: &Path,
    gguf: &Gguf,
    config: Option<&Path>,
) -> Result<DeepSeekV41Config, CliError> {
    match configured(path, config, |config| {
        DeepSeekV41Config::from_gguf(gguf, config)
    }) {
        Ok(read) => {
            warn_of_supplied_settings(&read.supplied_by_config);
            Ok(read.config)
        }
        Err(error) => Err(error),
    }
}

/// The most rows of context a DeepSeek V4.1 file allows.
pub(crate) fn deepseek_v41_context(files: ModelFiles<'_>) -> Result<u64, CliError> {
    match open(files) {
        Ok(gguf) => {
            deepseek_v41_config(files.checkpoint, &gguf, None).map(|config| config.max_context())
        }
        Err(error) => Err(error),
    }
}

/// Refuses a tokenizer whose token classes are not those the file's Engram
/// tables are hashed over. Another tokenizer.json with as many classes would
/// run and look up wrong rows.
pub(crate) fn check_token_classes(
    files: ModelFiles<'_>,
    tokenizer: &Tokenizer,
) -> Result<(), CliError> {
    let gguf = match open(files) {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    let stored = match deepseek_v41::gguf_token_classes(&gguf) {
        Ok(Some(value)) => value,
        Ok(None) => return Ok(()),
        Err(source) => return Err(CliError::Model(ModelError::GgufSettings(source))),
    };
    let vocabulary = match tokenizer.compressed_vocabulary() {
        Ok(value) => value,
        Err(source) => return Err(CliError::Tokenizer(source)),
    };
    let derived = vocabulary.class_of_token();
    let differs = stored
        .iter()
        .zip(derived)
        .position(|(stored, derived)| stored != derived);
    match differs {
        None if stored.len() == derived.len() => Ok(()),
        token => Err(CliError::GgufTokenClasses {
            token: token.unwrap_or(stored.len().min(derived.len())),
        }),
    }
}

/// Prints the parts and the tensor directory of a GGUF file.
pub(crate) fn inspect(files: ModelFiles<'_>) -> Result<(), CliError> {
    let gguf = match open(files) {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    if let Err(error) = cli::emit_line(&format!(
        "gguf={} architecture={} parts={} tensors={}",
        files.checkpoint.display(),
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
