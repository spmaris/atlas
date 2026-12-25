//! The model families the CLI can drive and everything that differs between
//! them: detection, config and plan loading, tokenizer, prompt layout and the
//! context limit.

use std::path::Path;

use atlas_checkpoint::CheckpointIndex;
use atlas_core::{DynamicBlockFp8Ue8m0Policy, ModelPlan, OutputRounding, QuantizedInputPolicy};
use atlas_models::{
    ModelAdapter,
    deepseek_v4::{DeepSeekV4FlashAdapter, DeepSeekV4FlashConfig},
    deepseek_v41::{DeepSeekV41Adapter, DeepSeekV41Config, is_excluded_tensor},
    qwen4::{Qwen4Adapter, Qwen4Config},
};
use atlas_tokenizer::{ChatFormat, ChatRenderOptions, ThinkingMode, Tokenizer};
use serde::Deserialize;

use crate::{
    chat::args::ChatNumerics,
    chat::capacity,
    cli,
    error::CliError,
    gguf_model::{self, ModelFiles},
};

#[cfg(test)]
mod tests;

const DEEPSEEK_MODEL_TYPE: &str = "deepseek_v4";
const DEEPSEEK_V41_MODEL_TYPE: &str = "deepseek_v41";
const QWEN4_MODEL_TYPE: &str = "qwen4_moe";

/// Upstream DeepSeek QAT: 1x128 activation blocks, 1x64 KV non-RoPE blocks, BF16 sublayer outputs.
const DEEPSEEK_QAT_ACTIVATION_BLOCK: u32 = 128;
const DEEPSEEK_QAT_KV_BLOCK: u32 = 64;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ModelFamily {
    DeepSeekV4,
    /// The text model; the vision tower and the drafter are left out.
    DeepSeekV41,
    Qwen4,
}

/// The family constants the rest of the CLI reads instead of hard-coding one model.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct FamilyDescription {
    pub name: &'static str,
    /// Tokenizer file, relative to the checkpoint directory.
    pub tokenizer_file: &'static str,
    pub chat_format: ChatFormat,
    pub thinking_mode: ThinkingMode,
    /// `(activation block, KV block)` of the family's QAT numerics, if it has
    /// any that its config does not name itself.
    pub qat_blocks: Option<(u32, u32)>,
}

#[derive(Deserialize)]
struct ConfigProbe {
    #[serde(default)]
    model_type: Option<String>,
}

impl ModelFamily {
    /// Decides the family from the `model_type` of `<root>/config.json`, or from
    /// the architecture if `root` is a GGUF file.
    pub fn detect<'a>(files: impl Into<ModelFiles<'a>>) -> Result<Self, CliError> {
        let files = files.into();
        if gguf_model::is_gguf(files.checkpoint) {
            return gguf_model::detect(files);
        }
        let root = match files.without_tables() {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        let path = root.join("config.json");
        let probe = match cli::read_config::<ConfigProbe>(&path) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        match probe.model_type.as_deref().and_then(Self::from_model_type) {
            Some(family) => Ok(family),
            None => Err(CliError::UnknownModelFamily {
                path,
                model_type: probe.model_type,
            }),
        }
    }

    fn from_model_type(model_type: &str) -> Option<Self> {
        match model_type {
            DEEPSEEK_MODEL_TYPE => Some(Self::DeepSeekV4),
            DEEPSEEK_V41_MODEL_TYPE => Some(Self::DeepSeekV41),
            QWEN4_MODEL_TYPE => Some(Self::Qwen4),
            _ => None,
        }
    }

    pub const fn description(self) -> FamilyDescription {
        match self {
            Self::DeepSeekV4 => FamilyDescription {
                name: "DeepSeek-V4-Flash",
                tokenizer_file: "tokenizer.json",
                chat_format: ChatFormat::DeepSeekV4,
                thinking_mode: ThinkingMode::Chat,
                qat_blocks: Some((DEEPSEEK_QAT_ACTIVATION_BLOCK, DEEPSEEK_QAT_KV_BLOCK)),
            },
            Self::DeepSeekV41 => FamilyDescription {
                name: "DeepSeek-V4.1-Flash",
                tokenizer_file: "tokenizer.json",
                chat_format: ChatFormat::DeepSeekV41,
                thinking_mode: ThinkingMode::Chat,
                qat_blocks: None,
            },
            Self::Qwen4 => FamilyDescription {
                name: "Qwen4",
                tokenizer_file: "tokenizer-compat/tokenizer.json",
                chat_format: ChatFormat::ChatMl,
                thinking_mode: ThinkingMode::Chat,
                qat_blocks: None,
            },
        }
    }

    pub fn render_options(self) -> ChatRenderOptions {
        let description = self.description();
        ChatRenderOptions {
            format: description.chat_format,
            thinking_mode: description.thinking_mode,
            ..ChatRenderOptions::default()
        }
    }

    pub fn context_rows<'a>(
        self,
        files: impl Into<ModelFiles<'a>>,
        requested: Option<u64>,
    ) -> Result<u64, CliError> {
        let files = files.into();
        let root = files.checkpoint;
        let limit = match self {
            Self::DeepSeekV4 => None,
            Self::DeepSeekV41 if gguf_model::is_gguf(root) => {
                match gguf_model::deepseek_v41_context(files) {
                    Ok(value) => Some(value),
                    Err(error) => return Err(error),
                }
            }
            Self::DeepSeekV41 => {
                match cli::read_config::<DeepSeekV41Config>(&root.join("config.json")) {
                    Ok(config) => Some(config.max_context()),
                    Err(error) => return Err(error),
                }
            }
            Self::Qwen4 => match cli::read_config::<Qwen4Config>(&root.join("config.json")) {
                Ok(config) => Some(u64::from(config.max_context())),
                Err(error) => return Err(error),
            },
        };
        match (requested, limit) {
            (Some(requested), Some(limit)) if requested > limit => {
                Err(CliError::ContextBeyondModel { requested, limit })
            }
            (Some(requested), _) => Ok(requested),
            (None, Some(limit)) => Ok(capacity::CONTEXT_ROWS.min(limit)),
            (None, None) => Ok(capacity::CONTEXT_ROWS),
        }
    }

    /// The tokenizer and the id of the token that closes a reply.
    pub fn load_tokenizer<'a>(
        self,
        files: impl Into<ModelFiles<'a>>,
    ) -> Result<(Tokenizer, u32), CliError> {
        let files = files.into();
        let root = files.checkpoint;
        let description = self.description();
        let path = gguf_model::companion_directory(root).join(description.tokenizer_file);
        if gguf_model::is_gguf(root) && !path.is_file() {
            return Err(CliError::MissingGgufTokenizer { path });
        }
        let tokenizer = match Tokenizer::from_file(&path) {
            Ok(value) => value,
            Err(source) => return Err(CliError::Tokenizer(source)),
        };
        if self == Self::DeepSeekV41 && gguf_model::is_gguf(root) {
            match gguf_model::check_token_classes(files, &tokenizer) {
                Ok(()) => {}
                Err(error) => return Err(error),
            }
        }
        let stop_text = match description.chat_format.stop_tokens().first() {
            Some(value) => *value,
            None => return Err(CliError::MissingStopToken),
        };
        match tokenizer.token_id(stop_text) {
            Some(stop_token) => Ok((tokenizer, stop_token)),
            None => Err(CliError::MissingStopToken),
        }
    }

    /// Builds the plan from `<root>/config.json` and the checkpoint index, or
    /// from the GGUF file `root`.
    pub fn load_plan<'a>(
        self,
        files: impl Into<ModelFiles<'a>>,
        numerics: ChatNumerics,
    ) -> Result<(CheckpointIndex, ModelPlan), CliError> {
        let files = files.into();
        let root = files.checkpoint;
        let config_path = root.join("config.json");
        let (checkpoint, plan) = match self {
            Self::DeepSeekV41 => return load_deepseek_v41(files, numerics),
            Self::DeepSeekV4 if gguf_model::is_gguf(root) => {
                match gguf_model::load_deepseek_v4(root, None) {
                    Ok(value) => value,
                    Err(error) => return Err(error),
                }
            }
            Self::DeepSeekV4 => match cli::read_config::<DeepSeekV4FlashConfig>(&config_path) {
                Ok(config) => match open_index(root) {
                    Ok(checkpoint) => match DeepSeekV4FlashAdapter.build_plan(&config, &checkpoint)
                    {
                        Ok(plan) => (checkpoint, plan),
                        Err(source) => return Err(CliError::Model(source)),
                    },
                    Err(error) => return Err(error),
                },
                Err(error) => return Err(error),
            },
            Self::Qwen4 => match cli::read_config::<Qwen4Config>(&config_path) {
                Ok(config) => match open_index(root) {
                    Ok(checkpoint) => match Qwen4Adapter.build_plan(&config, &checkpoint) {
                        Ok(plan) => (checkpoint, plan),
                        Err(source) => return Err(CliError::Model(source)),
                    },
                    Err(error) => return Err(error),
                },
                Err(error) => return Err(error),
            },
        };
        match numerics {
            ChatNumerics::F32 => Ok((checkpoint, plan)),
            ChatNumerics::Qat => self.with_qat(checkpoint, plan),
        }
    }

    fn with_qat(
        self,
        checkpoint: CheckpointIndex,
        plan: ModelPlan,
    ) -> Result<(CheckpointIndex, ModelPlan), CliError> {
        let description = self.description();
        let (activation_block, kv_block) = match description.qat_blocks {
            Some(value) => value,
            None => {
                return Err(CliError::QatUnsupported {
                    model: description.name,
                });
            }
        };
        match DynamicBlockFp8Ue8m0Policy::new(activation_block, kv_block, OutputRounding::Bf16) {
            Ok(policy) => Ok((
                checkpoint,
                plan.with_quantized_input_policy(QuantizedInputPolicy::DynamicBlockFp8Ue8m0(
                    policy,
                )),
            )),
            Err(source) => Err(CliError::Numerics(source)),
        }
    }
}

fn open_index(root: &Path) -> Result<CheckpointIndex, CliError> {
    cli::open_checkpoint(&root.join("model.safetensors.index.json"))
}

/// Shards that hold only tensors of the vision tower or the drafter may be
/// missing.
fn open_deepseek_v41_directory(
    root: &Path,
) -> Result<(DeepSeekV41Config, CheckpointIndex, ModelPlan), CliError> {
    let config = match cli::read_config::<DeepSeekV41Config>(&root.join("config.json")) {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    let manifest = root.join("model.safetensors.index.json");
    let checkpoint = match cli::open_checkpoint_with_absent(&manifest, is_excluded_tensor) {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    match DeepSeekV41Adapter.build_plan(&config, &checkpoint) {
        Ok(plan) => Ok((config, checkpoint, plan)),
        Err(source) => Err(CliError::Model(source)),
    }
}

/// The config names the blocks of the quantisers.
fn load_deepseek_v41(
    files: ModelFiles<'_>,
    numerics: ChatNumerics,
) -> Result<(CheckpointIndex, ModelPlan), CliError> {
    let opened = if gguf_model::is_gguf(files.checkpoint) {
        gguf_model::load_deepseek_v41(files, None)
    } else {
        open_deepseek_v41_directory(files.checkpoint)
    };
    let (config, checkpoint, plan) = match opened {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    match numerics {
        ChatNumerics::F32 => Ok((checkpoint, plan)),
        ChatNumerics::Qat => match config.quantized_input_policy() {
            Ok(policy) => Ok((
                checkpoint,
                plan.with_quantized_input_policy(QuantizedInputPolicy::DynamicBlockFp8Ue8m0(
                    policy,
                )),
            )),
            Err(source) => Err(CliError::Numerics(source)),
        },
    }
}
