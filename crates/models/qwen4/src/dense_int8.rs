use std::collections::BTreeSet;

use atlas_checkpoint::CheckpointIndex;
use atlas_core::StoredDType;
use atlas_model_api::ModelError;

use crate::{Qwen4Config, Qwen4ExpertFormat, declare::Declaration};

/// Base-name suffixes of the dense matrices that may be stored as I8 codes.
const ELIGIBLE_SUFFIXES: [&str; 16] = [
    ".linear_attn.in_proj_qkv",
    ".linear_attn.in_proj_z",
    ".linear_attn.out_proj",
    ".self_attn.q_proj",
    ".self_attn.k_proj",
    ".self_attn.v_proj",
    ".self_attn.o_proj",
    ".self_attn.indexer.index_qk_proj",
    ".input_mix_weight_down",
    ".input_mix_weight_up",
    ".mlp.gate",
    ".mlp.shared_expert.gate_proj",
    ".mlp.shared_expert.up_proj",
    ".mlp.shared_expert.down_proj",
    ".ple.key_proj",
    ".ple.value_proj",
];

fn eligible(base: &str) -> bool {
    base == "lm_head"
        || ELIGIBLE_SUFFIXES
            .iter()
            .any(|suffix| base.ends_with(suffix))
}

/// The dense matrices stored as `{base}.qweight` (I8, `[rows, columns]`) and
/// `{base}.scales` (F32, `[rows]`) instead of `{base}.weight`. The default
/// selection is empty: every matrix is BF16.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct Qwen4DenseInt8 {
    bases: BTreeSet<String>,
}

impl Qwen4DenseInt8 {
    #[must_use]
    pub fn none() -> Self {
        Self::default()
    }

    /// Selects `bases`, each a tensor name without its `.weight` suffix.
    #[must_use]
    pub fn from_bases(bases: impl IntoIterator<Item = String>) -> Self {
        Self {
            bases: bases.into_iter().collect(),
        }
    }

    #[must_use]
    pub fn contains(&self, base: &str) -> bool {
        self.bases.contains(base)
    }

    /// The selected base names, in order.
    pub fn bases(&self) -> impl ExactSizeIterator<Item = &str> {
        self.bases.iter().map(String::as_str)
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.bases.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.bases.is_empty()
    }

    /// Selects every eligible matrix of `config` whose `{base}.qweight` is an
    /// I8 tensor of `checkpoint`. The scale tensor is not looked up here; its
    /// absence or a wrong shape fails inventory resolution.
    pub fn detect(config: &Qwen4Config, checkpoint: &CheckpointIndex) -> Result<Self, ModelError> {
        let declaration = match Declaration::new(config, Qwen4ExpertFormat::Bf16) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        let bases = declaration
            .entries
            .iter()
            .filter_map(|entry| entry.name().strip_suffix(".weight"))
            .filter(|base| eligible(base))
            .filter(|base| {
                checkpoint
                    .tensor_by_name(&format!("{base}.qweight"))
                    .is_some_and(|tensor| tensor.dtype() == StoredDType::I8)
            })
            .map(str::to_owned);
        Ok(Self::from_bases(bases))
    }
}
