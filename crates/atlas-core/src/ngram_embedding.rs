use std::collections::{BTreeMap, BTreeSet};

use thiserror::Error;

use crate::{
    StoredDType, TensorId, TensorRole, TensorSpec, WeightGroup,
    role_check::{FLOAT_DTYPES, FLOAT_OR_ROW_INT8, check_roles},
};

#[derive(Clone, Debug, Error, Eq, PartialEq)]
pub enum NgramPlanError {
    #[error(
        "n-gram geometry must be nonzero, the heads times the row width must equal the embedding width, and the n-gram size must be at least two"
    )]
    Geometry,
    #[error(
        "Engram geometry must be nonzero, with one bucket range per n-gram size and head and whole scale blocks per row"
    )]
    EngramGeometry,
    #[error(
        "Engram needs one positive hash multiplier per token of its largest n-gram, small enough for every token class"
    )]
    EngramMultipliers,
    #[error("n-gram epsilon must be finite and positive")]
    Epsilon,
    #[error("n-gram operation requires its plan and one matching n-gram weight group")]
    WeightGroup,
    #[error("n-gram plan names no table shard")]
    MissingTable,
    #[error(
        "n-gram table shard {tensor:?} is unknown, repeated, mis-shaped or inside a weight group"
    )]
    TableTensor { tensor: TensorId },
    #[error("n-gram role {role:?} is missing, repeated, unknown or has an invalid shape or dtype")]
    TensorRole { role: TensorRole },
}

/// Per-layer n-gram (PLE) embedding: hashed table rows for the last
/// `ngram_size` tokens are projected, gated per stream against the current
/// state, convolved with a dilated causal conv (dilation `ngram_size`) and
/// added to every stream. The table shards are plan tensors addressed by row
/// range and belong to no weight group, so they are never made resident.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct NgramEmbeddingPlan {
    streams: u32,
    hidden: u64,
    embed_dim: u64,
    ngram_size: u32,
    heads: u32,
    row_width: u64,
    conv_kernel: u32,
    eos_token: u32,
    epsilon_bits: u32,
    shard_rows: u64,
    tables: Vec<TensorId>,
}

impl NgramEmbeddingPlan {
    #[allow(
        clippy::too_many_arguments,
        reason = "the plan is the explicit, validated geometry of one operation"
    )]
    pub fn new(
        streams: u32,
        hidden: u64,
        embed_dim: u64,
        ngram_size: u32,
        heads: u32,
        row_width: u64,
        conv_kernel: u32,
        eos_token: u32,
        epsilon: f32,
        shard_rows: u64,
        tables: Vec<TensorId>,
    ) -> Result<Self, NgramPlanError> {
        let geometry_ok = streams != 0
            && hidden != 0
            && embed_dim != 0
            && ngram_size >= 2
            && heads != 0
            && row_width != 0
            && conv_kernel != 0
            && shard_rows != 0
            && u64::from(heads).checked_mul(row_width) == Some(embed_dim)
            && u64::from(streams)
                .checked_mul(hidden)
                .and_then(|width| width.checked_mul(embed_dim))
                .and_then(|elements| elements.checked_mul(4))
                .is_some();
        if !geometry_ok {
            return Err(NgramPlanError::Geometry);
        }
        if !epsilon.is_finite() || epsilon <= 0. {
            return Err(NgramPlanError::Epsilon);
        }
        if tables.is_empty() {
            return Err(NgramPlanError::MissingTable);
        }
        Ok(Self {
            streams,
            hidden,
            embed_dim,
            ngram_size,
            heads,
            row_width,
            conv_kernel,
            eos_token,
            epsilon_bits: epsilon.to_bits(),
            shard_rows,
            tables,
        })
    }

    #[must_use]
    pub const fn streams(&self) -> u32 {
        self.streams
    }
    #[must_use]
    pub const fn hidden_size(&self) -> u64 {
        self.hidden
    }
    #[must_use]
    pub const fn embed_dim(&self) -> u64 {
        self.embed_dim
    }
    #[must_use]
    pub const fn ngram_size(&self) -> u32 {
        self.ngram_size
    }
    #[must_use]
    pub const fn heads(&self) -> u32 {
        self.heads
    }
    #[must_use]
    pub const fn row_width(&self) -> u64 {
        self.row_width
    }
    #[must_use]
    pub const fn conv_kernel(&self) -> u32 {
        self.conv_kernel
    }
    /// Convolution dilation: the n-gram size.
    #[must_use]
    pub const fn dilation(&self) -> u32 {
        self.ngram_size
    }
    /// Token that pads the id history before the first token.
    #[must_use]
    pub const fn eos_token(&self) -> u32 {
        self.eos_token
    }
    #[must_use]
    pub const fn epsilon(&self) -> f32 {
        f32::from_bits(self.epsilon_bits)
    }
    #[must_use]
    pub const fn shard_rows(&self) -> u64 {
        self.shard_rows
    }
    #[must_use]
    pub fn tables(&self) -> &[TensorId] {
        &self.tables
    }
    #[must_use]
    pub const fn stream_features(&self) -> u64 {
        self.streams as u64 * self.hidden
    }
    /// Rows of ids kept across tokens: `(conv_kernel - 1) * dilation` conv
    /// inputs of `stream_features` each.
    #[must_use]
    pub const fn conv_history_elements(&self) -> u64 {
        (self.conv_kernel as u64 - 1) * self.ngram_size as u64 * self.stream_features()
    }

    pub(crate) fn validate_tables(
        &self,
        groups: &BTreeMap<crate::WeightGroupId, WeightGroup>,
        tensors: &BTreeMap<TensorId, TensorSpec>,
    ) -> Result<(), NgramPlanError> {
        let grouped: BTreeSet<TensorId> = groups.values().flat_map(WeightGroup::tensors).collect();
        let mut seen = BTreeSet::new();
        for table in &self.tables {
            let valid = match tensors.get(table) {
                Some(spec) => {
                    spec.quantization().is_none()
                        && spec.packed_layout().is_none()
                        && spec.stored_dtype() == StoredDType::Bf16
                        && spec.shape() == [self.shard_rows, self.row_width]
                }
                None => false,
            };
            if !valid || grouped.contains(table) || !seen.insert(*table) {
                return Err(NgramPlanError::TableTensor { tensor: *table });
            }
        }
        Ok(())
    }

    pub(crate) fn validate_group(
        &self,
        group: &WeightGroup,
        tensors: &BTreeMap<TensorId, TensorSpec>,
    ) -> Result<(), NgramPlanError> {
        let width = self.stream_features();
        let heads = u64::from(self.heads);
        let index = &[StoredDType::I64][..];
        let required = [
            (
                TensorRole::NgramConvWeight,
                vec![width, 1, u64::from(self.conv_kernel)],
                FLOAT_DTYPES,
            ),
            (
                TensorRole::NgramKeyProjectionWeight,
                vec![width, self.embed_dim],
                FLOAT_OR_ROW_INT8,
            ),
            (
                TensorRole::NgramValueProjectionWeight,
                vec![self.hidden, self.embed_dim],
                FLOAT_OR_ROW_INT8,
            ),
            (
                TensorRole::NgramConvNormalization,
                vec![width],
                FLOAT_DTYPES,
            ),
            (TensorRole::NgramKeyNormalization, vec![width], FLOAT_DTYPES),
            (
                TensorRole::NgramQueryNormalization,
                vec![width],
                FLOAT_DTYPES,
            ),
            (
                TensorRole::NgramMultipliers,
                vec![u64::from(self.ngram_size)],
                index,
            ),
            (TensorRole::NgramHeadOffsets, vec![heads], index),
            (TensorRole::NgramHeadVocabularySizes, vec![heads], index),
        ];
        match check_roles(group, tensors, &required, &[]) {
            Ok(()) => Ok(()),
            Err(role) => Err(NgramPlanError::TensorRole { role }),
        }
    }
}
