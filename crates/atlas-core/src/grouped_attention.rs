use std::collections::BTreeMap;

use crate::{
    ActivationPrecision, AttentionPlanError, TensorId, TensorRole, TensorSpec, WeightGroup,
    role_check::{FLOAT_DTYPES, FLOAT_OR_ROW_INT8, check_roles},
};

/// Grouped-query attention with a sigmoid output gate packed into the query
/// projection (rows per head: query then gate), per-head RMS norms on query
/// and key, rotate-half RoPE on the first `rotary_dim` dimensions and
/// `head_dim^-0.5` score scaling.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct GroupedAttentionPlan {
    hidden: u64,
    heads: u32,
    kv_heads: u32,
    head_dim: u32,
    rotary_dim: u32,
    epsilon_bits: u32,
    rope_base_bits: u32,
    max_context: u64,
    indexer: Option<GroupedIndexer>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct GroupedIndexer {
    pub heads: u32,
    pub head_dim: u32,
    pub ratio: u32,
    pub budget: u32,
}

impl GroupedIndexer {
    #[must_use]
    pub const fn groups(self, rows: u64) -> u64 {
        match self.ratio {
            0 => 0,
            ratio => rows.div_ceil(ratio as u64),
        }
    }

    /// Bytes of the state for `rows`: the tail `[ratio][head_dim]` F32, the pooled
    /// keys `[groups][head_dim]` as `precision` stores them, then one F32 score
    /// per group. `None` on overflow.
    #[must_use]
    pub fn state_bytes(self, rows: u64, precision: ActivationPrecision) -> Option<[u64; 3]> {
        let head_dim = u64::from(self.head_dim);
        let groups = self.groups(rows);
        let tail = u64::from(self.ratio)
            .checked_mul(head_dim)
            .and_then(|elements| elements.checked_mul(4));
        let pooled = groups
            .checked_mul(head_dim)
            .and_then(|elements| elements.checked_mul(precision.stored_bytes()));
        match (tail, pooled, groups.checked_mul(4)) {
            (Some(tail), Some(pooled), Some(scores)) => Some([tail, pooled, scores]),
            _ => None,
        }
    }

    #[must_use]
    pub const fn group_budget(self) -> u32 {
        match self.ratio {
            0 => 0,
            ratio => self.budget / ratio,
        }
    }
}

impl GroupedAttentionPlan {
    #[allow(
        clippy::too_many_arguments,
        reason = "the plan is the explicit, validated geometry of one operation"
    )]
    pub fn new(
        hidden: u64,
        heads: u32,
        kv_heads: u32,
        head_dim: u32,
        rotary_dim: u32,
        epsilon: f32,
        rope_base: f32,
        max_context: u64,
    ) -> Result<Self, AttentionPlanError> {
        if hidden == 0
            || heads == 0
            || kv_heads == 0
            || head_dim == 0
            || max_context == 0
            || !heads.is_multiple_of(kv_heads)
        {
            return Err(AttentionPlanError::GroupedGeometry);
        }
        let query_rows = u64::from(heads) * u64::from(head_dim) * 2;
        if query_rows
            .checked_mul(hidden)
            .and_then(|elements| elements.checked_mul(4))
            .is_none()
        {
            return Err(AttentionPlanError::GroupedGeometry);
        }
        if rotary_dim == 0 || !rotary_dim.is_multiple_of(2) || rotary_dim > head_dim {
            return Err(AttentionPlanError::GroupedRotary);
        }
        if !epsilon.is_finite() || epsilon <= 0. || !rope_base.is_finite() || rope_base <= 1. {
            return Err(AttentionPlanError::GroupedNumerical);
        }
        Ok(Self {
            hidden,
            heads,
            kv_heads,
            head_dim,
            rotary_dim,
            epsilon_bits: epsilon.to_bits(),
            rope_base_bits: rope_base.to_bits(),
            max_context,
            indexer: None,
        })
    }

    /// The indexer RoPE is the attention one, so `head_dim` must hold it.
    pub fn with_indexer(self, indexer: GroupedIndexer) -> Result<Self, AttentionPlanError> {
        if indexer.heads == 0
            || indexer.head_dim < self.rotary_dim
            || indexer.group_budget() == 0
            || u64::from(indexer.heads + 1)
                .checked_mul(u64::from(indexer.head_dim))
                .and_then(|rows| rows.checked_mul(self.hidden))
                .and_then(|elements| elements.checked_mul(4))
                .is_none()
        {
            return Err(AttentionPlanError::GroupedGeometry);
        }
        Ok(Self {
            indexer: Some(indexer),
            ..self
        })
    }

    #[must_use]
    pub const fn indexer(self) -> Option<GroupedIndexer> {
        self.indexer
    }

    /// Bytes of one cached row, keys or values, `[kv_heads][head_dim]` as
    /// `precision` stores them. `None` on overflow.
    #[must_use]
    pub fn cache_row_bytes(self, precision: ActivationPrecision) -> Option<u64> {
        u64::from(self.kv_heads)
            .checked_mul(u64::from(self.head_dim))
            .and_then(|elements| elements.checked_mul(precision.stored_bytes()))
    }

    #[must_use]
    pub const fn hidden_size(self) -> u64 {
        self.hidden
    }
    #[must_use]
    pub const fn heads(self) -> u32 {
        self.heads
    }
    #[must_use]
    pub const fn kv_heads(self) -> u32 {
        self.kv_heads
    }
    #[must_use]
    pub const fn head_dim(self) -> u32 {
        self.head_dim
    }
    #[must_use]
    pub const fn rotary_dim(self) -> u32 {
        self.rotary_dim
    }
    #[must_use]
    pub const fn epsilon(self) -> f32 {
        f32::from_bits(self.epsilon_bits)
    }
    #[must_use]
    pub const fn rope_base(self) -> f32 {
        f32::from_bits(self.rope_base_bits)
    }
    #[must_use]
    pub const fn max_context(self) -> u64 {
        self.max_context
    }
    #[must_use]
    pub fn score_scale(self) -> f32 {
        1.0 / (self.head_dim as f32).sqrt()
    }
    #[must_use]
    pub const fn heads_per_kv_head(self) -> u32 {
        self.heads / self.kv_heads
    }

    pub(crate) fn validate_group(
        self,
        group: &WeightGroup,
        tensors: &BTreeMap<TensorId, TensorSpec>,
    ) -> Result<(), AttentionPlanError> {
        let (heads, kv, dim) = (
            u64::from(self.heads),
            u64::from(self.kv_heads),
            u64::from(self.head_dim),
        );
        let required = [
            (
                TensorRole::AttentionGatedQueryWeight,
                vec![heads * dim * 2, self.hidden],
                FLOAT_OR_ROW_INT8,
            ),
            (
                TensorRole::AttentionKeyWeight,
                vec![kv * dim, self.hidden],
                FLOAT_OR_ROW_INT8,
            ),
            (
                TensorRole::AttentionValueWeight,
                vec![kv * dim, self.hidden],
                FLOAT_OR_ROW_INT8,
            ),
            (
                TensorRole::AttentionOutputWeight,
                vec![self.hidden, heads * dim],
                FLOAT_OR_ROW_INT8,
            ),
            (
                TensorRole::AttentionQueryHeadNormalization,
                vec![dim],
                FLOAT_DTYPES,
            ),
            (
                TensorRole::AttentionKeyHeadNormalization,
                vec![dim],
                FLOAT_DTYPES,
            ),
        ];
        let mut required = required.to_vec();
        let mut optional = Vec::new();
        match self.indexer {
            Some(ix) => {
                let (n, d) = (u64::from(ix.heads), u64::from(ix.head_dim));
                required.extend([
                    (
                        TensorRole::IndexerQueryKeyWeight,
                        vec![(n + 1) * d, self.hidden],
                        FLOAT_OR_ROW_INT8,
                    ),
                    (TensorRole::IndexerQueryNormalization, vec![d], FLOAT_DTYPES),
                    (TensorRole::IndexerKeyNormalization, vec![d], FLOAT_DTYPES),
                ]);
            }
            None => {
                for member in group.members() {
                    if matches!(
                        member.role(),
                        TensorRole::IndexerQueryKeyWeight
                            | TensorRole::IndexerQueryNormalization
                            | TensorRole::IndexerKeyNormalization
                    ) {
                        match member.effective_spec(tensors) {
                            Some(spec) => {
                                optional.push((member.role(), spec.shape().to_vec(), FLOAT_DTYPES))
                            }
                            None => {
                                return Err(AttentionPlanError::GroupedTensorRole {
                                    role: member.role(),
                                });
                            }
                        }
                    }
                }
            }
        }
        match check_roles(group, tensors, &required, &optional) {
            Ok(()) => Ok(()),
            Err(role) => Err(AttentionPlanError::GroupedTensorRole { role }),
        }
    }
}
