use std::collections::BTreeMap;

use crate::{
    AttentionPlanError, TensorId, TensorRole, TensorSpec, WeightGroup,
    role_check::{FLOAT_DTYPES, check_roles},
};

/// Grouped-query attention with a sigmoid output gate packed into the query
/// projection (rows per head: query then gate), per-head RMS norms on query
/// and key, rotate-half RoPE on the first `rotary_dim` dimensions and
/// `head_dim^-0.5` score scaling. Every causal key within `max_context` is
/// attended (the indexer, whose tensors may sit in the group, selects all of
/// them at that budget).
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
        })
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
                FLOAT_DTYPES,
            ),
            (
                TensorRole::AttentionKeyWeight,
                vec![kv * dim, self.hidden],
                FLOAT_DTYPES,
            ),
            (
                TensorRole::AttentionValueWeight,
                vec![kv * dim, self.hidden],
                FLOAT_DTYPES,
            ),
            (
                TensorRole::AttentionOutputWeight,
                vec![self.hidden, heads * dim],
                FLOAT_DTYPES,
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
        // Indexer tensors are carried but never executed; their geometry is
        // the checkpoint's own, so only the role set and dtype are bound.
        let mut optional = Vec::new();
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
        match check_roles(group, tensors, &required, &optional) {
            Ok(()) => Ok(()),
            Err(role) => Err(AttentionPlanError::GroupedTensorRole { role }),
        }
    }
}
