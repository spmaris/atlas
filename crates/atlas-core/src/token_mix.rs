use std::collections::BTreeMap;

use thiserror::Error;

use crate::{
    TensorId, TensorRole, TensorSpec, WeightGroup,
    role_check::{FLOAT_DTYPES, FLOAT_OR_ROW_INT8, check_roles},
};

#[derive(Clone, Debug, Error, Eq, PartialEq)]
pub enum TokenMixPlanError {
    #[error(
        "token-mix dimensions must be nonzero, value heads must be a multiple of key heads, and byte geometry must not overflow"
    )]
    Geometry,
    #[error("token-mix epsilons must be finite and positive")]
    Epsilon,
    #[error("token-mix operation requires its plan and one matching token-mixer weight group")]
    WeightGroup,
    #[error(
        "token-mix role {role:?} is missing, repeated, unknown or has an invalid shape or dtype"
    )]
    TensorRole { role: TensorRole },
}

/// Gated DeltaNet token mixer: a causal depthwise conv over the fused q/k/v
/// projection, L2-normalised q/k, a per-value-head delta-rule state
/// `[key_dim, value_dim]` and a gated per-head RMS norm on the output.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TokenMixPlan {
    hidden: u64,
    key_heads: u32,
    value_heads: u32,
    key_dim: u32,
    value_dim: u32,
    conv_kernel: u32,
    l2_eps_bits: u32,
    norm_eps_bits: u32,
}

impl TokenMixPlan {
    #[allow(
        clippy::too_many_arguments,
        reason = "the plan is the explicit, validated geometry of one operation"
    )]
    pub fn new(
        hidden: u64,
        key_heads: u32,
        value_heads: u32,
        key_dim: u32,
        value_dim: u32,
        conv_kernel: u32,
        l2_eps: f32,
        norm_eps: f32,
    ) -> Result<Self, TokenMixPlanError> {
        if hidden == 0
            || key_heads == 0
            || value_heads == 0
            || key_dim == 0
            || value_dim == 0
            || conv_kernel == 0
            || !value_heads.is_multiple_of(key_heads)
        {
            return Err(TokenMixPlanError::Geometry);
        }
        let plan = Self {
            hidden,
            key_heads,
            value_heads,
            key_dim,
            value_dim,
            conv_kernel,
            l2_eps_bits: 0,
            norm_eps_bits: 0,
        };
        let bytes = plan
            .qkv_width()
            .checked_mul(hidden)
            .and_then(|elements| elements.checked_mul(4));
        let state = u64::from(value_heads)
            .checked_mul(u64::from(key_dim))
            .and_then(|elements| elements.checked_mul(u64::from(value_dim)))
            .and_then(|elements| elements.checked_mul(4));
        if bytes.is_none() || state.is_none() {
            return Err(TokenMixPlanError::Geometry);
        }
        for eps in [l2_eps, norm_eps] {
            if !eps.is_finite() || eps <= 0. {
                return Err(TokenMixPlanError::Epsilon);
            }
        }
        Ok(Self {
            l2_eps_bits: l2_eps.to_bits(),
            norm_eps_bits: norm_eps.to_bits(),
            ..plan
        })
    }

    #[must_use]
    pub const fn hidden_size(self) -> u64 {
        self.hidden
    }
    #[must_use]
    pub const fn key_heads(self) -> u32 {
        self.key_heads
    }
    #[must_use]
    pub const fn value_heads(self) -> u32 {
        self.value_heads
    }
    #[must_use]
    pub const fn key_dim(self) -> u32 {
        self.key_dim
    }
    #[must_use]
    pub const fn value_dim(self) -> u32 {
        self.value_dim
    }
    #[must_use]
    pub const fn conv_kernel(self) -> u32 {
        self.conv_kernel
    }
    #[must_use]
    pub const fn l2_eps(self) -> f32 {
        f32::from_bits(self.l2_eps_bits)
    }
    #[must_use]
    pub const fn norm_eps(self) -> f32 {
        f32::from_bits(self.norm_eps_bits)
    }
    #[must_use]
    pub fn query_scale(self) -> f32 {
        1.0 / (self.key_dim as f32).sqrt()
    }
    #[must_use]
    pub const fn key_width(self) -> u64 {
        self.key_heads as u64 * self.key_dim as u64
    }
    #[must_use]
    pub const fn value_width(self) -> u64 {
        self.value_heads as u64 * self.value_dim as u64
    }
    #[must_use]
    pub const fn qkv_width(self) -> u64 {
        2 * self.key_width() + self.value_width()
    }
    /// f32 elements of the recurrent state matrices of all value heads.
    #[must_use]
    pub const fn state_elements(self) -> u64 {
        self.value_heads as u64 * self.key_dim as u64 * self.value_dim as u64
    }
    /// f32 elements of the conv history (`kernel - 1` past qkv rows).
    #[must_use]
    pub const fn conv_history_elements(self) -> u64 {
        self.qkv_width() * (self.conv_kernel as u64 - 1)
    }

    pub(crate) fn validate_group(
        self,
        group: &WeightGroup,
        tensors: &BTreeMap<TensorId, TensorSpec>,
    ) -> Result<(), TokenMixPlanError> {
        let heads = u64::from(self.value_heads);
        let required = [
            (
                TensorRole::LinearAttentionDecayLog,
                vec![heads],
                FLOAT_DTYPES,
            ),
            (
                TensorRole::LinearAttentionDecayBias,
                vec![heads],
                FLOAT_DTYPES,
            ),
            (
                TensorRole::LinearAttentionConvWeight,
                vec![self.qkv_width(), 1, u64::from(self.conv_kernel)],
                FLOAT_DTYPES,
            ),
            (
                TensorRole::LinearAttentionDecayInputWeight,
                vec![heads, self.hidden],
                FLOAT_DTYPES,
            ),
            (
                TensorRole::LinearAttentionBetaWeight,
                vec![heads, self.hidden],
                FLOAT_DTYPES,
            ),
            (
                TensorRole::LinearAttentionQkvWeight,
                vec![self.qkv_width(), self.hidden],
                FLOAT_OR_ROW_INT8,
            ),
            (
                TensorRole::LinearAttentionGateWeight,
                vec![self.value_width(), self.hidden],
                FLOAT_OR_ROW_INT8,
            ),
            (
                TensorRole::LinearAttentionOutputNormalization,
                vec![u64::from(self.value_dim)],
                FLOAT_DTYPES,
            ),
            (
                TensorRole::LinearAttentionOutputWeight,
                vec![self.hidden, self.value_width()],
                FLOAT_OR_ROW_INT8,
            ),
        ];
        match check_roles(group, tensors, &required, &[]) {
            Ok(()) => Ok(()),
            Err(role) => Err(TokenMixPlanError::TensorRole { role }),
        }
    }
}
