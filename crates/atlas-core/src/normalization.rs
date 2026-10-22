use crate::{StoredDType, TensorRole, TensorSpec};
use thiserror::Error;

#[derive(Clone, Debug, Error, Eq, PartialEq)]
pub enum NormalizationPlanError {
    #[error("normalization hidden width is zero or byte geometry overflows")]
    Geometry,
    #[error("RMS normalization epsilon must be finite and positive")]
    Epsilon,
    #[error(
        "final normalization operation requires one normalization weight group with a valid weight tensor"
    )]
    Contract,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum NormalizationPlan {
    Rms(RmsNormalizationPlan),
    Unsupported,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RmsNormalizationPlan {
    hidden_size: u64,
    epsilon_bits: u32,
}

impl RmsNormalizationPlan {
    pub fn new(hidden_size: u64, epsilon: f32) -> Result<Self, NormalizationPlanError> {
        if hidden_size == 0 || hidden_size.checked_mul(4).is_none() {
            return Err(NormalizationPlanError::Geometry);
        }
        if !epsilon.is_finite() || epsilon <= 0. {
            return Err(NormalizationPlanError::Epsilon);
        }
        Ok(Self {
            hidden_size,
            epsilon_bits: epsilon.to_bits(),
        })
    }

    #[must_use]
    pub const fn hidden_size(self) -> u64 {
        self.hidden_size
    }

    #[must_use]
    pub const fn epsilon(self) -> f32 {
        f32::from_bits(self.epsilon_bits)
    }

    pub fn validate_weight(
        self,
        role: TensorRole,
        tensor: &TensorSpec,
    ) -> Result<(), NormalizationPlanError> {
        if role != TensorRole::Normalization
            || tensor.shape() != [self.hidden_size]
            || !matches!(tensor.stored_dtype(), StoredDType::F32 | StoredDType::Bf16)
            || tensor.quantization().is_some()
            || tensor.packed_layout().is_some()
        {
            return Err(NormalizationPlanError::Contract);
        }
        Ok(())
    }
}
