use crate::{LogicalElementKind, PackedElementOrder, StoredDType, TensorRole, TensorSpec};
use thiserror::Error;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RoutingWeightSource {
    Unit,
    RawScore,
    Normalized,
}
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RoutingWeightPlacement {
    BeforeDown,
    AfterDown,
}
#[derive(Clone, Debug, Error, Eq, PartialEq)]
pub enum ExpertPlanError {
    #[error("expert dimensions are zero or byte geometry overflows")]
    Geometry,
    #[error("SiLU clamp must be finite and nonnegative (zero means unclamped)")]
    Clamp,
    #[error("expert operation, projection roles, shape or storage contract is invalid")]
    Contract,
}
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ExpertPlan {
    hidden: u64,
    intermediate: u64,
    clamp: u32,
    weight_source: RoutingWeightSource,
    placement: RoutingWeightPlacement,
}
impl ExpertPlan {
    pub fn new(
        hidden: u64,
        intermediate: u64,
        clamp: f32,
        weight_source: RoutingWeightSource,
        placement: RoutingWeightPlacement,
    ) -> Result<Self, ExpertPlanError> {
        if hidden == 0
            || intermediate == 0
            || hidden
                .checked_mul(intermediate)
                .and_then(|n| n.checked_mul(4))
                .is_none()
        {
            return Err(ExpertPlanError::Geometry);
        }
        if !clamp.is_finite() || clamp < 0. {
            return Err(ExpertPlanError::Clamp);
        }
        Ok(Self {
            hidden,
            intermediate,
            clamp: clamp.to_bits(),
            weight_source,
            placement,
        })
    }
    #[must_use]
    pub const fn hidden_size(self) -> u64 {
        self.hidden
    }
    #[must_use]
    pub const fn intermediate_size(self) -> u64 {
        self.intermediate
    }
    #[must_use]
    pub const fn clamp_limit(self) -> f32 {
        f32::from_bits(self.clamp)
    }
    #[must_use]
    pub const fn weight_source(self) -> RoutingWeightSource {
        self.weight_source
    }
    #[must_use]
    pub const fn weight_placement(self) -> RoutingWeightPlacement {
        self.placement
    }
    pub fn validate_projection(
        self,
        role: TensorRole,
        tensor: &TensorSpec,
    ) -> Result<(), ExpertPlanError> {
        let shape = match role {
            TensorRole::ExpertGateWeight | TensorRole::ExpertUpWeight => {
                [self.intermediate, self.hidden]
            }
            TensorRole::ExpertDownWeight => [self.hidden, self.intermediate],
            _ => return Err(ExpertPlanError::Contract),
        };
        if tensor.logical_shape() != shape {
            return Err(ExpertPlanError::Contract);
        }
        match (tensor.packed_layout(), tensor.quantization()) {
            (None, None)
                if matches!(tensor.stored_dtype(), StoredDType::F32 | StoredDType::Bf16) =>
            {
                Ok(())
            }
            (Some(p), Some(q))
                if matches!(tensor.stored_dtype(), StoredDType::I8 | StoredDType::U8)
                    && p.logical_element_kind() == LogicalElementKind::Float4E2M1
                    && p.packed_axis() == 1
                    && p.elements_per_storage_element() == 2
                    && p.element_order() == PackedElementOrder::LowThenHigh
                    && shape[1].is_multiple_of(2)
                    && q.block_size() == [1, 32]
                    && q.scale().is_some() =>
            {
                Ok(())
            }
            _ => Err(ExpertPlanError::Contract),
        }
    }
}
