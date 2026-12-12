use crate::{
    LogicalElementKind, PackedElementOrder, StoredDType, TensorRole, TensorSpec, WeightGroupId,
};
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
    #[error("declared shared expert group is not a required SharedExpert group of this layer")]
    SharedGroup,
    #[error(
        "shared expert projections must be one gate, up and down weight each, F32/BF16 or a block-scaled FP8 pair, with the declared geometry"
    )]
    SharedProjection,
}
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ExpertPlan {
    hidden: u64,
    intermediate: u64,
    clamp: u32,
    weight_source: RoutingWeightSource,
    placement: RoutingWeightPlacement,
    shared: Option<WeightGroupId>,
    fused_gate_up: bool,
    gated_shared: bool,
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
            shared: None,
            fused_gate_up: false,
            gated_shared: false,
        })
    }
    #[must_use]
    pub const fn with_shared_group(mut self, group: WeightGroupId) -> Self {
        self.shared = Some(group);
        self
    }
    /// Routed experts store gate and up as one `ExpertGateUpWeight`
    /// (`[2 * intermediate, hidden]`, gate rows first).
    #[must_use]
    pub const fn with_fused_gate_up(mut self) -> Self {
        self.fused_gate_up = true;
        self
    }
    /// The shared expert output is scaled by `sigmoid(shared_expert_gate . x)`.
    #[must_use]
    pub const fn with_gated_shared_expert(mut self) -> Self {
        self.gated_shared = true;
        self
    }
    #[must_use]
    pub const fn has_fused_gate_up(self) -> bool {
        self.fused_gate_up
    }
    #[must_use]
    pub const fn has_gated_shared_expert(self) -> bool {
        self.gated_shared
    }
    #[must_use]
    pub const fn shared_group(self) -> Option<WeightGroupId> {
        self.shared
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
            TensorRole::ExpertGateWeight | TensorRole::ExpertUpWeight if !self.fused_gate_up => {
                [self.intermediate, self.hidden]
            }
            TensorRole::ExpertGateUpWeight if self.fused_gate_up => {
                match self.intermediate.checked_mul(2) {
                    Some(rows) => [rows, self.hidden],
                    None => return Err(ExpertPlanError::Geometry),
                }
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
                    && matches!(q.block_size(), [1, 16 | 32])
                    && q.scale().is_some() =>
            {
                Ok(())
            }
            _ => Err(ExpertPlanError::Contract),
        }
    }
}
impl ExpertPlan {
    /// Validates one projection of the shared expert. Unlike a routed expert,
    /// which stores F32/BF16 or packed FP4, a shared projection is F32/BF16
    /// (no scale tensor), a block-scaled FP8 pair (`scale` is the member that
    /// carries the matching scale role) or I8 codes with an F32 scale per row.
    pub fn validate_shared_projection(
        self,
        role: TensorRole,
        weight: &TensorSpec,
        scale: Option<&TensorSpec>,
    ) -> Result<(), ExpertPlanError> {
        let shape = match role {
            TensorRole::ExpertGateWeight | TensorRole::ExpertUpWeight => {
                [self.intermediate, self.hidden]
            }
            TensorRole::ExpertDownWeight => [self.hidden, self.intermediate],
            _ => return Err(ExpertPlanError::SharedProjection),
        };
        if weight.packed_layout().is_some() || weight.shape() != shape {
            return Err(ExpertPlanError::SharedProjection);
        }
        match (weight.stored_dtype(), weight.quantization(), scale) {
            (StoredDType::F32 | StoredDType::Bf16, None, None) => Ok(()),
            (StoredDType::F8E4M3, Some(_), Some(scale)) => {
                match crate::BlockScaledFp8Pair::new(weight, scale) {
                    Ok(_) => Ok(()),
                    Err(_) => Err(ExpertPlanError::SharedProjection),
                }
            }
            (StoredDType::I8, Some(quantization), Some(scale))
                if quantization.scale() == Some(scale.id())
                    && quantization.block_size()[0] == 1
                    && u64::from(quantization.block_size()[1]) == shape[1]
                    && scale.stored_dtype() == StoredDType::F32
                    && scale.packed_layout().is_none()
                    && scale.shape() == [shape[0]] =>
            {
                Ok(())
            }
            _ => Err(ExpertPlanError::SharedProjection),
        }
    }
}
