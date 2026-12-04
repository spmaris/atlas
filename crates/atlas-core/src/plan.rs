use std::collections::BTreeMap;

use crate::{PlanError, TensorId, TensorSpec, WeightGroup, WeightGroupId};

mod construction;
mod experts;
mod layout;
mod operation;
mod routing;

pub use operation::{
    Operation, OperationKind, PlanExclusion, PlanExclusionReason, RoutedWeightGroups,
};

#[derive(Debug)]
pub struct ModelPlan {
    name: String,
    tensors: BTreeMap<TensorId, TensorSpec>,
    weight_groups: BTreeMap<WeightGroupId, WeightGroup>,
    operations: Vec<Operation>,
    exclusions: Vec<PlanExclusion>,
    quantized_input_policy: crate::QuantizedInputPolicy,
    residual_streams: crate::ResidualStreams,
}

impl ModelPlan {
    pub fn new(
        name: impl Into<String>,
        tensors: Vec<TensorSpec>,
        weight_groups: Vec<WeightGroup>,
        operations: Vec<Operation>,
    ) -> Result<Self, PlanError> {
        Self::new_with_exclusions(name, tensors, weight_groups, operations, Vec::new())
    }

    #[must_use]
    pub const fn with_quantized_input_policy(
        mut self,
        policy: crate::QuantizedInputPolicy,
    ) -> Self {
        self.quantized_input_policy = policy;
        self
    }

    #[must_use]
    pub const fn quantized_input_policy(&self) -> crate::QuantizedInputPolicy {
        self.quantized_input_policy
    }

    #[must_use]
    pub const fn with_residual_streams(mut self, streams: crate::ResidualStreams) -> Self {
        self.residual_streams = streams;
        self
    }

    #[must_use]
    pub const fn residual_streams(&self) -> crate::ResidualStreams {
        self.residual_streams
    }

    /// Checks that every hyper-connection operation carries exactly the declared
    /// number of residual streams. Residual streams are declared after plan
    /// construction, so this cannot run inside `ModelPlan::new`.
    pub fn validate_stream_topology(&self) -> Result<(), PlanError> {
        let declared = self.residual_streams.get();
        for (operation, entry) in self.operations.iter().enumerate() {
            let plan_streams = match (entry.hyper_connection(), entry.stream_collapse()) {
                (Some(plan), _) => plan.streams(),
                (None, Some(plan)) => plan.streams(),
                (None, None) => continue,
            };
            if plan_streams != declared {
                return Err(PlanError::HyperConnection {
                    operation,
                    source: crate::HyperConnectionPlanError::StreamTopology {
                        plan: plan_streams,
                        declared,
                    },
                });
            }
        }
        Ok(())
    }

    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }
    pub fn tensors(&self) -> impl ExactSizeIterator<Item = &TensorSpec> {
        self.tensors.values()
    }
    #[must_use]
    pub fn tensor(&self, id: TensorId) -> Option<&TensorSpec> {
        self.tensors.get(&id)
    }
    pub fn weight_groups(&self) -> impl ExactSizeIterator<Item = &WeightGroup> {
        self.weight_groups.values()
    }
    #[must_use]
    pub fn weight_group(&self, id: WeightGroupId) -> Option<&WeightGroup> {
        self.weight_groups.get(&id)
    }
    #[must_use]
    pub fn operations(&self) -> &[Operation] {
        &self.operations
    }
    #[must_use]
    pub fn exclusions(&self) -> &[PlanExclusion] {
        &self.exclusions
    }
}
