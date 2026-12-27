use std::collections::{BTreeMap, BTreeSet};

use crate::{PlanError, TensorId, TensorSpec, WeightGroup, WeightGroupId};

mod construction;
mod draft;
mod experts;
mod layout;
mod low_rank;
mod mixers;
mod operation;
mod routing;
mod shared_attention;

pub use operation::{
    Operation, OperationKind, PlanExclusion, PlanExclusionReason, RoutedWeightGroups,
};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Segment {
    Trunk,
    Draft,
}

#[derive(Debug)]
pub struct ModelPlan {
    name: String,
    tensors: BTreeMap<TensorId, TensorSpec>,
    weight_groups: BTreeMap<WeightGroupId, WeightGroup>,
    operations: Vec<Operation>,
    trunk_len: usize,
    draft_groups: BTreeSet<WeightGroupId>,
    exclusions: Vec<PlanExclusion>,
    excluded_tokens: Vec<crate::TokenId>,
    quantized_input_policy: crate::QuantizedInputPolicy,
    activation_precision: crate::ActivationPrecision,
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
    pub const fn with_activation_precision(
        mut self,
        precision: crate::ActivationPrecision,
    ) -> Self {
        self.activation_precision = precision;
        self
    }
    #[must_use]
    pub const fn activation_precision(&self) -> crate::ActivationPrecision {
        self.activation_precision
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
        for (operation, entry) in self.walk_operations().iter().enumerate() {
            let plan_streams = match (
                entry.hyper_connection(),
                entry.stream_collapse(),
                entry.low_rank_hyper_connection(),
                entry.carried_stream_collapse(),
                entry.engram(),
            ) {
                (Some(plan), _, _, _, _) => plan.streams(),
                (None, Some(plan), _, _, _) => plan.streams(),
                (None, None, Some(plan), _, _) => plan.streams(),
                (None, None, None, Some(plan), _) => plan.streams(),
                (None, None, None, None, Some(plan)) => plan.streams(),
                (None, None, None, None, None) => continue,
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
    /// Whether the plan's routed groups hold packed 4-bit expert matrices.
    #[must_use]
    pub fn holds_packed_experts(&self) -> bool {
        self.weight_groups().any(|group| {
            group
                .members()
                .any(|member| member.role() == crate::TensorRole::ExpertGateUpTensorScale)
        })
    }
    /// Whether experts move between the checkpoint, the host and the device
    /// while the model runs: there are routed groups, and they are not packed
    /// ones, which all stay resident.
    #[must_use]
    pub fn pages_experts(&self) -> bool {
        !self.holds_packed_experts()
            && self
                .operations()
                .iter()
                .any(|operation| operation.routed_weight_groups().is_some())
    }
    #[must_use]
    pub fn operations(&self) -> &[Operation] {
        &self.operations[..self.trunk_len]
    }
    #[must_use]
    pub fn draft_operations(&self) -> &[Operation] {
        &self.operations[self.trunk_len..]
    }
    /// The trunk operations followed by the draft operations; draft operation
    /// `i` has global index `trunk_len + i`.
    #[must_use]
    pub fn walk_operations(&self) -> &[Operation] {
        &self.operations
    }
    #[must_use]
    pub const fn trunk_len(&self) -> usize {
        self.trunk_len
    }
    #[must_use]
    pub fn has_draft(&self) -> bool {
        self.operations.len() > self.trunk_len
    }
    /// Groups only the draft segment references.
    #[must_use]
    pub const fn draft_weight_groups(&self) -> &BTreeSet<WeightGroupId> {
        &self.draft_groups
    }
    #[must_use]
    pub fn is_draft_group(&self, id: WeightGroupId) -> bool {
        self.draft_groups.contains(&id)
    }
    #[must_use]
    pub fn exclusions(&self) -> &[PlanExclusion] {
        &self.exclusions
    }
    /// Declares input tokens whose meaning lies outside the plan, such as the
    /// placeholders of a modality it excludes.
    #[must_use]
    pub fn with_excluded_tokens(mut self, tokens: Vec<crate::TokenId>) -> Self {
        self.excluded_tokens = tokens;
        self
    }
    #[must_use]
    pub fn excluded_tokens(&self) -> &[crate::TokenId] {
        &self.excluded_tokens
    }
}
