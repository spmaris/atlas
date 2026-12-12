use std::collections::{BTreeMap, BTreeSet};

use super::construction::validate_segment;
use super::{ModelPlan, Operation, OperationKind, Segment};
use crate::{
    PlanError, StoredDType, TensorId, TensorRole, TensorSpec, WeightGroup, WeightGroupId,
    WeightGroupKind,
};

impl ModelPlan {
    /// Appends a draft segment that runs after the trunk. Its operations are
    /// validated like trunk operations, on the segment alone.
    pub fn with_draft(mut self, operations: Vec<Operation>) -> Result<Self, PlanError> {
        if self.has_draft() {
            return Err(PlanError::DuplicateDraft);
        }
        if operations.is_empty() {
            return Err(PlanError::EmptyDraft);
        }
        match validate_segment(
            &operations,
            self.trunk_len,
            Segment::Draft,
            &self.weight_groups,
            &self.tensors,
        ) {
            Ok(()) => {}
            Err(error) => return Err(error),
        }
        let trunk_groups: BTreeSet<WeightGroupId> =
            self.operations.iter().flat_map(referenced_groups).collect();
        self.draft_groups = operations
            .iter()
            .flat_map(referenced_groups)
            .filter(|id| !trunk_groups.contains(id))
            .collect();
        self.operations.extend(operations);
        Ok(self)
    }
}

fn referenced_groups(operation: &Operation) -> impl Iterator<Item = WeightGroupId> + '_ {
    operation.required_weight_groups().chain(
        operation
            .routed_weight_groups()
            .into_iter()
            .flat_map(|routed| routed.candidates()),
    )
}

pub(super) fn draft_input_valid(
    operation: &Operation,
    segment: Segment,
    groups: &BTreeMap<WeightGroupId, WeightGroup>,
    tensors: &BTreeMap<TensorId, TensorSpec>,
) -> bool {
    if segment != Segment::Draft
        || operation.kind() != &OperationKind::DraftInput
        || operation.routed_weight_groups().is_some()
    {
        return false;
    }
    let mut required = operation.required_weight_groups();
    let group = match required.next().and_then(|id| groups.get(&id)) {
        Some(group)
            if required.next().is_none() && group.kind() == &WeightGroupKind::DraftInput =>
        {
            group
        }
        _ => return false,
    };
    if group.members().len() != 4 {
        return false;
    }
    let mut seen = BTreeSet::new();
    for member in group.members() {
        let rank = match member.role() {
            TensorRole::DraftEmbeddingNormalization | TensorRole::DraftHiddenNormalization => 1,
            TensorRole::DraftEmbeddingProjection | TensorRole::DraftHiddenProjection => 2,
            _ => return false,
        };
        let tensor = match member.effective_spec(tensors) {
            Some(value) => value,
            None => return false,
        };
        if tensor.shape().len() != rank
            || !matches!(tensor.stored_dtype(), StoredDType::F32 | StoredDType::Bf16)
            || tensor.quantization().is_some()
            || tensor.packed_layout().is_some()
            || !seen.insert(member.role())
        {
            return false;
        }
    }
    true
}
