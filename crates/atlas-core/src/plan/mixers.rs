use std::collections::BTreeMap;

use super::{Operation, OperationKind};
use crate::{
    AttentionPlanError, NgramPlanError, TensorId, TensorSpec, TokenMixPlanError, WeightGroup,
    WeightGroupId, WeightGroupKind,
};

fn single_group<'a>(
    operation: &Operation,
    groups: &'a BTreeMap<WeightGroupId, WeightGroup>,
) -> Option<&'a WeightGroup> {
    if operation.routed_weight_groups().is_some() {
        return None;
    }
    let mut required = operation.required_weight_groups();
    match required.next().and_then(|id| groups.get(&id)) {
        Some(group) if required.next().is_none() => Some(group),
        _ => None,
    }
}

pub(super) fn validate_token_mix(
    operation: &Operation,
    groups: &BTreeMap<WeightGroupId, WeightGroup>,
    tensors: &BTreeMap<TensorId, TensorSpec>,
) -> Result<(), TokenMixPlanError> {
    let (layer, plan) = match (operation.kind(), operation.token_mix()) {
        (OperationKind::TokenMix { layer }, Some(plan)) => (*layer, plan),
        _ => return Err(TokenMixPlanError::WeightGroup),
    };
    match single_group(operation, groups) {
        Some(group) if group.kind() == &(WeightGroupKind::TokenMixer { layer }) => {
            plan.validate_group(group, tensors)
        }
        _ => Err(TokenMixPlanError::WeightGroup),
    }
}

pub(super) fn validate_ngram(
    operation: &Operation,
    groups: &BTreeMap<WeightGroupId, WeightGroup>,
    tensors: &BTreeMap<TensorId, TensorSpec>,
) -> Result<(), NgramPlanError> {
    let layer = match operation.kind() {
        OperationKind::NgramEmbedding { layer } => *layer,
        _ => return Err(NgramPlanError::WeightGroup),
    };
    let group = match single_group(operation, groups) {
        Some(group) if group.kind() == &(WeightGroupKind::NgramEmbedding { layer }) => group,
        _ => return Err(NgramPlanError::WeightGroup),
    };
    match (operation.ngram_embedding(), operation.engram()) {
        (Some(plan), None) => {
            match plan.validate_group(group, tensors) {
                Ok(()) => {}
                Err(error) => return Err(error),
            }
            plan.validate_tables(groups, tensors)
        }
        (None, Some(plan)) => {
            match plan.validate_group(group, tensors) {
                Ok(()) => {}
                Err(error) => return Err(error),
            }
            plan.validate_table(groups, tensors)
        }
        _ => Err(NgramPlanError::WeightGroup),
    }
}

pub(super) fn validate_grouped_attention(
    operation: &Operation,
    metadata: crate::GroupedAttentionPlan,
    groups: &BTreeMap<WeightGroupId, WeightGroup>,
    tensors: &BTreeMap<TensorId, TensorSpec>,
) -> Result<(), AttentionPlanError> {
    let layer = match operation.kind() {
        OperationKind::Attention { layer } => *layer,
        _ => return Err(AttentionPlanError::GroupedWeightGroup),
    };
    match single_group(operation, groups) {
        Some(group) if group.kind() == &(WeightGroupKind::Attention { layer }) => {
            metadata.validate_group(group, tensors)
        }
        _ => Err(AttentionPlanError::GroupedWeightGroup),
    }
}
