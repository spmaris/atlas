use std::collections::{BTreeMap, BTreeSet};

use super::experts::{validate_expert_operation, validate_expert_roles};
use super::layout::{
    validate_dense_attention, validate_latent_attention, validate_packed_layout,
    validate_quantization, validate_rms_normalization,
};
use super::mixers::{validate_grouped_attention, validate_ngram, validate_token_mix};
use super::routing::{
    ScoredRouter, validate_dense_routing, validate_scored_routing, validate_stream_operation,
};
use super::{ModelPlan, Operation, OperationKind, PlanExclusion};
use crate::{PlanError, TensorId, TensorSpec, WeightGroup, WeightGroupKind};

impl ModelPlan {
    pub fn new_with_exclusions(
        name: impl Into<String>,
        tensors: Vec<TensorSpec>,
        weight_groups: Vec<WeightGroup>,
        operations: Vec<Operation>,
        exclusions: Vec<PlanExclusion>,
    ) -> Result<Self, PlanError> {
        let mut indexed_tensors: BTreeMap<TensorId, TensorSpec> = BTreeMap::new();
        let mut tensor_names = BTreeSet::new();
        for tensor in tensors {
            let id = tensor.id();
            if !tensor_names.insert(tensor.name().to_owned()) {
                return Err(PlanError::DuplicateTensorName {
                    name: tensor.name().to_owned(),
                });
            }
            if let Some(first) = indexed_tensors.get(&id) {
                if first.name() == tensor.name() {
                    return Err(PlanError::DuplicateTensor { id });
                }
                return Err(PlanError::TensorIdCollision {
                    id,
                    first_name: first.name().to_owned(),
                    second_name: tensor.name().to_owned(),
                });
            }
            indexed_tensors.insert(id, tensor);
        }
        for tensor in indexed_tensors.values() {
            match validate_packed_layout(tensor) {
                Ok(()) => {}
                Err(error) => return Err(error),
            }
            match validate_quantization(tensor, &indexed_tensors) {
                Ok(()) => {}
                Err(error) => return Err(error),
            }
        }
        let mut indexed_groups = BTreeMap::new();
        for group in weight_groups {
            let group_id = group.id();
            for member in group.members() {
                let tensor = member.tensor();
                let spec = match indexed_tensors.get(&tensor) {
                    Some(value) => value,
                    None => {
                        return Err(PlanError::UnknownTensor {
                            group: group_id,
                            tensor,
                        });
                    }
                };
                match member.resolve(spec) {
                    Ok(_) => {}
                    Err(source) => {
                        return Err(PlanError::InvalidMember {
                            group: group_id,
                            tensor,
                            source,
                        });
                    }
                }
            }
            match group.kind() {
                WeightGroupKind::Expert { .. } => {
                    match validate_expert_roles(&group, &indexed_tensors) {
                        Ok(()) => {}
                        Err(error) => return Err(error),
                    }
                }
                WeightGroupKind::Embedding
                | WeightGroupKind::Attention { .. }
                | WeightGroupKind::Router { .. }
                | WeightGroupKind::SharedExpert { .. }
                | WeightGroupKind::FeedForwardAuxiliary { .. }
                | WeightGroupKind::HyperConnection { .. }
                | WeightGroupKind::StreamCollapse
                | WeightGroupKind::Normalization
                | WeightGroupKind::LanguageModelHead
                | WeightGroupKind::TokenMixer { .. }
                | WeightGroupKind::NgramEmbedding { .. } => {}
            }
            if indexed_groups.insert(group_id, group).is_some() {
                return Err(PlanError::DuplicateWeightGroup { id: group_id });
            }
        }
        for (operation_index, operation) in operations.iter().enumerate() {
            if let Some(crate::RoutingPlan::Dense(metadata)) = operation.routing() {
                match validate_dense_routing(
                    operation,
                    metadata,
                    &operations,
                    &indexed_groups,
                    &indexed_tensors,
                ) {
                    Ok(()) => {}
                    Err(source) => {
                        return Err(PlanError::Routing {
                            operation: operation_index,
                            source,
                        });
                    }
                }
            }
            let scored_router = match operation.routing() {
                Some(crate::RoutingPlan::Scored(metadata)) => Some(ScoredRouter {
                    hidden: metadata.hidden_size(),
                    candidates: metadata.candidates(),
                    top_k: metadata.top_k(),
                    selection_bias: metadata.selection_bias(),
                    vocabulary: None,
                }),
                Some(crate::RoutingPlan::Hashed(metadata)) => Some(ScoredRouter {
                    hidden: metadata.hidden_size(),
                    candidates: metadata.candidates(),
                    top_k: metadata.top_k(),
                    selection_bias: false,
                    vocabulary: Some(metadata.vocabulary()),
                }),
                _ => None,
            };
            if let Some(router) = scored_router {
                match validate_scored_routing(
                    operation,
                    &router,
                    &operations,
                    &indexed_groups,
                    &indexed_tensors,
                ) {
                    Ok(()) => {}
                    Err(source) => {
                        return Err(PlanError::Routing {
                            operation: operation_index,
                            source,
                        });
                    }
                }
            }
            if let Some(crate::AttentionPlan::DensePrefix(metadata)) = operation.attention() {
                match validate_dense_attention(
                    operation,
                    metadata,
                    &indexed_groups,
                    &indexed_tensors,
                ) {
                    Ok(()) => {}
                    Err(source) => {
                        return Err(PlanError::Attention {
                            operation: operation_index,
                            source,
                        });
                    }
                }
            }
            if let Some(crate::AttentionPlan::LatentSink(metadata)) = operation.attention() {
                match validate_latent_attention(
                    operation,
                    metadata,
                    &indexed_groups,
                    &indexed_tensors,
                ) {
                    Ok(()) => {}
                    Err(source) => {
                        return Err(PlanError::Attention {
                            operation: operation_index,
                            source,
                        });
                    }
                }
            }
            if let Some(crate::AttentionPlan::Grouped(metadata)) = operation.attention() {
                match validate_grouped_attention(
                    operation,
                    metadata,
                    &indexed_groups,
                    &indexed_tensors,
                ) {
                    Ok(()) => {}
                    Err(source) => {
                        return Err(PlanError::Attention {
                            operation: operation_index,
                            source,
                        });
                    }
                }
            }
            if matches!(operation.kind(), OperationKind::TokenMix { .. })
                || operation.token_mix().is_some()
            {
                match validate_token_mix(operation, &indexed_groups, &indexed_tensors) {
                    Ok(()) => {}
                    Err(source) => {
                        return Err(PlanError::TokenMix {
                            operation: operation_index,
                            source,
                        });
                    }
                }
            }
            if matches!(operation.kind(), OperationKind::NgramEmbedding { .. })
                || operation.ngram_embedding().is_some()
            {
                match validate_ngram(operation, &indexed_groups, &indexed_tensors) {
                    Ok(()) => {}
                    Err(source) => {
                        return Err(PlanError::Ngram {
                            operation: operation_index,
                            source,
                        });
                    }
                }
            }
            if let Some(expert) = operation.expert_execution() {
                match validate_expert_operation(
                    operation,
                    expert,
                    &indexed_groups,
                    &indexed_tensors,
                ) {
                    Ok(()) => {}
                    Err(source) => {
                        return Err(PlanError::Expert {
                            operation: operation_index,
                            source,
                        });
                    }
                }
            }
            if let Some(crate::NormalizationPlan::Rms(metadata)) = operation.normalization() {
                match validate_rms_normalization(
                    operation,
                    metadata,
                    &indexed_groups,
                    &indexed_tensors,
                ) {
                    Ok(()) => {}
                    Err(source) => {
                        return Err(PlanError::Normalization {
                            operation: operation_index,
                            source,
                        });
                    }
                }
            }
            match validate_stream_operation(
                operation_index,
                operation,
                &operations,
                &indexed_groups,
                &indexed_tensors,
            ) {
                Ok(()) => {}
                Err(source) => {
                    return Err(PlanError::HyperConnection {
                        operation: operation_index,
                        source,
                    });
                }
            }
            let mut referenced = BTreeSet::new();
            for group in operation.required_weight_groups() {
                let weight_group = match indexed_groups.get(&group) {
                    Some(value) => value,
                    None => {
                        return Err(PlanError::UnknownWeightGroup {
                            operation: operation_index,
                            group,
                        });
                    }
                };
                if matches!(weight_group.kind(), WeightGroupKind::Expert { .. }) {
                    return Err(PlanError::ExpertGroupRequiredUnconditionally {
                        operation: operation_index,
                        group,
                    });
                }
                if !referenced.insert(group) {
                    return Err(PlanError::DuplicateOperationWeightGroup {
                        operation: operation_index,
                        group,
                    });
                }
            }
            let routed = operation.routed_weight_groups();
            match (operation.kind(), routed) {
                (OperationKind::SparseExperts { .. }, None) => {
                    return Err(PlanError::MissingRoutedWeightGroups {
                        operation: operation_index,
                    });
                }
                (OperationKind::SparseExperts { .. }, Some(_)) => {}
                (
                    OperationKind::Embedding
                    | OperationKind::Attention { .. }
                    | OperationKind::Routing { .. }
                    | OperationKind::Residual { .. }
                    | OperationKind::FinalNormalization
                    | OperationKind::LanguageModelHead
                    | OperationKind::StreamMix { .. }
                    | OperationKind::StreamCombine { .. }
                    | OperationKind::StreamCollapse
                    | OperationKind::TokenMix { .. }
                    | OperationKind::NgramEmbedding { .. },
                    Some(_),
                ) => {
                    return Err(PlanError::UnexpectedRoutedWeightGroups {
                        operation: operation_index,
                    });
                }
                (
                    OperationKind::Embedding
                    | OperationKind::Attention { .. }
                    | OperationKind::Routing { .. }
                    | OperationKind::Residual { .. }
                    | OperationKind::FinalNormalization
                    | OperationKind::LanguageModelHead
                    | OperationKind::StreamMix { .. }
                    | OperationKind::StreamCombine { .. }
                    | OperationKind::StreamCollapse
                    | OperationKind::TokenMix { .. }
                    | OperationKind::NgramEmbedding { .. },
                    None,
                ) => {}
            }
            if let Some(routed) = routed {
                let candidate_count = routed.candidates().len();
                if candidate_count == 0 {
                    return Err(PlanError::EmptyRoutedCandidates {
                        operation: operation_index,
                    });
                }
                if routed.max_active() == 0 || routed.max_active() > candidate_count {
                    return Err(PlanError::InvalidRoutedLimit {
                        operation: operation_index,
                        max_active: routed.max_active(),
                        candidates: candidate_count,
                    });
                }
                let mut previous_expert: Option<u32> = None;
                for group in routed.candidates() {
                    let weight_group = match indexed_groups.get(&group) {
                        Some(value) => value,
                        None => {
                            return Err(PlanError::UnknownWeightGroup {
                                operation: operation_index,
                                group,
                            });
                        }
                    };
                    let expert = match weight_group.kind() {
                        WeightGroupKind::Expert { expert, .. } => *expert,
                        _ => {
                            return Err(PlanError::NonExpertRoutedCandidate {
                                operation: operation_index,
                                group,
                            });
                        }
                    };
                    // Expert outputs are summed in candidate order, so the order
                    // must be the ascending expert index.
                    if let Some(previous) = previous_expert
                        && expert <= previous
                    {
                        return Err(PlanError::UnorderedRoutedCandidates {
                            operation: operation_index,
                            group,
                            expert,
                            previous,
                        });
                    }
                    previous_expert = Some(expert);
                    if !referenced.insert(group) {
                        return Err(PlanError::DuplicateOperationWeightGroup {
                            operation: operation_index,
                            group,
                        });
                    }
                }
            }
        }
        Ok(Self {
            name: name.into(),
            tensors: indexed_tensors,
            weight_groups: indexed_groups,
            operations,
            exclusions,
            quantized_input_policy: crate::QuantizedInputPolicy::NoneF32,
            activation_precision: crate::ActivationPrecision::F32,
            residual_streams: crate::ResidualStreams::SINGLE,
        })
    }
}
