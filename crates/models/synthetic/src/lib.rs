#![allow(
    clippy::question_mark,
    reason = "Atlas requires explicit match-based Result propagation at subsystem boundaries"
)]

mod config;

pub use config::SyntheticMoeConfig;

use atlas_checkpoint::CheckpointIndex;
use atlas_core::{
    ModelPlan, Operation, OperationKind, StoredDType, TensorRole, TensorSpec, WeightGroup,
    WeightGroupId, WeightGroupKind, WeightGroupMember,
};

use atlas_model_api::{
    ModelAdapter, ModelError,
    tensor_spec::{ModelTensorDeclaration, resolve_tensor_spec},
};

pub struct SyntheticMoeAdapter;

impl ModelAdapter<SyntheticMoeConfig> for SyntheticMoeAdapter {
    fn build_plan(
        &self,
        config: &SyntheticMoeConfig,
        checkpoint: &CheckpointIndex,
    ) -> Result<ModelPlan, ModelError> {
        if let Err(error) = config.validate() {
            return Err(error);
        }
        let mut tensors = Vec::new();
        let mut groups = Vec::new();
        let mut operations = Vec::new();
        let mut next_group = 0_u64;

        let embedding_group = match append_single(
            checkpoint,
            "token_embedding.weight",
            vec![
                u64::from(config.vocabulary_size()),
                u64::from(config.hidden_size()),
            ],
            TensorRole::Weight,
            WeightGroupKind::Embedding,
            &mut next_group,
            &mut tensors,
            &mut groups,
        ) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        operations.push(Operation::new(
            OperationKind::Embedding,
            vec![embedding_group],
        ));

        for layer in 0..config.layers() {
            let hidden = u64::from(config.hidden_size());
            let metadata =
                match atlas_core::DenseAttentionPlan::new(hidden, 1, hidden, 2, 1e-5, 10000.) {
                    Ok(value) => value,
                    Err(source) => {
                        return Err(ModelError::Plan(atlas_core::PlanError::Attention {
                            operation: operations.len(),
                            source,
                        }));
                    }
                };
            let attention_group = WeightGroupId::new(next_group);
            next_group = match next_group.checked_add(1) {
                Some(value) => value,
                None => return Err(ModelError::WeightGroupIdOverflow),
            };
            let mut members = Vec::with_capacity(5);
            for (name, role) in [
                ("norm", TensorRole::Normalization),
                ("query", TensorRole::AttentionQueryWeight),
                ("key", TensorRole::AttentionKeyWeight),
                ("value", TensorRole::AttentionValueWeight),
                ("output", TensorRole::AttentionOutputWeight),
            ] {
                let tensor = match resolve_tensor_spec(
                    checkpoint,
                    ModelTensorDeclaration::new(
                        format!("layers.{layer}.attention.{name}.weight"),
                        if role == TensorRole::Normalization {
                            vec![hidden]
                        } else {
                            vec![hidden, hidden]
                        },
                        StoredDType::F32,
                        None,
                    ),
                ) {
                    Ok(value) => value,
                    Err(error) => return Err(error),
                };
                members.push(WeightGroupMember::new(tensor.id(), role));
                tensors.push(tensor);
            }
            groups.push(WeightGroup::new(
                attention_group,
                WeightGroupKind::Attention { layer },
                members,
            ));
            operations.push(Operation::with_attention(
                layer,
                attention_group,
                atlas_core::AttentionPlan::DensePrefix(metadata),
            ));

            let router_group = match append_single(
                checkpoint,
                &format!("layers.{layer}.router.weight"),
                vec![u64::from(config.experts()), u64::from(config.hidden_size())],
                TensorRole::Weight,
                WeightGroupKind::Router { layer },
                &mut next_group,
                &mut tensors,
                &mut groups,
            ) {
                Ok(value) => value,
                Err(error) => return Err(error),
            };

            let mut expert_groups = Vec::new();
            for expert in 0..config.experts() {
                let group_id = WeightGroupId::new(next_group);
                next_group = match next_group.checked_add(1) {
                    Some(value) => value,
                    None => return Err(ModelError::WeightGroupIdOverflow),
                };
                let mut members = Vec::new();
                for (projection, role) in [
                    ("gate", TensorRole::ExpertGateWeight),
                    ("up", TensorRole::ExpertUpWeight),
                    ("down", TensorRole::ExpertDownWeight),
                ] {
                    let name = format!("layers.{layer}.experts.{expert}.{projection}.weight");
                    let tensor = match resolve_tensor_spec(
                        checkpoint,
                        ModelTensorDeclaration::new(
                            name,
                            vec![
                                u64::from(config.hidden_size()),
                                u64::from(config.hidden_size()),
                            ],
                            StoredDType::F32,
                            None,
                        ),
                    ) {
                        Ok(value) => value,
                        Err(error) => return Err(error),
                    };
                    members.push(WeightGroupMember::new(tensor.id(), role));
                    tensors.push(tensor);
                }
                groups.push(WeightGroup::new(
                    group_id,
                    WeightGroupKind::Expert { layer, expert },
                    members,
                ));
                expert_groups.push(group_id);
            }
            let routing = match atlas_core::DenseRoutingPlan::new(
                hidden,
                expert_groups.clone(),
                config.top_k() as usize,
                atlas_core::RoutingNormalization::SelectedSoftmax,
            ) {
                Ok(v) => v,
                Err(source) => {
                    return Err(ModelError::Plan(atlas_core::PlanError::Routing {
                        operation: operations.len(),
                        source,
                    }));
                }
            };
            operations.push(Operation::with_routing(
                layer,
                router_group,
                atlas_core::RoutingPlan::Dense(routing),
            ));
            let expert_plan = match atlas_core::ExpertPlan::new(
                hidden,
                hidden,
                0.,
                atlas_core::RoutingWeightSource::Normalized,
                atlas_core::RoutingWeightPlacement::AfterDown,
            ) {
                Ok(v) => v,
                Err(source) => {
                    return Err(ModelError::Plan(atlas_core::PlanError::Expert {
                        operation: operations.len(),
                        source,
                    }));
                }
            };
            operations.push(
                Operation::with_routed_weights(
                    OperationKind::SparseExperts { layer },
                    Vec::new(),
                    expert_groups,
                    config.top_k() as usize,
                )
                .with_expert_execution(expert_plan),
            );
            operations.push(Operation::new(
                OperationKind::Residual { layer },
                Vec::new(),
            ));
        }

        let norm_group = match append_single(
            checkpoint,
            "final_norm.weight",
            vec![u64::from(config.hidden_size())],
            TensorRole::Normalization,
            WeightGroupKind::Normalization,
            &mut next_group,
            &mut tensors,
            &mut groups,
        ) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        let norm_plan =
            match atlas_core::RmsNormalizationPlan::new(u64::from(config.hidden_size()), 1e-5) {
                Ok(value) => value,
                Err(source) => {
                    return Err(ModelError::Plan(atlas_core::PlanError::Normalization {
                        operation: operations.len(),
                        source,
                    }));
                }
            };
        operations.push(Operation::with_normalization(
            norm_group,
            atlas_core::NormalizationPlan::Rms(norm_plan),
        ));
        let head_group = match append_single(
            checkpoint,
            "lm_head.weight",
            vec![
                u64::from(config.vocabulary_size()),
                u64::from(config.hidden_size()),
            ],
            TensorRole::Weight,
            WeightGroupKind::LanguageModelHead,
            &mut next_group,
            &mut tensors,
            &mut groups,
        ) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        operations.push(Operation::new(
            OperationKind::LanguageModelHead,
            vec![head_group],
        ));

        match ModelPlan::new("synthetic-sparse-moe", tensors, groups, operations) {
            Ok(value) => Ok(value),
            Err(source) => Err(ModelError::Plan(source)),
        }
    }
}

#[allow(
    clippy::too_many_arguments,
    reason = "the arguments keep plan mutation and weight-group identity explicit"
)]
fn append_single(
    checkpoint: &CheckpointIndex,
    name: &str,
    shape: Vec<u64>,
    role: TensorRole,
    kind: WeightGroupKind,
    next_group: &mut u64,
    tensors: &mut Vec<TensorSpec>,
    groups: &mut Vec<WeightGroup>,
) -> Result<WeightGroupId, ModelError> {
    let spec = match resolve_tensor_spec(
        checkpoint,
        ModelTensorDeclaration::new(name, shape, StoredDType::F32, None),
    ) {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    let group_id = WeightGroupId::new(*next_group);
    *next_group = match next_group.checked_add(1) {
        Some(value) => value,
        None => return Err(ModelError::WeightGroupIdOverflow),
    };
    groups.push(WeightGroup::new(
        group_id,
        kind,
        vec![WeightGroupMember::new(spec.id(), role)],
    ));
    tensors.push(spec);
    Ok(group_id)
}
