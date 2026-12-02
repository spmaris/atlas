mod config;

pub use config::{
    DeepSeekExpertDType, DeepSeekScaleFormat, DeepSeekScoringFunction, DeepSeekV4FlashConfig,
    DeepSeekYarn,
};

use std::collections::BTreeSet;

use atlas_checkpoint::CheckpointIndex;
use atlas_core::{
    AttentionCompression, AttentionPlanError, CompressorGeometry, HashedRoutingPlan,
    HyperConnectionSite, IndexerGeometry, LatentSinkAttentionPlan, LogicalElementKind, ModelPlan,
    Operation, OperationKind, PackedElementOrder, PackedTensorLayout, PlanExclusion,
    PlanExclusionReason, QuantizationMetadata, ResidualStreams, RopePlan, RoutingScore,
    RoutingWeightNormalization, ScoredRoutingPlan, StoredDType, TensorId, TensorRole, TensorSpec,
    WeightGroup, WeightGroupId, WeightGroupKind, WeightGroupMember, YarnPlan,
};

use crate::{
    ModelAdapter, ModelError,
    tensor_spec::{ModelTensorDeclaration, resolve_tensor_spec},
};

pub struct DeepSeekV4FlashAdapter;

struct LayerGroups {
    attention_mix: WeightGroupId,
    attention: WeightGroupId,
    feed_forward_mix: WeightGroupId,
    router: WeightGroupId,
    routed_experts: Vec<WeightGroupId>,
    shared_expert: WeightGroupId,
}

impl ModelAdapter<DeepSeekV4FlashConfig> for DeepSeekV4FlashAdapter {
    fn build_plan(
        &self,
        config: &DeepSeekV4FlashConfig,
        checkpoint: &CheckpointIndex,
    ) -> Result<ModelPlan, ModelError> {
        if let Err(error) = config.validate() {
            return Err(error);
        }
        let mtp_count = match validate_mtp_namespaces(config, checkpoint) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        match (config.expert_dtype(), config.scale_format()) {
            (DeepSeekExpertDType::Fp4, Some(DeepSeekScaleFormat::Ue8m0)) => {}
            (DeepSeekExpertDType::Fp4, None) => {
                return Err(ModelError::MissingExpertQuantizationConfig);
            }
        }
        let residual_streams = match ResidualStreams::new(config.hyper_connection_multiplier()) {
            Ok(value) => value,
            Err(source) => return Err(ModelError::ResidualStreams(source)),
        };

        let mut tensors = Vec::new();
        let mut groups = Vec::new();
        let mut operations = Vec::new();
        let mut next_group = 0_u64;

        let embedding = match plain_binding(
            checkpoint,
            "embed.weight",
            vec![
                u64::from(config.vocabulary_size()),
                u64::from(config.hidden_size()),
            ],
            StoredDType::Bf16,
            TensorRole::Weight,
        ) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        let embedding_group = match append_weight_group(
            vec![embedding],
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
            let layer_groups = match append_layer_groups(
                config,
                checkpoint,
                layer,
                &mut next_group,
                &mut tensors,
                &mut groups,
            ) {
                Ok(value) => value,
                Err(error) => return Err(error),
            };
            match append_layer_operations(config, layer, layer_groups, &mut operations) {
                Ok(()) => {}
                Err(error) => return Err(error),
            }
        }

        let collapse_bindings = match stream_collapse_bindings(config, checkpoint) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        let collapse_group = match append_weight_group(
            collapse_bindings,
            WeightGroupKind::StreamCollapse,
            &mut next_group,
            &mut tensors,
            &mut groups,
        ) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        let collapse = match atlas_core::StreamCollapsePlan::new(
            config.hyper_connection_multiplier(),
            u64::from(config.hidden_size()),
            config.rms_norm_eps(),
            config.hc_eps(),
        ) {
            Ok(value) => value,
            Err(source) => {
                return Err(ModelError::Plan(atlas_core::PlanError::HyperConnection {
                    operation: operations.len(),
                    source,
                }));
            }
        };
        operations.push(Operation::with_stream_collapse(collapse_group, collapse));

        let final_norm = match plain_binding(
            checkpoint,
            "norm.weight",
            vec![u64::from(config.hidden_size())],
            StoredDType::Bf16,
            TensorRole::Normalization,
        ) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        let norm_group = match append_weight_group(
            vec![final_norm],
            WeightGroupKind::Normalization,
            &mut next_group,
            &mut tensors,
            &mut groups,
        ) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        let final_normalization = match atlas_core::RmsNormalizationPlan::new(
            u64::from(config.hidden_size()),
            config.rms_norm_eps(),
        ) {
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
            atlas_core::NormalizationPlan::Rms(final_normalization),
        ));

        let head = match head_bindings(config, checkpoint) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        let head_group = match append_weight_group(
            head,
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

        let exclusions = if mtp_count == 0 {
            Vec::new()
        } else {
            vec![PlanExclusion::new(
                "mtp.",
                mtp_count,
                PlanExclusionReason::UnsupportedExecutionScope,
            )]
        };
        match ModelPlan::new_with_exclusions(
            "deepseek-v4-flash",
            tensors,
            groups,
            operations,
            exclusions,
        ) {
            Ok(value) => Ok(value.with_residual_streams(residual_streams)),
            Err(source) => Err(ModelError::Plan(source)),
        }
    }
}

fn append_layer_groups(
    config: &DeepSeekV4FlashConfig,
    checkpoint: &CheckpointIndex,
    layer: u32,
    next_group: &mut u64,
    tensors: &mut Vec<TensorSpec>,
    groups: &mut Vec<WeightGroup>,
) -> Result<LayerGroups, ModelError> {
    let attention_mix_bindings = match hyper_connection_bindings(
        config,
        checkpoint,
        layer,
        HyperConnectionSite::Attention,
    ) {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    let attention_mix = match append_weight_group(
        attention_mix_bindings,
        WeightGroupKind::HyperConnection {
            layer,
            site: HyperConnectionSite::Attention,
        },
        next_group,
        tensors,
        groups,
    ) {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    let attention_bindings = match attention_bindings(config, checkpoint, layer) {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    let attention = match append_weight_group(
        attention_bindings,
        WeightGroupKind::Attention { layer },
        next_group,
        tensors,
        groups,
    ) {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    let feed_forward_mix_bindings = match hyper_connection_bindings(
        config,
        checkpoint,
        layer,
        HyperConnectionSite::FeedForward,
    ) {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    let feed_forward_mix = match append_weight_group(
        feed_forward_mix_bindings,
        WeightGroupKind::HyperConnection {
            layer,
            site: HyperConnectionSite::FeedForward,
        },
        next_group,
        tensors,
        groups,
    ) {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    let router_bindings = match router_bindings(config, checkpoint, layer) {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    let router = match append_weight_group(
        router_bindings,
        WeightGroupKind::Router { layer },
        next_group,
        tensors,
        groups,
    ) {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    // Ascending expert index: the plan requires it, because the routed outputs
    // are summed in candidate order.
    let mut routed_experts = Vec::new();
    for expert in 0..config.experts() {
        let expert_tensors = match routed_expert_bindings(config, checkpoint, layer, expert) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        let expert_group = match append_weight_group(
            expert_tensors,
            WeightGroupKind::Expert { layer, expert },
            next_group,
            tensors,
            groups,
        ) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        routed_experts.push(expert_group);
    }
    let shared = match shared_expert_bindings(config, checkpoint, layer) {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    let shared_expert = match append_weight_group(
        shared,
        WeightGroupKind::SharedExpert { layer },
        next_group,
        tensors,
        groups,
    ) {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    Ok(LayerGroups {
        attention_mix,
        attention,
        feed_forward_mix,
        router,
        routed_experts,
        shared_expert,
    })
}

fn append_layer_operations(
    config: &DeepSeekV4FlashConfig,
    layer: u32,
    layer_groups: LayerGroups,
    operations: &mut Vec<Operation>,
) -> Result<(), ModelError> {
    let hidden = u64::from(config.hidden_size());
    let stream_plan = match atlas_core::HyperConnectionPlan::new(
        config.hyper_connection_multiplier(),
        hidden,
        config.hc_sinkhorn_iters(),
        config.rms_norm_eps(),
        config.hc_eps(),
        config.rms_norm_eps(),
    ) {
        Ok(value) => value,
        Err(source) => {
            return Err(ModelError::Plan(atlas_core::PlanError::HyperConnection {
                operation: operations.len(),
                source,
            }));
        }
    };
    operations.push(Operation::with_stream_mix(
        layer,
        HyperConnectionSite::Attention,
        layer_groups.attention_mix,
        stream_plan,
    ));

    let attention_plan = match latent_attention_plan(config, layer, operations.len()) {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    operations.push(Operation::with_attention(
        layer,
        layer_groups.attention,
        attention_plan,
    ));
    operations.push(Operation::with_stream_combine(
        layer,
        HyperConnectionSite::Attention,
        stream_plan,
    ));
    operations.push(Operation::with_stream_mix(
        layer,
        HyperConnectionSite::FeedForward,
        layer_groups.feed_forward_mix,
        stream_plan,
    ));

    let routing = match routing_plan(
        config,
        layer,
        layer_groups.routed_experts.clone(),
        operations.len(),
    ) {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    operations.push(Operation::with_routing(layer, layer_groups.router, routing));

    let expert_plan = match atlas_core::ExpertPlan::new(
        hidden,
        u64::from(config.moe_intermediate_size()),
        config.swiglu_limit(),
        atlas_core::RoutingWeightSource::Normalized,
        atlas_core::RoutingWeightPlacement::BeforeDown,
    ) {
        Ok(value) => value.with_shared_group(layer_groups.shared_expert),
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
            vec![layer_groups.shared_expert],
            layer_groups.routed_experts,
            config.top_k() as usize,
        )
        .with_expert_execution(expert_plan),
    );
    operations.push(Operation::with_stream_combine(
        layer,
        HyperConnectionSite::FeedForward,
        stream_plan,
    ));
    Ok(())
}

fn latent_attention_plan(
    config: &DeepSeekV4FlashConfig,
    layer: u32,
    operation: usize,
) -> Result<atlas_core::AttentionPlan, ModelError> {
    let plan_error = |source: AttentionPlanError| {
        ModelError::Plan(atlas_core::PlanError::Attention { operation, source })
    };
    let ratio = match config.compression_ratio(layer) {
        Some(value) => value,
        None => {
            return Err(ModelError::InvalidCompressionRatioCount {
                expected: u64::from(config.layers()) + u64::from(config.nextn_predict_layers()),
                actual: layer as usize,
            });
        }
    };
    let head_dim = u64::from(config.head_dim());
    let (rope, compression) = match ratio {
        0 => {
            let rope = match RopePlan::new(config.rope_theta(), None) {
                Ok(value) => value,
                Err(source) => return Err(plan_error(source)),
            };
            (rope, AttentionCompression::None)
        }
        4 | 8 | 128 => {
            let scaling = config.yarn();
            let yarn = match YarnPlan::new(
                scaling.factor,
                scaling.original_max_position_embeddings,
                scaling.beta_fast,
                scaling.beta_slow,
            ) {
                Ok(value) => value,
                Err(source) => return Err(plan_error(source)),
            };
            let rope = match RopePlan::new(config.compress_rope_theta(), Some(yarn)) {
                Ok(value) => value,
                Err(source) => return Err(plan_error(source)),
            };
            let coefficient = if ratio == 4 { 2 } else { 1 };
            let compressor = match CompressorGeometry::new(head_dim, coefficient) {
                Ok(value) => value,
                Err(source) => return Err(plan_error(source)),
            };
            let indexer = if ratio == 4 {
                let index_head_dim = u64::from(config.index_head_dim());
                let inner = match CompressorGeometry::new(index_head_dim, 2) {
                    Ok(value) => value,
                    Err(source) => return Err(plan_error(source)),
                };
                match IndexerGeometry::new(u64::from(config.index_heads()), index_head_dim, inner) {
                    Ok(value) => Some(value),
                    Err(source) => return Err(plan_error(source)),
                }
            } else {
                None
            };
            let compression = match AttentionCompression::compressed(ratio, compressor, indexer) {
                Ok(value) => value,
                Err(source) => return Err(plan_error(source)),
            };
            (rope, compression)
        }
        other => {
            return Err(ModelError::UnsupportedCompressionRatio {
                layer: layer as usize,
                ratio: other,
            });
        }
    };
    match LatentSinkAttentionPlan::new(
        u64::from(config.hidden_size()),
        u64::from(config.attention_heads()),
        head_dim,
        u64::from(config.rope_head_dim()),
        u64::from(config.q_lora_rank()),
        u64::from(config.output_groups()),
        u64::from(config.output_lora_rank()),
        config.rms_norm_eps(),
        u64::from(config.sliding_window()),
        rope,
        compression,
    ) {
        Ok(value) => Ok(atlas_core::AttentionPlan::LatentSink(value)),
        Err(source) => Err(plan_error(source)),
    }
}

fn routing_plan(
    config: &DeepSeekV4FlashConfig,
    layer: u32,
    candidates: Vec<WeightGroupId>,
    operation: usize,
) -> Result<atlas_core::RoutingPlan, ModelError> {
    let scoring = match config.scoring_function() {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    let (score, normalization) = match scoring {
        DeepSeekScoringFunction::SqrtSoftplus => {
            (RoutingScore::SqrtSoftplus, RoutingWeightNormalization::Sum)
        }
        DeepSeekScoringFunction::Sigmoid => {
            (RoutingScore::Sigmoid, RoutingWeightNormalization::Sum)
        }
        DeepSeekScoringFunction::Softmax => {
            (RoutingScore::Softmax, RoutingWeightNormalization::None)
        }
    };
    let hidden = u64::from(config.hidden_size());
    let top_k = config.top_k() as usize;
    let scale = config.routed_scaling_factor();
    let plan_error = |source: atlas_core::RoutingError| {
        ModelError::Plan(atlas_core::PlanError::Routing { operation, source })
    };
    if layer < config.hash_layers() {
        match HashedRoutingPlan::new(
            hidden,
            candidates,
            top_k,
            u64::from(config.vocabulary_size()),
            score,
            normalization,
            scale,
        ) {
            Ok(value) => Ok(atlas_core::RoutingPlan::Hashed(value)),
            Err(source) => Err(plan_error(source)),
        }
    } else {
        match ScoredRoutingPlan::new(hidden, candidates, top_k, score, true, normalization, scale) {
            Ok(value) => Ok(atlas_core::RoutingPlan::Scored(value)),
            Err(source) => Err(plan_error(source)),
        }
    }
}

struct TensorBinding {
    spec: TensorSpec,
    role: TensorRole,
}

fn plain_binding(
    checkpoint: &CheckpointIndex,
    name: impl Into<String>,
    shape: Vec<u64>,
    dtype: StoredDType,
    role: TensorRole,
) -> Result<TensorBinding, ModelError> {
    let declaration = ModelTensorDeclaration::new(name, shape, dtype, None);
    match resolve_tensor_spec(checkpoint, declaration) {
        Ok(spec) => Ok(TensorBinding { spec, role }),
        Err(error) => Err(error),
    }
}

#[allow(
    clippy::too_many_arguments,
    reason = "the arguments keep physical layout, quantization, and semantic role explicit"
)]
fn fp8_pair(
    checkpoint: &CheckpointIndex,
    weight_name: impl Into<String>,
    weight_shape: [u64; 2],
    weight_role: TensorRole,
    scale_role: TensorRole,
    block_size: [u32; 2],
) -> Result<Vec<TensorBinding>, ModelError> {
    let weight_name = weight_name.into();
    let scale_name = match weight_name.strip_suffix(".weight") {
        Some(stem) => format!("{stem}.scale"),
        None => {
            return Err(ModelError::MissingQuantizationBlock {
                weight: weight_name,
            });
        }
    };
    let scale_shape = scale_shape(weight_shape, block_size);
    let quantization = Some(QuantizationMetadata::new_block(
        block_size,
        Some(TensorId::from_name(&scale_name)),
    ));
    let weight = match resolve_tensor_spec(
        checkpoint,
        ModelTensorDeclaration::new(
            weight_name,
            weight_shape.to_vec(),
            StoredDType::F8E4M3,
            quantization,
        ),
    ) {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    let scale = match resolve_tensor_spec(
        checkpoint,
        ModelTensorDeclaration::new(scale_name, scale_shape.to_vec(), StoredDType::F8E8M0, None),
    ) {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    Ok(vec![
        TensorBinding {
            spec: weight,
            role: weight_role,
        },
        TensorBinding {
            spec: scale,
            role: scale_role,
        },
    ])
}

#[allow(
    clippy::too_many_arguments,
    reason = "the arguments keep physical layout, logical layout, and semantic role explicit"
)]
fn fp4_pair(
    checkpoint: &CheckpointIndex,
    weight_name: impl Into<String>,
    logical_shape: [u64; 2],
    weight_role: TensorRole,
    scale_role: TensorRole,
) -> Result<Vec<TensorBinding>, ModelError> {
    let weight_name = weight_name.into();
    let scale_name = match weight_name.strip_suffix(".weight") {
        Some(stem) => format!("{stem}.scale"),
        None => {
            return Err(ModelError::MissingQuantizationBlock {
                weight: weight_name,
            });
        }
    };
    let stored_shape = [logical_shape[0], logical_shape[1] / 2];
    let block_size = [1, 32];
    let scale_shape = scale_shape(logical_shape, block_size);
    let quantization = Some(QuantizationMetadata::new_block(
        block_size,
        Some(TensorId::from_name(&scale_name)),
    ));
    let packed_layout = PackedTensorLayout::new(
        LogicalElementKind::Float4E2M1,
        logical_shape.to_vec(),
        1,
        2,
        PackedElementOrder::LowThenHigh,
    );
    let weight = match resolve_tensor_spec(
        checkpoint,
        ModelTensorDeclaration::new_packed(
            weight_name,
            stored_shape.to_vec(),
            StoredDType::I8,
            quantization,
            packed_layout,
        ),
    ) {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    let scale = match resolve_tensor_spec(
        checkpoint,
        ModelTensorDeclaration::new(scale_name, scale_shape.to_vec(), StoredDType::F8E8M0, None),
    ) {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    Ok(vec![
        TensorBinding {
            spec: weight,
            role: weight_role,
        },
        TensorBinding {
            spec: scale,
            role: scale_role,
        },
    ])
}

fn attention_bindings(
    config: &DeepSeekV4FlashConfig,
    checkpoint: &CheckpointIndex,
    layer: u32,
) -> Result<Vec<TensorBinding>, ModelError> {
    let hidden = u64::from(config.hidden_size());
    let heads = u64::from(config.attention_heads());
    let head_dim = u64::from(config.head_dim());
    let query_rank = u64::from(config.q_lora_rank());
    let output_groups = u64::from(config.output_groups());
    let output_rank = u64::from(config.output_lora_rank());
    let block_size = match config.weight_block_size() {
        Some(value) => value,
        None => return Err(ModelError::MissingExpertQuantizationConfig),
    };
    let prefix = format!("layers.{layer}.attn");
    let mut bindings = Vec::new();
    for binding in [
        plain_binding(
            checkpoint,
            format!("{prefix}.attn_sink"),
            vec![heads],
            StoredDType::F32,
            TensorRole::AttentionSink,
        ),
        plain_binding(
            checkpoint,
            format!("{prefix}.q_norm.weight"),
            vec![query_rank],
            StoredDType::Bf16,
            TensorRole::QueryNormalization,
        ),
        plain_binding(
            checkpoint,
            format!("{prefix}.kv_norm.weight"),
            vec![head_dim],
            StoredDType::Bf16,
            TensorRole::KeyValueNormalization,
        ),
    ] {
        match binding {
            Ok(value) => bindings.push(value),
            Err(error) => return Err(error),
        }
    }
    for pair in [
        fp8_pair(
            checkpoint,
            format!("{prefix}.wq_a.weight"),
            [query_rank, hidden],
            TensorRole::QueryDownWeight,
            TensorRole::QueryDownScale,
            block_size,
        ),
        fp8_pair(
            checkpoint,
            format!("{prefix}.wq_b.weight"),
            [heads * head_dim, query_rank],
            TensorRole::QueryUpWeight,
            TensorRole::QueryUpScale,
            block_size,
        ),
        fp8_pair(
            checkpoint,
            format!("{prefix}.wkv.weight"),
            [head_dim, hidden],
            TensorRole::KeyValueWeight,
            TensorRole::KeyValueScale,
            block_size,
        ),
        fp8_pair(
            checkpoint,
            format!("{prefix}.wo_a.weight"),
            [
                output_groups * output_rank,
                heads * head_dim / output_groups,
            ],
            TensorRole::OutputDownWeight,
            TensorRole::OutputDownScale,
            block_size,
        ),
        fp8_pair(
            checkpoint,
            format!("{prefix}.wo_b.weight"),
            [hidden, output_groups * output_rank],
            TensorRole::OutputUpWeight,
            TensorRole::OutputUpScale,
            block_size,
        ),
    ] {
        match pair {
            Ok(mut value) => bindings.append(&mut value),
            Err(error) => return Err(error),
        }
    }

    let ratio = match config.compression_ratio(layer) {
        Some(value) => value,
        None => {
            return Err(ModelError::InvalidCompressionRatioCount {
                expected: u64::from(config.layers()) + u64::from(config.nextn_predict_layers()),
                actual: layer as usize,
            });
        }
    };
    if ratio != 0 {
        let coefficient = if ratio == 4 { 2_u64 } else { 1_u64 };
        match append_compressor_bindings(
            checkpoint,
            &format!("{prefix}.compressor"),
            ratio,
            head_dim,
            hidden,
            coefficient,
            COMPRESSOR_ROLES,
            &mut bindings,
        ) {
            Ok(()) => {}
            Err(error) => return Err(error),
        }
        if ratio == 4 {
            let index_heads = u64::from(config.index_heads());
            let index_head_dim = u64::from(config.index_head_dim());
            let index_prefix = format!("{prefix}.indexer");
            match plain_binding(
                checkpoint,
                format!("{index_prefix}.weights_proj.weight"),
                vec![index_heads, hidden],
                StoredDType::Bf16,
                TensorRole::IndexerHeadWeight,
            ) {
                Ok(value) => bindings.push(value),
                Err(error) => return Err(error),
            }
            match fp8_pair(
                checkpoint,
                format!("{index_prefix}.wq_b.weight"),
                [index_heads * index_head_dim, query_rank],
                TensorRole::IndexerQueryUpWeight,
                TensorRole::IndexerQueryUpScale,
                block_size,
            ) {
                Ok(mut value) => bindings.append(&mut value),
                Err(error) => return Err(error),
            }
            match append_compressor_bindings(
                checkpoint,
                &format!("{index_prefix}.compressor"),
                ratio,
                index_head_dim,
                hidden,
                2,
                INDEXER_COMPRESSOR_ROLES,
                &mut bindings,
            ) {
                Ok(()) => {}
                Err(error) => return Err(error),
            }
        }
    }
    Ok(bindings)
}

const COMPRESSOR_ROLES: [TensorRole; 4] = [
    TensorRole::CompressorPositionBias,
    TensorRole::CompressorKeyValueWeight,
    TensorRole::CompressorGateWeight,
    TensorRole::CompressorNormalization,
];
const INDEXER_COMPRESSOR_ROLES: [TensorRole; 4] = [
    TensorRole::IndexerCompressorPositionBias,
    TensorRole::IndexerCompressorKeyValueWeight,
    TensorRole::IndexerCompressorGateWeight,
    TensorRole::IndexerCompressorNormalization,
];

#[allow(
    clippy::too_many_arguments,
    reason = "compressor tensor geometry and roles are fully explicit at the model boundary"
)]
fn append_compressor_bindings(
    checkpoint: &CheckpointIndex,
    prefix: &str,
    ratio: u32,
    head_dim: u64,
    hidden: u64,
    coefficient: u64,
    roles: [TensorRole; 4],
    bindings: &mut Vec<TensorBinding>,
) -> Result<(), ModelError> {
    let [position_bias, key_value, gate, normalization] = roles;
    for binding in [
        plain_binding(
            checkpoint,
            format!("{prefix}.ape"),
            vec![u64::from(ratio), coefficient * head_dim],
            StoredDType::F32,
            position_bias,
        ),
        plain_binding(
            checkpoint,
            format!("{prefix}.norm.weight"),
            vec![head_dim],
            StoredDType::Bf16,
            normalization,
        ),
        plain_binding(
            checkpoint,
            format!("{prefix}.wgate.weight"),
            vec![coefficient * head_dim, hidden],
            StoredDType::Bf16,
            gate,
        ),
        plain_binding(
            checkpoint,
            format!("{prefix}.wkv.weight"),
            vec![coefficient * head_dim, hidden],
            StoredDType::Bf16,
            key_value,
        ),
    ] {
        match binding {
            Ok(value) => bindings.push(value),
            Err(error) => return Err(error),
        }
    }
    Ok(())
}

fn router_bindings(
    config: &DeepSeekV4FlashConfig,
    checkpoint: &CheckpointIndex,
    layer: u32,
) -> Result<Vec<TensorBinding>, ModelError> {
    let prefix = format!("layers.{layer}.ffn.gate");
    let mut bindings = Vec::new();
    match plain_binding(
        checkpoint,
        format!("{prefix}.weight"),
        vec![u64::from(config.experts()), u64::from(config.hidden_size())],
        StoredDType::Bf16,
        TensorRole::Weight,
    ) {
        Ok(value) => bindings.push(value),
        Err(error) => return Err(error),
    }
    let routing_state = if layer < config.hash_layers() {
        plain_binding(
            checkpoint,
            format!("{prefix}.tid2eid"),
            vec![
                u64::from(config.vocabulary_size()),
                u64::from(config.top_k()),
            ],
            StoredDType::I64,
            TensorRole::RouterHashTable,
        )
    } else {
        plain_binding(
            checkpoint,
            format!("{prefix}.bias"),
            vec![u64::from(config.experts())],
            StoredDType::F32,
            TensorRole::RouterSelectionBias,
        )
    };
    match routing_state {
        Ok(value) => bindings.push(value),
        Err(error) => return Err(error),
    }
    Ok(bindings)
}

fn routed_expert_bindings(
    config: &DeepSeekV4FlashConfig,
    checkpoint: &CheckpointIndex,
    layer: u32,
    expert: u32,
) -> Result<Vec<TensorBinding>, ModelError> {
    let hidden = u64::from(config.hidden_size());
    let intermediate = u64::from(config.moe_intermediate_size());
    let prefix = format!("layers.{layer}.ffn.experts.{expert}");
    projection_bindings(
        checkpoint,
        &prefix,
        [intermediate, hidden],
        [hidden, intermediate],
        true,
        match config.weight_block_size() {
            Some(value) => value,
            None => return Err(ModelError::MissingExpertQuantizationConfig),
        },
    )
}

fn shared_expert_bindings(
    config: &DeepSeekV4FlashConfig,
    checkpoint: &CheckpointIndex,
    layer: u32,
) -> Result<Vec<TensorBinding>, ModelError> {
    let hidden = u64::from(config.hidden_size());
    let intermediate = u64::from(config.moe_intermediate_size());
    projection_bindings(
        checkpoint,
        &format!("layers.{layer}.ffn.shared_experts"),
        [intermediate, hidden],
        [hidden, intermediate],
        false,
        match config.weight_block_size() {
            Some(value) => value,
            None => return Err(ModelError::MissingExpertQuantizationConfig),
        },
    )
}

fn projection_bindings(
    checkpoint: &CheckpointIndex,
    prefix: &str,
    input_projection_shape: [u64; 2],
    output_projection_shape: [u64; 2],
    packed: bool,
    fp8_block_size: [u32; 2],
) -> Result<Vec<TensorBinding>, ModelError> {
    let mut bindings = Vec::with_capacity(6);
    for (projection, shape, weight_role, scale_role) in [
        (
            "w1",
            input_projection_shape,
            TensorRole::ExpertGateWeight,
            TensorRole::ExpertGateScale,
        ),
        (
            "w3",
            input_projection_shape,
            TensorRole::ExpertUpWeight,
            TensorRole::ExpertUpScale,
        ),
        (
            "w2",
            output_projection_shape,
            TensorRole::ExpertDownWeight,
            TensorRole::ExpertDownScale,
        ),
    ] {
        let pair = if packed {
            fp4_pair(
                checkpoint,
                format!("{prefix}.{projection}.weight"),
                shape,
                weight_role,
                scale_role,
            )
        } else {
            fp8_pair(
                checkpoint,
                format!("{prefix}.{projection}.weight"),
                shape,
                weight_role,
                scale_role,
                fp8_block_size,
            )
        };
        match pair {
            Ok(mut value) => bindings.append(&mut value),
            Err(error) => return Err(error),
        }
    }
    Ok(bindings)
}

fn hyper_connection_bindings(
    config: &DeepSeekV4FlashConfig,
    checkpoint: &CheckpointIndex,
    layer: u32,
    site: HyperConnectionSite,
) -> Result<Vec<TensorBinding>, ModelError> {
    let (label, norm) = match site {
        HyperConnectionSite::Attention => ("attn", "attn_norm"),
        HyperConnectionSite::FeedForward => ("ffn", "ffn_norm"),
    };
    let multiplier = u64::from(config.hyper_connection_multiplier());
    let mix = (2 + multiplier) * multiplier;
    let hidden = u64::from(config.hidden_size());
    let prefix = format!("layers.{layer}.hc_{label}");
    let mut bindings = Vec::new();
    for binding in [
        plain_binding(
            checkpoint,
            format!("{prefix}_base"),
            vec![mix],
            StoredDType::F32,
            TensorRole::Auxiliary,
        ),
        plain_binding(
            checkpoint,
            format!("{prefix}_fn"),
            vec![mix, multiplier * hidden],
            StoredDType::F32,
            TensorRole::Weight,
        ),
        plain_binding(
            checkpoint,
            format!("{prefix}_scale"),
            vec![3],
            StoredDType::F32,
            TensorRole::Auxiliary,
        ),
        plain_binding(
            checkpoint,
            format!("layers.{layer}.{norm}.weight"),
            vec![hidden],
            StoredDType::Bf16,
            TensorRole::Normalization,
        ),
    ] {
        match binding {
            Ok(value) => bindings.push(value),
            Err(error) => return Err(error),
        }
    }
    Ok(bindings)
}

fn stream_collapse_bindings(
    config: &DeepSeekV4FlashConfig,
    checkpoint: &CheckpointIndex,
) -> Result<Vec<TensorBinding>, ModelError> {
    let multiplier = u64::from(config.hyper_connection_multiplier());
    let hidden = u64::from(config.hidden_size());
    let mut bindings = Vec::new();
    for binding in [
        plain_binding(
            checkpoint,
            "hc_head_base",
            vec![multiplier],
            StoredDType::F32,
            TensorRole::Auxiliary,
        ),
        plain_binding(
            checkpoint,
            "hc_head_fn",
            vec![multiplier, multiplier * hidden],
            StoredDType::F32,
            TensorRole::Weight,
        ),
        plain_binding(
            checkpoint,
            "hc_head_scale",
            vec![1],
            StoredDType::F32,
            TensorRole::Auxiliary,
        ),
    ] {
        match binding {
            Ok(value) => bindings.push(value),
            Err(error) => return Err(error),
        }
    }
    Ok(bindings)
}

fn head_bindings(
    config: &DeepSeekV4FlashConfig,
    checkpoint: &CheckpointIndex,
) -> Result<Vec<TensorBinding>, ModelError> {
    match plain_binding(
        checkpoint,
        "head.weight",
        vec![
            u64::from(config.vocabulary_size()),
            u64::from(config.hidden_size()),
        ],
        StoredDType::Bf16,
        TensorRole::Weight,
    ) {
        Ok(value) => Ok(vec![value]),
        Err(error) => Err(error),
    }
}

fn scale_shape(weight_shape: [u64; 2], block_size: [u32; 2]) -> [u64; 2] {
    [
        weight_shape[0].div_ceil(u64::from(block_size[0])),
        weight_shape[1].div_ceil(u64::from(block_size[1])),
    ]
}

fn validate_mtp_namespaces(
    config: &DeepSeekV4FlashConfig,
    checkpoint: &CheckpointIndex,
) -> Result<usize, ModelError> {
    let mut discovered = BTreeSet::new();
    let mut tensor_count = 0_usize;
    for tensor in checkpoint
        .tensors()
        .filter(|tensor| tensor.name().starts_with("mtp."))
    {
        tensor_count += 1;
        let remainder = match tensor.name().strip_prefix("mtp.") {
            Some(value) => value,
            None => {
                return Err(ModelError::InvalidMtpTensorName {
                    name: tensor.name().to_owned(),
                });
            }
        };
        let (layer, suffix) = match remainder.split_once('.') {
            Some(value) if !value.0.is_empty() && !value.1.is_empty() => value,
            Some(_) | None => {
                return Err(ModelError::InvalidMtpTensorName {
                    name: tensor.name().to_owned(),
                });
            }
        };
        let layer = match layer.parse::<u32>() {
            Ok(value) => value,
            Err(_) => {
                return Err(ModelError::InvalidMtpTensorName {
                    name: tensor.name().to_owned(),
                });
            }
        };
        let _ = suffix;
        discovered.insert(layer);
    }
    let discovered_layers: Vec<u32> = discovered.into_iter().collect();
    let expected_layers: Vec<u32> = (0..config.nextn_predict_layers()).collect();
    if discovered_layers != expected_layers {
        return Err(ModelError::MtpLayerSetMismatch {
            configured_layers: config.nextn_predict_layers(),
            discovered_layers,
        });
    }
    Ok(tensor_count)
}

#[allow(
    clippy::too_many_arguments,
    reason = "the arguments make plan mutation and group ownership explicit"
)]
fn append_weight_group(
    bindings: Vec<TensorBinding>,
    kind: WeightGroupKind,
    next_group: &mut u64,
    tensors: &mut Vec<TensorSpec>,
    groups: &mut Vec<WeightGroup>,
) -> Result<WeightGroupId, ModelError> {
    let group_id = WeightGroupId::new(*next_group);
    *next_group = match next_group.checked_add(1) {
        Some(value) => value,
        None => return Err(ModelError::WeightGroupIdOverflow),
    };
    let mut members = Vec::with_capacity(bindings.len());
    for binding in bindings {
        members.push(WeightGroupMember::new(binding.spec.id(), binding.role));
        tensors.push(binding.spec);
    }
    groups.push(WeightGroup::new(group_id, kind, members));
    Ok(group_id)
}
