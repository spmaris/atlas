use atlas_checkpoint::CheckpointIndex;
use atlas_core::{
    AttentionCompression, AttentionPlanError, CompressorGeometry, HashedRoutingPlan,
    HyperConnectionSite, LatentSinkAttentionPlan, Operation, OperationKind, RopePlan, RoutingScore,
    RoutingWeightNormalization, ScoredRoutingPlan, TensorSpec, WeightGroup, WeightGroupId,
    WeightGroupKind, YarnPlan,
};

use super::{
    DeepSeekScoringFunction, DeepSeekV4FlashConfig,
    bindings::attention_bindings,
    indexer::indexer_geometry,
    weight_bindings::{
        append_weight_group, hyper_connection_bindings, routed_expert_bindings, router_bindings,
        shared_expert_bindings,
    },
};
use atlas_model_api::ModelError;

pub(super) struct LayerGroups {
    attention_mix: WeightGroupId,
    attention: WeightGroupId,
    feed_forward_mix: WeightGroupId,
    router: WeightGroupId,
    routed_experts: Vec<WeightGroupId>,
    shared_expert: WeightGroupId,
}

pub(super) fn append_layer_groups(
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

pub(super) fn append_layer_operations(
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

/// The latent-sink attention of `layer`. Compression comes from
/// `compress_ratios[layer]`: ratio 0 is pure
/// sliding-window attention with the plain rope base and no YaRN; otherwise the
/// compressed rope base with YaRN, a compressor, and (ratio 4 only) an indexer.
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
                match indexer_geometry(config) {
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

/// The routing of `layer`: the first `num_hash_layers` layers
/// select through the `tid2eid` table, later layers by biased score. Selected
/// weights are normalized by their sum whenever the score is not softmax, then
/// scaled by `routed_scaling_factor`. `validate` guarantees `norm_topk_prob`
/// agrees with that rule.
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
