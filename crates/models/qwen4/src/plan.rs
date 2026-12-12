use atlas_checkpoint::CheckpointIndex;
use atlas_core::{
    ActivationPrecision, AttentionPlan, ExpertPlan, GroupedAttentionPlan, HyperConnectionSite,
    LowRankHyperConnectionPlan, ModelPlan, NgramEmbeddingPlan, Operation, OperationKind,
    ResidualStreams, RoutingPlan, RoutingScore, RoutingWeightNormalization, RoutingWeightPlacement,
    RoutingWeightSource, ScoredRoutingPlan, TensorId, TokenMixPlan, WeightGroup, WeightGroupId,
    WeightGroupKind,
};
use atlas_model_api::{ModelAdapter, ModelError};

use crate::{
    Qwen4Config, Qwen4DenseInt8, Qwen4ExpertFormat, Qwen4LayerKind, declare::Declaration,
    inventory::has_draft_head, resolve_tensor_inventory_with_int8,
};

const L2_NORM_EPSILON: f32 = 1e-6;

/// Builds the Qwen4 forward plan. The plan describes every operation of the
/// forward pass; no runtime executes the Qwen4 operation kinds yet.
pub struct Qwen4Adapter;

fn find(groups: &[WeightGroup], kind: WeightGroupKind) -> Result<WeightGroupId, ModelError> {
    match groups.iter().find(|group| group.kind() == &kind) {
        Some(group) => Ok(group.id()),
        None => Err(ModelError::InvalidConfigValue {
            field: "weight_groups",
            reason: "a weight group required by the forward plan is not declared",
        }),
    }
}

fn plan_error<T, E>(result: Result<T, E>, reason: &'static str) -> Result<T, ModelError> {
    match result {
        Ok(value) => Ok(value),
        Err(_) => Err(ModelError::InvalidConfigValue {
            field: "plan",
            reason,
        }),
    }
}

fn stream_plan(
    config: &Qwen4Config,
    inject: bool,
) -> Result<LowRankHyperConnectionPlan, ModelError> {
    plan_error(
        LowRankHyperConnectionPlan::new(
            config.hyper_connection_streams(),
            u64::from(config.hidden_size()),
            u64::from(config.hyper_connection_rank()),
            config.rms_norm_eps(),
            inject,
        ),
        "hyper-connection geometry is invalid",
    )
}

fn ngram_plan(config: &Qwen4Config, layer: u32) -> Result<NgramEmbeddingPlan, ModelError> {
    let geometries = match config.ngram_geometries() {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    let geometry = match geometries.iter().find(|geometry| geometry.layer() == layer) {
        Some(value) => value,
        None => {
            return Err(ModelError::InvalidConfigValue {
                field: "ple_layer_ids",
                reason: "n-gram layer has no table geometry",
            });
        }
    };
    let tables = (0..geometry.shards())
        .map(|shard| TensorId::from_name(&geometry.shard_tensor_name(shard)))
        .collect();
    plan_error(
        NgramEmbeddingPlan::new(
            config.hyper_connection_streams(),
            u64::from(config.hidden_size()),
            u64::from(config.text.ple_embed_dim),
            config.text.ngram_size,
            geometry.heads(),
            geometry.row_width(),
            config.text.ple_conv_kernel_size,
            config.eos_token_id(),
            config.rms_norm_eps(),
            geometry.shard_rows(),
            tables,
        ),
        "n-gram geometry is invalid",
    )
}

fn expert_plan(config: &Qwen4Config, shared: WeightGroupId) -> Result<ExpertPlan, ModelError> {
    match ExpertPlan::new(
        u64::from(config.hidden_size()),
        u64::from(config.moe_intermediate_size()),
        0.,
        RoutingWeightSource::Normalized,
        RoutingWeightPlacement::AfterDown,
    ) {
        Ok(plan) => Ok(plan
            .with_fused_gate_up()
            .with_shared_group(shared)
            .with_gated_shared_expert()),
        Err(_) => Err(ModelError::InvalidConfigValue {
            field: "plan",
            reason: "expert geometry is invalid",
        }),
    }
}

fn mixer_operation(
    config: &Qwen4Config,
    groups: &[WeightGroup],
    layer: u32,
    kind: Option<Qwen4LayerKind>,
) -> Result<Operation, ModelError> {
    match kind {
        Some(Qwen4LayerKind::LinearAttention) => {
            let group = match find(groups, WeightGroupKind::TokenMixer { layer }) {
                Ok(value) => value,
                Err(error) => return Err(error),
            };
            let plan = plan_error(
                TokenMixPlan::new(
                    u64::from(config.hidden_size()),
                    config.linear_key_heads(),
                    config.linear_value_heads(),
                    config.linear_key_head_dim(),
                    config.linear_value_head_dim(),
                    config.linear_conv_kernel(),
                    L2_NORM_EPSILON,
                    config.rms_norm_eps(),
                ),
                "token-mix geometry is invalid",
            );
            match plan {
                Ok(plan) => Ok(Operation::with_token_mix(layer, group, plan)),
                Err(error) => Err(error),
            }
        }
        Some(Qwen4LayerKind::IndexedAttention) => {
            let group = match find(groups, WeightGroupKind::Attention { layer }) {
                Ok(value) => value,
                Err(error) => return Err(error),
            };
            let plan = plan_error(
                GroupedAttentionPlan::new(
                    u64::from(config.hidden_size()),
                    config.attention_heads(),
                    config.key_value_heads(),
                    config.head_dim(),
                    config.rotary_dim(),
                    config.rms_norm_eps(),
                    config.rope_theta() as f32,
                    u64::from(config.max_context()),
                )
                .and_then(|plan| plan.with_indexer(config.indexer())),
                "grouped attention geometry is invalid",
            );
            match plan {
                Ok(plan) => Ok(Operation::with_attention(
                    layer,
                    group,
                    AttentionPlan::Grouped(plan),
                )),
                Err(error) => Err(error),
            }
        }
        None => Err(ModelError::InvalidConfigValue {
            field: "layer_types",
            reason: "layer index has no declared layer kind",
        }),
    }
}

fn layer_operations(
    config: &Qwen4Config,
    groups: &[WeightGroup],
    layer: u32,
    kind: Option<Qwen4LayerKind>,
    ngram: bool,
    operations: &mut Vec<Operation>,
) -> Result<(), ModelError> {
    let stream = match stream_plan(config, true) {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    if ngram {
        let group = match find(groups, WeightGroupKind::NgramEmbedding { layer }) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        let plan = match ngram_plan(config, layer) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        operations.push(Operation::with_ngram_embedding(layer, group, plan));
    }
    for site in [
        HyperConnectionSite::Attention,
        HyperConnectionSite::FeedForward,
    ] {
        let hc = match find(groups, WeightGroupKind::HyperConnection { layer, site }) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        operations.push(Operation::with_low_rank_stream_mix(layer, site, hc, stream));
        if site == HyperConnectionSite::Attention {
            match mixer_operation(config, groups, layer, kind) {
                Ok(value) => operations.push(value),
                Err(error) => return Err(error),
            }
        } else {
            let router = match find(groups, WeightGroupKind::Router { layer }) {
                Ok(value) => value,
                Err(error) => return Err(error),
            };
            let shared = match find(groups, WeightGroupKind::SharedExpert { layer }) {
                Ok(value) => value,
                Err(error) => return Err(error),
            };
            let mut candidates = Vec::new();
            for expert in 0..config.experts() {
                match find(groups, WeightGroupKind::Expert { layer, expert }) {
                    Ok(value) => candidates.push(value),
                    Err(error) => return Err(error),
                }
            }
            let routing = plan_error(
                ScoredRoutingPlan::new(
                    u64::from(config.hidden_size()),
                    candidates.clone(),
                    config.top_k() as usize,
                    RoutingScore::Softmax,
                    false,
                    RoutingWeightNormalization::Sum,
                    1.,
                ),
                "routing geometry is invalid",
            );
            let routing = match routing {
                Ok(value) => value,
                Err(error) => return Err(error),
            };
            let expert = match expert_plan(config, shared) {
                Ok(value) => value,
                Err(error) => return Err(error),
            };
            operations.push(Operation::with_routing(
                layer,
                router,
                RoutingPlan::Scored(routing),
            ));
            operations.push(
                Operation::with_routed_weights(
                    OperationKind::SparseExperts { layer },
                    vec![shared],
                    candidates,
                    config.top_k() as usize,
                )
                .with_expert_execution(expert),
            );
        }
        operations.push(Operation::with_low_rank_stream_combine(layer, site, stream));
    }
    Ok(())
}

/// The draft segment: input fusion, one indexed-attention layer numbered after
/// the trunk, the stream collapse, and the trunk's language-model head.
fn draft_operations(
    config: &Qwen4Config,
    groups: &[WeightGroup],
) -> Result<Vec<Operation>, ModelError> {
    let input = match find(groups, WeightGroupKind::DraftInput) {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    let mut operations = vec![Operation::new(OperationKind::DraftInput, vec![input])];
    match layer_operations(
        config,
        groups,
        config.layers(),
        Some(Qwen4LayerKind::IndexedAttention),
        false,
        &mut operations,
    ) {
        Ok(()) => {}
        Err(error) => return Err(error),
    }
    let collapse = match find(groups, WeightGroupKind::DraftCollapse) {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    let collapse_plan = match stream_plan(config, false) {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    operations.push(Operation::with_low_rank_stream_collapse(
        collapse,
        collapse_plan,
    ));
    let head = match find(groups, WeightGroupKind::LanguageModelHead) {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    operations.push(Operation::new(OperationKind::LanguageModelHead, vec![head]));
    Ok(operations)
}

impl ModelAdapter<Qwen4Config> for Qwen4Adapter {
    fn build_plan(
        &self,
        config: &Qwen4Config,
        checkpoint: &CheckpointIndex,
    ) -> Result<ModelPlan, ModelError> {
        let format = match Qwen4ExpertFormat::detect(checkpoint.root()) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        let int8 = match Qwen4DenseInt8::detect(config, checkpoint) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        let tensors = match resolve_tensor_inventory_with_int8(config, format, &int8, checkpoint) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        let draft = has_draft_head(checkpoint);
        let groups = match Declaration::build(config, format, &int8, draft) {
            Ok(declaration) => declaration.weight_groups(),
            Err(error) => return Err(error),
        };
        let residual_streams = match ResidualStreams::new(config.hyper_connection_streams()) {
            Ok(value) => value,
            Err(source) => return Err(ModelError::ResidualStreams(source)),
        };
        let mut operations = Vec::new();
        match find(&groups, WeightGroupKind::Embedding) {
            Ok(group) => operations.push(Operation::new(OperationKind::Embedding, vec![group])),
            Err(error) => return Err(error),
        }
        for layer in 0..config.layers() {
            let ngram = config.ngram_layer_ids().contains(&(layer + 1));
            match layer_operations(
                config,
                &groups,
                layer,
                config.layer_kind(layer),
                ngram,
                &mut operations,
            ) {
                Ok(()) => {}
                Err(error) => return Err(error),
            }
        }
        let collapse = match find(&groups, WeightGroupKind::StreamCollapse) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        let collapse_plan = match stream_plan(config, false) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        operations.push(Operation::with_low_rank_stream_collapse(
            collapse,
            collapse_plan,
        ));
        match find(&groups, WeightGroupKind::LanguageModelHead) {
            Ok(group) => {
                operations.push(Operation::new(
                    OperationKind::LanguageModelHead,
                    vec![group],
                ));
            }
            Err(error) => return Err(error),
        }
        let draft_operations = if draft {
            match draft_operations(config, &groups) {
                Ok(value) => Some(value),
                Err(error) => return Err(error),
            }
        } else {
            None
        };
        let mut plan = match ModelPlan::new("qwen4", tensors, groups, operations) {
            Ok(plan) => plan,
            Err(source) => return Err(ModelError::Plan(source)),
        };
        if let Some(operations) = draft_operations {
            plan = match plan.with_draft(operations) {
                Ok(plan) => plan,
                Err(source) => return Err(ModelError::Plan(source)),
            };
        }
        Ok(plan
            .with_residual_streams(residual_streams)
            .with_activation_precision(ActivationPrecision::Bf16))
    }
}
