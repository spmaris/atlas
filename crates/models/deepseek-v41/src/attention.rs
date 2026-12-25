use atlas_core::{
    AttentionCompression, AttentionPlan, AttentionPlanError, CandidateRole, CompressedSource,
    CompressorGeometry, CompressorPooling, Fp8BlockEdge, LatentIndexer, LatentSinkAttentionPlan,
    RopePlan, SelectionSource, TensorRole, YarnPlan,
};
use atlas_model_api::ModelError;

use crate::{
    config::TextConfig,
    declare::{Declared, bf16, f32, fp8, matrix},
};

pub(crate) fn attention_tensors(config: &TextConfig, layer: u32) -> Vec<Declared> {
    let hidden = u64::from(config.hidden_size);
    let heads = u64::from(config.num_attention_heads);
    let head_dim = u64::from(config.head_dim);
    let query_rank = u64::from(config.q_lora_rank);
    let groups = u64::from(config.o_groups);
    let latent = groups * u64::from(config.o_lora_rank);
    let prefix = format!("layers.{layer}.attn");
    let mut tensors = vec![
        f32(
            format!("{prefix}.attn_sink"),
            &[heads],
            TensorRole::AttentionSink,
        ),
        bf16(
            format!("{prefix}.q_norm.weight"),
            &[query_rank],
            TensorRole::QueryNormalization,
        ),
        bf16(
            format!("{prefix}.kv_norm.weight"),
            &[head_dim],
            TensorRole::KeyValueNormalization,
        ),
        fp8(
            format!("{prefix}.wq_a"),
            [query_rank, hidden],
            [TensorRole::QueryDownWeight, TensorRole::QueryDownScale],
        ),
        fp8(
            format!("{prefix}.wq_b"),
            [heads * head_dim, query_rank],
            [TensorRole::QueryUpWeight, TensorRole::QueryUpScale],
        ),
        fp8(
            format!("{prefix}.wkv"),
            [head_dim, hidden],
            [TensorRole::KeyValueWeight, TensorRole::KeyValueScale],
        ),
        fp8(
            format!("{prefix}.wo_a"),
            [latent, heads * head_dim / groups],
            [TensorRole::OutputDownWeight, TensorRole::OutputDownScale],
        ),
        fp8(
            format!("{prefix}.wo_b"),
            [hidden, latent],
            [TensorRole::OutputUpWeight, TensorRole::OutputUpScale],
        ),
    ];
    let ratio = match config.compression_ratio(layer) {
        Some(0) | None => return tensors,
        Some(ratio) => ratio,
    };
    let owns_rows = config.kv_source(layer) == Some(layer);
    if owns_rows {
        let compressor = format!("{prefix}.compressor");
        tensors.push(matrix(
            format!("{compressor}.wkv.weight"),
            [head_dim, hidden],
            TensorRole::CompressorKeyValueWeight,
        ));
        if ratio > 1 {
            tensors.push(matrix(
                format!("{compressor}.wgate.weight"),
                [head_dim, hidden],
                TensorRole::CompressorGateWeight,
            ));
        }
        tensors.push(bf16(
            format!("{compressor}.norm.weight"),
            &[head_dim],
            TensorRole::CompressorNormalization,
        ));
    }
    if config.index_source(layer) == Some(layer) {
        let index_heads = u64::from(config.index_n_heads);
        let index_dim = u64::from(config.index_head_dim);
        let indexer = format!("{prefix}.indexer");
        tensors.push(fp8(
            format!("{indexer}.wq_b"),
            [index_heads * index_dim, query_rank],
            [
                TensorRole::IndexerQueryUpWeight,
                TensorRole::IndexerQueryUpScale,
            ],
        ));
        tensors.push(matrix(
            format!("{indexer}.weights_proj.weight"),
            [index_heads, hidden],
            TensorRole::IndexerHeadWeight,
        ));
        if owns_rows {
            tensors.push(matrix(
                format!("{indexer}.wk.weight"),
                [index_dim, head_dim],
                TensorRole::IndexerKeyWeight,
            ));
            tensors.push(bf16(
                format!("{indexer}.k_norm.weight"),
                &[index_dim],
                TensorRole::IndexerKeyNormalization,
            ));
        }
    }
    tensors
}

/// The latent-sink attention of `layer`. Layers that compress rotate with the
/// compressed base and YaRN, window-only layers with the plain base.
pub(crate) fn attention_plan(
    config: &TextConfig,
    layer: u32,
    operation: usize,
) -> Result<AttentionPlan, ModelError> {
    let plan_error = |source: AttentionPlanError| {
        ModelError::Plan(atlas_core::PlanError::Attention { operation, source })
    };
    let compression = match compression(config, layer) {
        Ok(value) => value,
        Err(source) => return Err(plan_error(source)),
    };
    let rope = if compression == AttentionCompression::None {
        RopePlan::new(config.rope_theta, None)
    } else {
        let scaling = &config.rope_scaling;
        match YarnPlan::new(
            scaling.factor,
            scaling.original_max_position_embeddings,
            scaling.beta_fast,
            scaling.beta_slow,
        ) {
            Ok(yarn) => RopePlan::new(config.compress_rope_theta, Some(yarn)),
            Err(source) => return Err(plan_error(source)),
        }
    };
    let rope = match rope {
        Ok(value) => value,
        Err(source) => return Err(plan_error(source)),
    };
    match LatentSinkAttentionPlan::with_block_edge(
        u64::from(config.hidden_size),
        u64::from(config.num_attention_heads),
        u64::from(config.head_dim),
        u64::from(config.qk_rope_head_dim),
        u64::from(config.q_lora_rank),
        u64::from(config.o_groups),
        u64::from(config.o_lora_rank),
        config.rms_norm_eps,
        u64::from(config.sliding_window),
        rope,
        compression,
        Fp8BlockEdge::Edge32,
    ) {
        Ok(value) => Ok(AttentionPlan::LatentSink(
            value.without_query_head_normalization(),
        )),
        Err(source) => Err(plan_error(source)),
    }
}

fn compression(
    config: &TextConfig,
    layer: u32,
) -> Result<AttentionCompression, AttentionPlanError> {
    let ratio = match config.compression_ratio(layer) {
        Some(0) => return Ok(AttentionCompression::None),
        Some(ratio) => ratio,
        None => return Err(AttentionPlanError::CompressionGeometry),
    };
    // `validate` guarantees both sources for every compressing layer.
    let (kv_source, index_source) = match (config.kv_source(layer), config.index_source(layer)) {
        (Some(kv), Some(index)) => (kv, index),
        _ => return Err(AttentionPlanError::CompressionGeometry),
    };
    let compressed = if kv_source == layer {
        let pooling = if ratio == 1 {
            CompressorPooling::Single
        } else {
            CompressorPooling::Gate
        };
        match CompressorGeometry::new(u64::from(config.head_dim), 1) {
            Ok(value) => CompressedSource::Own(value.with_pooling(pooling)),
            Err(error) => return Err(error),
        }
    } else {
        CompressedSource::Layer(kv_source)
    };
    let selection = if index_source == layer {
        let candidates = match config.candidate_source() {
            Some(source) if source == layer => CandidateRole::Produce {
                blocks: config.candidate_topk_blocks,
                block: config.candidate_block_size,
            },
            Some(source) if source < layer => CandidateRole::Restrict { from: source },
            _ => CandidateRole::None,
        };
        match LatentIndexer::new(
            u64::from(config.index_n_heads),
            u64::from(config.index_head_dim),
            config.index_topk,
        ) {
            Ok(indexer) => SelectionSource::Own {
                indexer,
                candidates,
            },
            Err(error) => return Err(error),
        }
    } else {
        SelectionSource::Layer(index_source)
    };
    AttentionCompression::shared(ratio, compressed, selection)
}
