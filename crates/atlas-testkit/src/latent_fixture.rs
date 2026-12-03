//! Every `TensorSpec` is read from the production `CheckpointIndex`, so the
//! checkpoint is the authority for names, dtypes and shapes and
//! `ModelPlan::new` is what validates them against the attention geometry.
use std::path::PathBuf;

use atlas_checkpoint::{CheckpointIndex, CheckpointSource};
use atlas_core::{
    AttentionCompression, AttentionPlan, CompressorGeometry, HyperConnectionPlan,
    HyperConnectionSite, IndexerGeometry, LatentSinkAttentionPlan, ModelPlan, NormalizationPlan,
    Operation, OperationKind, QuantizationMetadata, ResidualStreams, RmsNormalizationPlan,
    RopePlan, StreamCollapsePlan, TensorId, TensorRole, TensorSpec, WeightGroup, WeightGroupId,
    WeightGroupKind, WeightGroupMember, YarnPlan,
};

use atlas_oracle::config::ModelArgs;
use atlas_oracle::formats::bf16_to_f32;
use atlas_oracle::safetensors::Checkpoint;
use atlas_oracle::synthetic;

pub use crate::ok;

pub struct Tiny {
    pub dir: tempfile::TempDir,
    pub args: ModelArgs,
    pub oracle: Checkpoint,
    manifest: PathBuf,
}

impl Tiny {
    pub fn index(&self) -> CheckpointIndex {
        ok(CheckpointIndex::open(CheckpointSource::Manifest(
            self.manifest.clone(),
        )))
    }
}

pub fn tiny(seed: u64) -> Tiny {
    let config = synthetic::tiny_config_json();
    let args = ok(ModelArgs::from_json_str(&config.to_string()));
    let tensors = synthetic::tiny_tensors(&args, seed);
    let dir = ok(tempfile::tempdir());
    ok(synthetic::write_checkpoint(
        dir.path(),
        &config,
        &tensors,
        3,
    ));
    let oracle = ok(Checkpoint::open(dir.path()));
    let manifest = dir.path().join("model.safetensors.index.json");
    Tiny {
        dir,
        args,
        oracle,
        manifest,
    }
}

/// The attention plan a model adapter derives for `layer`: compressed layers
/// use the compress rope base with YaRN, window-only layers the plain rope base.
pub fn latent_plan(args: &ModelArgs, layer: usize) -> LatentSinkAttentionPlan {
    let ratio = args.compress_ratios[layer];
    let (rope, compression) = if ratio == 0 {
        (
            ok(RopePlan::new(args.rope_theta, None)),
            AttentionCompression::None,
        )
    } else {
        let yarn = ok(YarnPlan::new(
            args.rope_factor,
            args.original_seq_len as u64,
            args.beta_fast,
            args.beta_slow,
        ));
        let coefficient = if ratio == 4 { 2 } else { 1 };
        let compressor = ok(CompressorGeometry::new(args.head_dim as u64, coefficient));
        let indexer = if ratio == 4 {
            Some(ok(IndexerGeometry::new(
                args.index_n_heads as u64,
                args.index_head_dim as u64,
                ok(CompressorGeometry::new(args.index_head_dim as u64, 2)),
                args.index_topk as u32,
            )))
        } else {
            None
        };
        (
            ok(RopePlan::new(args.compress_rope_theta, Some(yarn))),
            ok(AttentionCompression::compressed(
                ratio as u32,
                compressor,
                indexer,
            )),
        )
    };
    ok(LatentSinkAttentionPlan::new(
        args.dim as u64,
        args.n_heads as u64,
        args.head_dim as u64,
        args.rope_head_dim as u64,
        args.q_lora_rank as u64,
        args.o_groups as u64,
        args.o_lora_rank as u64,
        args.norm_eps,
        args.window_size as u64,
        rope,
        compression,
    ))
}

pub fn spec_of(index: &CheckpointIndex, name: &str, quantization: Option<TensorId>) -> TensorSpec {
    let indexed = match index.tensor_by_name(name) {
        Some(v) => v,
        None => panic!("tensor {name} is not in the checkpoint"),
    };
    TensorSpec::new(
        TensorId::from_name(name),
        name,
        indexed.shape().to_vec(),
        indexed.dtype(),
        quantization.map(|scale| QuantizationMetadata::new_block([128, 128], Some(scale))),
    )
}

pub fn latent_group(
    index: &CheckpointIndex,
    args: &ModelArgs,
    layer: usize,
    group: WeightGroupId,
) -> (Vec<TensorSpec>, WeightGroup, LatentSinkAttentionPlan) {
    let plan = latent_plan(args, layer);
    let prefix = format!("layers.{layer}.attn");
    let mut tensors = Vec::new();
    let mut members = Vec::new();
    let mut float = |role: TensorRole, name: String| {
        let spec = spec_of(index, &name, None);
        members.push(WeightGroupMember::new(spec.id(), role));
        tensors.push(spec);
    };
    float(TensorRole::AttentionSink, format!("{prefix}.attn_sink"));
    float(
        TensorRole::QueryNormalization,
        format!("{prefix}.q_norm.weight"),
    );
    float(
        TensorRole::KeyValueNormalization,
        format!("{prefix}.kv_norm.weight"),
    );
    let ratio = args.compress_ratios[layer];
    if ratio != 0 {
        let c = format!("{prefix}.compressor");
        float(TensorRole::CompressorPositionBias, format!("{c}.ape"));
        float(
            TensorRole::CompressorKeyValueWeight,
            format!("{c}.wkv.weight"),
        );
        float(
            TensorRole::CompressorGateWeight,
            format!("{c}.wgate.weight"),
        );
        float(
            TensorRole::CompressorNormalization,
            format!("{c}.norm.weight"),
        );
        if ratio == 4 {
            let i = format!("{prefix}.indexer");
            float(
                TensorRole::IndexerHeadWeight,
                format!("{i}.weights_proj.weight"),
            );
            let c = format!("{i}.compressor");
            float(
                TensorRole::IndexerCompressorPositionBias,
                format!("{c}.ape"),
            );
            float(
                TensorRole::IndexerCompressorKeyValueWeight,
                format!("{c}.wkv.weight"),
            );
            float(
                TensorRole::IndexerCompressorGateWeight,
                format!("{c}.wgate.weight"),
            );
            float(
                TensorRole::IndexerCompressorNormalization,
                format!("{c}.norm.weight"),
            );
        }
    }
    let mut pairs = vec![
        (
            TensorRole::QueryDownWeight,
            TensorRole::QueryDownScale,
            "wq_a",
        ),
        (TensorRole::QueryUpWeight, TensorRole::QueryUpScale, "wq_b"),
        (TensorRole::KeyValueWeight, TensorRole::KeyValueScale, "wkv"),
        (
            TensorRole::OutputDownWeight,
            TensorRole::OutputDownScale,
            "wo_a",
        ),
        (
            TensorRole::OutputUpWeight,
            TensorRole::OutputUpScale,
            "wo_b",
        ),
    ];
    if ratio == 4 {
        pairs.push((
            TensorRole::IndexerQueryUpWeight,
            TensorRole::IndexerQueryUpScale,
            "indexer.wq_b",
        ));
    }
    for (weight_role, scale_role, name) in pairs {
        let scale = spec_of(index, &format!("{prefix}.{name}.scale"), None);
        let weight = spec_of(index, &format!("{prefix}.{name}.weight"), Some(scale.id()));
        members.push(WeightGroupMember::new(weight.id(), weight_role));
        members.push(WeightGroupMember::new(scale.id(), scale_role));
        tensors.push(weight);
        tensors.push(scale);
    }
    (
        tensors,
        WeightGroup::new(
            group,
            WeightGroupKind::Attention {
                layer: layer as u32,
            },
            members,
        ),
        plan,
    )
}

pub fn attention_model(index: &CheckpointIndex, args: &ModelArgs, layer: usize) -> ModelPlan {
    attention_model_from(
        latent_group(index, args, layer, WeightGroupId::new(1)),
        spec_of(index, "embed.weight", None),
        layer,
    )
}

pub fn attention_model_from(
    attention: (Vec<TensorSpec>, WeightGroup, LatentSinkAttentionPlan),
    embedding: TensorSpec,
    layer: usize,
) -> ModelPlan {
    let (mut tensors, group, plan) = attention;
    let embedding_group = WeightGroup::new(
        WeightGroupId::new(0),
        WeightGroupKind::Embedding,
        vec![WeightGroupMember::new(embedding.id(), TensorRole::Weight)],
    );
    tensors.push(embedding);
    ok(ModelPlan::new(
        "latent-attention",
        tensors,
        vec![embedding_group, group],
        vec![
            Operation::new(OperationKind::Embedding, vec![WeightGroupId::new(0)]),
            Operation::with_attention(
                layer as u32,
                WeightGroupId::new(1),
                AttentionPlan::LatentSink(plan),
            ),
        ],
    ))
}

/// Streams plan with `streams` residual streams around one latent-sink
/// attention site, followed by the stream collapse, the final norm and the LM
/// head: `Embedding, StreamMix, Attention, StreamCombine, StreamCollapse,
/// FinalNormalization, LanguageModelHead`. When `hyper_connection` is false the
/// stream operations are omitted and the attention follows the embedding
/// directly (an invalid topology the coordinator must refuse).
pub fn forward_model(
    index: &CheckpointIndex,
    args: &ModelArgs,
    layer: usize,
    hyper_connection: bool,
) -> ModelPlan {
    let l = layer as u32;
    let hidden = args.dim as u64;
    let streams = args.hc_mult as u32;
    let site = HyperConnectionSite::Attention;
    let mut tensors = Vec::new();
    let mut groups = Vec::new();
    let single = |tensors: &mut Vec<TensorSpec>,
                  groups: &mut Vec<WeightGroup>,
                  id: u64,
                  kind: WeightGroupKind,
                  members: Vec<(&str, TensorRole)>| {
        let mut group_members = Vec::new();
        for (name, role) in members {
            let spec = spec_of(index, name, None);
            group_members.push(WeightGroupMember::new(spec.id(), role));
            tensors.push(spec);
        }
        groups.push(WeightGroup::new(
            WeightGroupId::new(id),
            kind,
            group_members,
        ));
    };
    single(
        &mut tensors,
        &mut groups,
        0,
        WeightGroupKind::Embedding,
        vec![("embed.weight", TensorRole::Weight)],
    );
    let (attention_tensors, attention_group, plan) =
        latent_group(index, args, layer, WeightGroupId::new(1));
    tensors.extend(attention_tensors);
    groups.push(attention_group);
    let hc_fn = format!("layers.{layer}.hc_attn_fn");
    let hc_base = format!("layers.{layer}.hc_attn_base");
    let hc_scale = format!("layers.{layer}.hc_attn_scale");
    let attn_norm = format!("layers.{layer}.attn_norm.weight");
    single(
        &mut tensors,
        &mut groups,
        2,
        WeightGroupKind::HyperConnection { layer: l, site },
        vec![
            (hc_fn.as_str(), TensorRole::Weight),
            (hc_base.as_str(), TensorRole::Auxiliary),
            (hc_scale.as_str(), TensorRole::Auxiliary),
            (attn_norm.as_str(), TensorRole::Normalization),
        ],
    );
    single(
        &mut tensors,
        &mut groups,
        3,
        WeightGroupKind::StreamCollapse,
        vec![
            ("hc_head_fn", TensorRole::Weight),
            ("hc_head_base", TensorRole::Auxiliary),
            ("hc_head_scale", TensorRole::Auxiliary),
        ],
    );
    single(
        &mut tensors,
        &mut groups,
        4,
        WeightGroupKind::Normalization,
        vec![("norm.weight", TensorRole::Normalization)],
    );
    single(
        &mut tensors,
        &mut groups,
        5,
        WeightGroupKind::LanguageModelHead,
        vec![("head.weight", TensorRole::Weight)],
    );
    let mix = ok(HyperConnectionPlan::new(
        streams,
        hidden,
        args.hc_sinkhorn_iters as u32,
        args.norm_eps,
        args.hc_eps,
        args.norm_eps,
    ));
    let collapse = ok(StreamCollapsePlan::new(
        streams,
        hidden,
        args.norm_eps,
        args.hc_eps,
    ));
    let mut operations = vec![Operation::new(
        OperationKind::Embedding,
        vec![WeightGroupId::new(0)],
    )];
    if hyper_connection {
        operations.push(Operation::with_stream_mix(
            l,
            site,
            WeightGroupId::new(2),
            mix,
        ));
    }
    operations.push(Operation::with_attention(
        l,
        WeightGroupId::new(1),
        AttentionPlan::LatentSink(plan),
    ));
    if hyper_connection {
        operations.push(Operation::with_stream_combine(l, site, mix));
        operations.push(Operation::with_stream_collapse(
            WeightGroupId::new(3),
            collapse,
        ));
    }
    operations.push(Operation::with_normalization(
        WeightGroupId::new(4),
        NormalizationPlan::Rms(ok(RmsNormalizationPlan::new(hidden, args.norm_eps))),
    ));
    operations.push(Operation::new(
        OperationKind::LanguageModelHead,
        vec![WeightGroupId::new(5)],
    ));
    // Only the groups an operation references are kept; the unused ones would
    // trip nothing, but a smaller plan keeps device capacity honest.
    let used: Vec<WeightGroup> = groups
        .into_iter()
        .filter(|g| {
            operations
                .iter()
                .any(|o| o.required_weight_groups().any(|id| id == g.id()))
        })
        .collect();
    let used_tensors: std::collections::BTreeSet<TensorId> =
        used.iter().flat_map(|g| g.tensors()).collect();
    tensors.retain(|t| used_tensors.contains(&t.id()));
    let model = ok(ModelPlan::new("latent-forward", tensors, used, operations));
    if hyper_connection {
        model.with_residual_streams(ok(ResidualStreams::new(streams)))
    } else {
        model
    }
}

pub fn embedding_row(oracle: &Checkpoint, args: &ModelArgs, token: usize) -> Vec<f32> {
    let row_bytes = args.dim * 2;
    let bytes = ok(oracle.read("embed.weight", (token * row_bytes) as u64, row_bytes));
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|b| bf16_to_f32(u16::from_le_bytes([b[0], b[1]])))
        .collect()
}

pub fn floats_of(oracle: &Checkpoint, name: &str) -> Vec<f32> {
    let info = ok(oracle.info(name));
    let bf16 = info.dtype == "BF16";
    let bytes = ok(oracle.read_all(name));
    if bf16 {
        bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| bf16_to_f32(u16::from_le_bytes([b[0], b[1]])))
            .collect()
    } else {
        let (chunks, _) = bytes.as_chunks::<4>();
        chunks.iter().map(|b| f32::from_le_bytes(*b)).collect()
    }
}

pub fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

pub fn f32_values(bytes: &[u8]) -> Vec<f32> {
    let (chunks, _) = bytes.as_chunks::<4>();
    chunks.iter().map(|c| f32::from_le_bytes(*c)).collect()
}

pub fn same_bits(actual: &[f32], expected: &[f32], name: &str) {
    assert_eq!(actual.len(), expected.len(), "{name} length");
    for (index, (a, e)) in actual.iter().zip(expected).enumerate() {
        assert_eq!(
            a.to_bits(),
            e.to_bits(),
            "{name}[{index}]: {a} ({:#x}) vs {e} ({:#x})",
            a.to_bits(),
            e.to_bits()
        );
    }
}

pub fn ulp_distance(a: f32, b: f32) -> u64 {
    fn key(v: f32) -> i64 {
        let bits = v.to_bits() as i32;
        if bits < 0 {
            i64::from(i32::MIN) - i64::from(bits)
        } else {
            i64::from(bits)
        }
    }
    (key(a) - key(b)).unsigned_abs()
}
