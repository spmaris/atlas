use std::fs;

use atlas_checkpoint::{CheckpointIndex, CheckpointSource};
use atlas_core::{
    HyperConnectionSite, LogicalElementKind, OperationKind, PackedElementOrder,
    PlanExclusionReason, StoredDType, TensorRole, WeightGroupKind,
};
use atlas_models::{
    ModelAdapter, ModelError,
    deepseek_v4::{
        DeepSeekExpertDType, DeepSeekScaleFormat, DeepSeekScoringFunction, DeepSeekV4FlashAdapter,
        DeepSeekV4FlashConfig, DeepSeekYarn,
    },
    synthetic::{SyntheticMoeAdapter, SyntheticMoeConfig},
};

fn require_ok<T, E: std::fmt::Debug>(result: Result<T, E>) -> T {
    match result {
        Ok(value) => value,
        Err(error) => panic!("unexpected error: {error:?}"),
    }
}

fn checkpoint(names: &[String]) -> (tempfile::TempDir, CheckpointIndex) {
    let directory = require_ok(tempfile::tempdir());
    let mut header = serde_json::Map::new();
    let mut payload = Vec::new();
    let mut offset = 0_u64;
    for name in names {
        let shape = synthetic_fixture_shape(name);
        let byte_len = shape.iter().product::<u64>() * 4;
        header.insert(
            name.clone(),
            serde_json::json!({"dtype":"F32","shape":shape,"data_offsets":[offset, offset + byte_len]}),
        );
        offset += byte_len;
        payload.extend(std::iter::repeat_n(0_u8, byte_len as usize));
    }
    let header = require_ok(serde_json::to_vec(&header));
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend_from_slice(&header);
    bytes.extend_from_slice(&payload);
    let path = directory.path().join("model.safetensors");
    require_ok(fs::write(&path, bytes));
    let index = require_ok(CheckpointIndex::open(CheckpointSource::SingleFile(path)));
    (directory, index)
}

fn sharded_checkpoint(
    names: &[String],
    reverse_assignment: bool,
) -> (tempfile::TempDir, CheckpointIndex) {
    let directory = require_ok(tempfile::tempdir());
    let mut shard_names = [Vec::new(), Vec::new()];
    let mut weight_map = serde_json::Map::new();
    for (index, name) in names.iter().enumerate() {
        let shard_index = if reverse_assignment {
            1 - (index % 2)
        } else {
            index % 2
        };
        shard_names[shard_index].push(name.clone());
        weight_map.insert(
            name.clone(),
            serde_json::Value::String(format!("shard-{shard_index}.safetensors")),
        );
    }
    for (shard_index, names) in shard_names.iter().enumerate() {
        let mut header = serde_json::Map::new();
        let mut payload = Vec::new();
        let mut offset = 0_u64;
        for name in names {
            let shape = synthetic_fixture_shape(name);
            let byte_len = shape.iter().product::<u64>() * 4;
            header.insert(
                name.clone(),
                serde_json::json!({"dtype":"F32","shape":shape,"data_offsets":[offset, offset + byte_len]}),
            );
            offset += byte_len;
            payload.extend(std::iter::repeat_n(0_u8, byte_len as usize));
        }
        let header = require_ok(serde_json::to_vec(&header));
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(&header);
        bytes.extend_from_slice(&payload);
        require_ok(fs::write(
            directory
                .path()
                .join(format!("shard-{shard_index}.safetensors")),
            bytes,
        ));
    }
    let manifest = directory.path().join("model.safetensors.index.json");
    require_ok(fs::write(
        &manifest,
        require_ok(serde_json::to_vec(
            &serde_json::json!({"weight_map": weight_map}),
        )),
    ));
    let index = require_ok(CheckpointIndex::open(CheckpointSource::Manifest(manifest)));
    (directory, index)
}

fn synthetic_fixture_shape(name: &str) -> Vec<u64> {
    if name == "token_embedding.weight" || name == "lm_head.weight" {
        vec![16, 8]
    } else if name.ends_with("router.weight")
        || (name.contains(".attention.") && !name.ends_with("norm.weight"))
        || name.contains(".experts.")
    {
        vec![8, 8]
    } else if name == "final_norm.weight" || name.ends_with(".attention.norm.weight") {
        vec![8]
    } else {
        vec![1]
    }
}

fn synthetic_names(config: &SyntheticMoeConfig) -> Vec<String> {
    let mut names = vec!["token_embedding.weight".to_owned()];
    for layer in 0..config.layers() {
        for projection in ["norm", "query", "key", "value", "output"] {
            names.push(format!("layers.{layer}.attention.{projection}.weight"));
        }
        names.push(format!("layers.{layer}.router.weight"));
        for expert in 0..config.experts() {
            for projection in ["gate", "up", "down"] {
                names.push(format!(
                    "layers.{layer}.experts.{expert}.{projection}.weight"
                ));
            }
        }
    }
    names.push("final_norm.weight".to_owned());
    names.push("lm_head.weight".to_owned());
    names
}

struct TensorFixture {
    name: String,
    dtype: &'static str,
    shape: Vec<u64>,
    byte_len: u64,
}

const LAYERS: u32 = 3;
const EXPERTS: u64 = 4;
const TOP_K: u64 = 2;
const HIDDEN: u64 = 128;
const VOCABULARY: u64 = 16;
const STREAMS: u64 = 2;
const COMPRESS_RATIOS: [u32; 4] = [0, 4, 128, 0];

fn realistic_deepseek_v4_checkpoint(
    expert_weight_dtype: &'static str,
) -> (tempfile::TempDir, CheckpointIndex) {
    realistic_deepseek_v4_checkpoint_with_options(
        expert_weight_dtype,
        &["mtp.0.attn_norm.weight"],
        [VOCABULARY, HIDDEN],
    )
}

fn realistic_deepseek_v4_checkpoint_with_mtp(
    expert_weight_dtype: &'static str,
    mtp_names: &[&str],
) -> (tempfile::TempDir, CheckpointIndex) {
    realistic_deepseek_v4_checkpoint_with_options(
        expert_weight_dtype,
        mtp_names,
        [VOCABULARY, HIDDEN],
    )
}

fn fp8_fixture(tensors: &mut Vec<TensorFixture>, prefix: &str, rows: u64, columns: u64) {
    tensors.push(TensorFixture::new(
        &format!("{prefix}.weight"),
        "F8_E4M3",
        [rows, columns],
    ));
    tensors.push(TensorFixture::new(
        &format!("{prefix}.scale"),
        "F8_E8M0",
        [rows.div_ceil(128), columns.div_ceil(128)],
    ));
}

fn compressor_fixture(
    tensors: &mut Vec<TensorFixture>,
    prefix: &str,
    ratio: u64,
    head_dim: u64,
    coefficient: u64,
) {
    tensors.extend([
        TensorFixture::new(
            &format!("{prefix}.ape"),
            "F32",
            [ratio, coefficient * head_dim],
        ),
        TensorFixture::new(
            &format!("{prefix}.wkv.weight"),
            "BF16",
            [coefficient * head_dim, HIDDEN],
        ),
        TensorFixture::new(
            &format!("{prefix}.wgate.weight"),
            "BF16",
            [coefficient * head_dim, HIDDEN],
        ),
        TensorFixture::new(&format!("{prefix}.norm.weight"), "BF16", [head_dim]),
    ]);
}

fn deepseek_tensor_fixtures(
    expert_weight_dtype: &'static str,
    embedding_shape: [u64; 2],
) -> Vec<TensorFixture> {
    let mix = (2 + STREAMS) * STREAMS;
    let mut tensors = vec![
        TensorFixture::new("embed.weight", "BF16", embedding_shape),
        TensorFixture::new("norm.weight", "BF16", [HIDDEN]),
        TensorFixture::new("head.weight", "BF16", [VOCABULARY, HIDDEN]),
        TensorFixture::new("hc_head_base", "F32", [STREAMS]),
        TensorFixture::new("hc_head_fn", "F32", [STREAMS, STREAMS * HIDDEN]),
        TensorFixture::new("hc_head_scale", "F32", [1]),
    ];
    for layer in 0..LAYERS {
        let p = format!("layers.{layer}");
        for site in ["attn", "ffn"] {
            tensors.extend([
                TensorFixture::new(&format!("{p}.hc_{site}_base"), "F32", [mix]),
                TensorFixture::new(&format!("{p}.hc_{site}_fn"), "F32", [mix, STREAMS * HIDDEN]),
                TensorFixture::new(&format!("{p}.hc_{site}_scale"), "F32", [3]),
                TensorFixture::new(&format!("{p}.{site}_norm.weight"), "BF16", [HIDDEN]),
            ]);
        }
        let a = format!("{p}.attn");
        tensors.push(TensorFixture::new(&format!("{a}.attn_sink"), "F32", [2]));
        fp8_fixture(&mut tensors, &format!("{a}.wq_a"), 128, HIDDEN);
        tensors.push(TensorFixture::new(
            &format!("{a}.q_norm.weight"),
            "BF16",
            [128],
        ));
        fp8_fixture(&mut tensors, &format!("{a}.wq_b"), 2 * 128, 128);
        fp8_fixture(&mut tensors, &format!("{a}.wkv"), 128, HIDDEN);
        tensors.push(TensorFixture::new(
            &format!("{a}.kv_norm.weight"),
            "BF16",
            [128],
        ));
        fp8_fixture(&mut tensors, &format!("{a}.wo_a"), 2 * 128, 2 * 128 / 2);
        fp8_fixture(&mut tensors, &format!("{a}.wo_b"), HIDDEN, 2 * 128);
        let ratio = u64::from(COMPRESS_RATIOS[layer as usize]);
        if ratio != 0 {
            let coefficient = if ratio == 4 { 2 } else { 1 };
            compressor_fixture(
                &mut tensors,
                &format!("{a}.compressor"),
                ratio,
                128,
                coefficient,
            );
            if ratio == 4 {
                tensors.push(TensorFixture::new(
                    &format!("{a}.indexer.weights_proj.weight"),
                    "BF16",
                    [2, HIDDEN],
                ));
                fp8_fixture(&mut tensors, &format!("{a}.indexer.wq_b"), 2 * 128, 128);
                compressor_fixture(
                    &mut tensors,
                    &format!("{a}.indexer.compressor"),
                    ratio,
                    128,
                    2,
                );
            }
        }
        let f = format!("{p}.ffn");
        tensors.push(TensorFixture::new(
            &format!("{f}.gate.weight"),
            "BF16",
            [EXPERTS, HIDDEN],
        ));
        if layer < 1 {
            tensors.push(TensorFixture::new(
                &format!("{f}.gate.tid2eid"),
                "I64",
                [VOCABULARY, TOP_K],
            ));
        } else {
            tensors.push(TensorFixture::new(
                &format!("{f}.gate.bias"),
                "F32",
                [EXPERTS],
            ));
        }
        for expert in 0..EXPERTS {
            for (projection, rows, columns) in [
                ("w1", HIDDEN, HIDDEN),
                ("w3", HIDDEN, HIDDEN),
                ("w2", HIDDEN, HIDDEN),
            ] {
                let prefix = format!("{f}.experts.{expert}.{projection}");
                tensors.push(TensorFixture::quantized(
                    &format!("{prefix}.weight"),
                    expert_weight_dtype,
                    [rows, columns / 2],
                ));
                tensors.push(TensorFixture::quantized(
                    &format!("{prefix}.scale"),
                    "F8_E8M0",
                    [rows, columns / 32],
                ));
            }
        }
        for projection in ["w1", "w3", "w2"] {
            fp8_fixture(
                &mut tensors,
                &format!("{f}.shared_experts.{projection}"),
                HIDDEN,
                HIDDEN,
            );
        }
    }
    tensors
}

fn realistic_deepseek_v4_checkpoint_with_options(
    expert_weight_dtype: &'static str,
    mtp_names: &[&str],
    embedding_shape: [u64; 2],
) -> (tempfile::TempDir, CheckpointIndex) {
    let mut tensors = deepseek_tensor_fixtures(expert_weight_dtype, embedding_shape);
    tensors.extend(mtp_names.iter().map(|name| TensorFixture::f32(name)));

    let directory = require_ok(tempfile::tempdir());
    let mut header = serde_json::Map::new();
    let mut offset = 0_u64;
    for tensor in tensors {
        let end = offset + tensor.byte_len;
        header.insert(
            tensor.name,
            serde_json::json!({
                "dtype": tensor.dtype,
                "shape": tensor.shape,
                "data_offsets": [offset, end]
            }),
        );
        offset = end;
    }
    let header = require_ok(serde_json::to_vec(&header));
    let path = directory.path().join("model.safetensors");
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend_from_slice(&header);
    require_ok(fs::write(&path, bytes));
    let file = require_ok(fs::OpenOptions::new().write(true).open(&path));
    require_ok(file.set_len(8 + header.len() as u64 + offset));
    let index = require_ok(CheckpointIndex::open(CheckpointSource::SingleFile(path)));
    (directory, index)
}

impl TensorFixture {
    fn f32(name: &str) -> Self {
        Self::new(name, "F32", [1])
    }

    fn quantized(name: &str, dtype: &'static str, shape: [u64; 2]) -> Self {
        Self::new(name, dtype, shape)
    }

    fn new<const N: usize>(name: &str, dtype: &'static str, shape: [u64; N]) -> Self {
        let bytes_per_element = match dtype {
            "BF16" => 2,
            "F32" => 4,
            "I64" => 8,
            "I8" | "F8_E4M3" | "F8_E8M0" => 1,
            _ => 1,
        };
        Self {
            name: name.to_owned(),
            dtype,
            shape: shape.to_vec(),
            byte_len: shape.iter().product::<u64>() * bytes_per_element,
        }
    }
}

fn deepseek_v4_config_value() -> serde_json::Value {
    serde_json::json!({
        "num_hidden_layers": 3,
        "n_routed_experts": 4,
        "num_experts_per_tok": 2,
        "n_shared_experts": 1,
        "hidden_size": 128,
        "vocab_size": 16,
        "num_nextn_predict_layers": 1,
        "moe_intermediate_size": 128,
        "num_hash_layers": 1,
        "num_attention_heads": 2,
        "head_dim": 128,
        "qk_rope_head_dim": 64,
        "q_lora_rank": 128,
        "o_groups": 2,
        "o_lora_rank": 128,
        "sliding_window": 8,
        "compress_ratios": [0, 4, 128, 0],
        "index_n_heads": 2,
        "index_head_dim": 128,
        "index_topk": 4,
        "hc_mult": 2,
        "hc_eps": 1e-6,
        "hc_sinkhorn_iters": 20,
        "rms_norm_eps": 1e-6,
        "scoring_func": "sqrtsoftplus",
        "routed_scaling_factor": 1.5,
        "norm_topk_prob": true,
        "rope_theta": 10000,
        "compress_rope_theta": 160000,
        "rope_scaling": {
            "type": "yarn",
            "factor": 16,
            "original_max_position_embeddings": 512,
            "beta_fast": 32,
            "beta_slow": 1
        },
        "swiglu_limit": 10.0,
        "expert_dtype": "fp4",
        "quantization_config": {
            "weight_block_size": [128, 128],
            "scale_fmt": "ue8m0"
        }
    })
}

fn deepseek_v4_config_from(value: serde_json::Value) -> DeepSeekV4FlashConfig {
    require_ok(serde_json::from_value(value))
}

fn deepseek_v4_config() -> DeepSeekV4FlashConfig {
    deepseek_v4_config_from(deepseek_v4_config_value())
}

#[test]
fn synthetic_adapter_builds_expert_groups_through_the_public_trait() {
    let config = SyntheticMoeConfig::tiny();
    let (_directory, checkpoint) = checkpoint(&synthetic_names(&config));
    let adapter: &dyn ModelAdapter<SyntheticMoeConfig> = &SyntheticMoeAdapter;
    let plan = require_ok(adapter.build_plan(&config, &checkpoint));
    let expert = plan.operations()[3]
        .expert_execution()
        .expect("expert semantics");
    assert_eq!(
        expert.weight_source(),
        atlas_core::RoutingWeightSource::Normalized
    );
    assert_eq!(
        expert.weight_placement(),
        atlas_core::RoutingWeightPlacement::AfterDown
    );
    assert!(matches!(
        plan.operations()[1].attention(),
        Some(atlas_core::AttentionPlan::DensePrefix(_))
    ));
    assert!(
        matches!(plan.operations()[2].routing(),Some(atlas_core::RoutingPlan::Dense(p)) if p.hidden_size()==8 && p.top_k()==2 && p.normalization()==atlas_core::RoutingNormalization::SelectedSoftmax)
    );

    assert!(
        plan.weight_groups()
            .any(|group| matches!(group.kind(), WeightGroupKind::Expert { .. }))
    );
    assert!(matches!(
        plan.operations()[0].kind(),
        OperationKind::Embedding
    ));
    assert!(matches!(
        plan.operations().last().map(|op| op.kind()),
        Some(OperationKind::LanguageModelHead)
    ));
}
#[test]
fn synthetic_router_metadata_cannot_disagree_with_router_weights_or_expert_order() {
    let config = SyntheticMoeConfig::tiny();
    let (_directory, index) = checkpoint(&synthetic_names(&config));
    let plan = require_ok(SyntheticMoeAdapter.build_plan(&config, &index));
    let router_group = plan.operations()[2]
        .required_weight_groups()
        .next()
        .expect("router");
    let candidates: Vec<_> = plan.operations()[3]
        .routed_weight_groups()
        .expect("experts")
        .candidates()
        .collect();
    for case in 0..3 {
        let mut operations = plan.operations().to_vec();
        let mut selected = candidates.clone();
        if case == 1 {
            selected.reverse();
        }
        let metadata = require_ok(atlas_core::DenseRoutingPlan::new(
            if case == 0 { 7 } else { 8 },
            selected,
            if case == 2 { 1 } else { 2 },
            atlas_core::RoutingNormalization::SelectedSoftmax,
        ));
        operations[2] = atlas_core::Operation::with_routing(
            0,
            router_group,
            atlas_core::RoutingPlan::Dense(metadata),
        );
        assert!(
            atlas_core::ModelPlan::new(
                "bad routing",
                plan.tensors().cloned().collect(),
                plan.weight_groups().cloned().collect(),
                operations
            )
            .is_err()
        );
    }
}

const SITES: [HyperConnectionSite; 2] = [
    HyperConnectionSite::Attention,
    HyperConnectionSite::FeedForward,
];

fn expected_operation_kinds() -> Vec<OperationKind> {
    let mut kinds = vec![OperationKind::Embedding];
    for layer in 0..LAYERS {
        kinds.extend([
            OperationKind::StreamMix {
                layer,
                site: HyperConnectionSite::Attention,
            },
            OperationKind::Attention { layer },
            OperationKind::StreamCombine {
                layer,
                site: HyperConnectionSite::Attention,
            },
            OperationKind::StreamMix {
                layer,
                site: HyperConnectionSite::FeedForward,
            },
            OperationKind::Routing { layer },
            OperationKind::SparseExperts { layer },
            OperationKind::StreamCombine {
                layer,
                site: HyperConnectionSite::FeedForward,
            },
        ]);
    }
    kinds.extend([
        OperationKind::StreamCollapse,
        OperationKind::FinalNormalization,
        OperationKind::LanguageModelHead,
    ]);
    kinds
}

fn deepseek_plan() -> atlas_core::ModelPlan {
    let (_directory, checkpoint) = realistic_deepseek_v4_checkpoint("I8");
    require_ok(DeepSeekV4FlashAdapter.build_plan(&deepseek_v4_config(), &checkpoint))
}

fn operation_of(plan: &atlas_core::ModelPlan, kind: OperationKind) -> &atlas_core::Operation {
    match plan.operations().iter().find(|op| op.kind() == &kind) {
        Some(value) => value,
        None => panic!("operation {kind:?} missing from the plan"),
    }
}

fn required_members(
    plan: &atlas_core::ModelPlan,
    kind: OperationKind,
) -> (WeightGroupKind, Vec<(String, TensorRole)>) {
    let operation = operation_of(plan, kind);
    let mut required = operation.required_weight_groups();
    let id = match required.next() {
        Some(value) => value,
        None => panic!("operation has no required group"),
    };
    assert!(required.next().is_none(), "exactly one required group");
    group_members(plan, id)
}

fn group_members(
    plan: &atlas_core::ModelPlan,
    id: atlas_core::WeightGroupId,
) -> (WeightGroupKind, Vec<(String, TensorRole)>) {
    let group = match plan.weight_group(id) {
        Some(value) => value,
        None => panic!("group {id:?} missing from the plan"),
    };
    let mut members: Vec<(String, TensorRole)> = group
        .members()
        .map(|member| {
            let name = match plan.tensor(member.tensor()) {
                Some(tensor) => tensor.name().to_owned(),
                None => panic!("member tensor missing from the plan"),
            };
            (name, member.role())
        })
        .collect();
    members.sort();
    (group.kind().clone(), members)
}

fn named(entries: &[(&str, TensorRole)]) -> Vec<(String, TensorRole)> {
    let mut members: Vec<(String, TensorRole)> = entries
        .iter()
        .map(|(name, role)| ((*name).to_owned(), *role))
        .collect();
    members.sort();
    members
}

#[test]
fn deepseek_adapter_keeps_model_specific_names_at_the_adapter_boundary() {
    let (_directory, checkpoint) = realistic_deepseek_v4_checkpoint("I8");
    let plan = require_ok(DeepSeekV4FlashAdapter.build_plan(&deepseek_v4_config(), &checkpoint));

    assert_eq!(plan.name(), "deepseek-v4-flash");
    let expected_tensors = deepseek_tensor_fixtures("I8", [VOCABULARY, HIDDEN]).len();
    assert_eq!(plan.tensors().count(), expected_tensors);
    assert!(plan.tensors().any(|tensor| tensor.name() == "norm.weight"));
    assert!(
        !plan
            .tensors()
            .any(|tensor| tensor.name().starts_with("mtp."))
    );

    let weight = match plan
        .tensors()
        .find(|tensor| tensor.name() == "layers.0.ffn.experts.0.w1.weight")
    {
        Some(value) => value,
        None => panic!("quantized expert weight missing from plan"),
    };
    let scale_id = Some(atlas_core::TensorId::from_name(
        "layers.0.ffn.experts.0.w1.scale",
    ));
    assert_eq!(
        weight.quantization().map(|metadata| metadata.block_size()),
        Some([1, 32])
    );
    assert_eq!(
        weight.quantization().and_then(|metadata| metadata.scale()),
        scale_id
    );
    assert_eq!(weight.stored_dtype(), StoredDType::I8);
    assert_eq!(weight.shape(), &[128, 64]);
    assert_eq!(
        weight.logical_element_kind(),
        LogicalElementKind::Float4E2M1
    );
    assert_eq!(weight.logical_shape(), &[128, 128]);
    let packed = match weight.packed_layout() {
        Some(value) => value,
        None => panic!("packed FP4 expert layout missing"),
    };
    assert_eq!(packed.packed_axis(), 1);
    assert_eq!(packed.elements_per_storage_element(), 2);
    assert_eq!(packed.element_order(), PackedElementOrder::LowThenHigh);

    let attention = match plan
        .tensors()
        .find(|tensor| tensor.name() == "layers.0.attn.wkv.weight")
    {
        Some(value) => value,
        None => panic!("FP8 attention weight missing from plan"),
    };
    assert_eq!(attention.stored_dtype(), StoredDType::F8E4M3);
    assert_eq!(attention.shape(), &[128, 128]);
    assert_eq!(attention.logical_shape(), &[128, 128]);
    assert_eq!(attention.packed_layout(), None);
    assert_eq!(
        attention
            .quantization()
            .map(|metadata| metadata.block_size()),
        Some([128, 128])
    );

    let expert = match plan
        .weight_groups()
        .find(|group| matches!(group.kind(), WeightGroupKind::Expert { .. }))
    {
        Some(value) => value,
        None => panic!("expert weight group missing"),
    };
    let roles: Vec<TensorRole> = expert.members().map(|member| member.role()).collect();
    for role in [
        TensorRole::ExpertGateWeight,
        TensorRole::ExpertGateScale,
        TensorRole::ExpertUpWeight,
        TensorRole::ExpertUpScale,
        TensorRole::ExpertDownWeight,
        TensorRole::ExpertDownScale,
    ] {
        assert!(roles.contains(&role), "{role:?}");
    }
    assert!(matches!(
        plan.exclusions(),
        [exclusion]
            if exclusion.namespace_prefix() == "mtp."
                && exclusion.tensor_count() == 1
                && exclusion.reason() == PlanExclusionReason::UnsupportedExecutionScope
    ));
}

#[test]
fn deepseek_adapter_emits_the_position_zero_operation_order() {
    let plan = deepseek_plan();
    let kinds: Vec<OperationKind> = plan
        .operations()
        .iter()
        .map(|operation| operation.kind().clone())
        .collect();

    assert_eq!(kinds, expected_operation_kinds());
    assert_eq!(kinds.len(), 1 + LAYERS as usize * 7 + 3);
    assert_eq!(plan.residual_streams().get(), STREAMS as u32);
    assert_eq!(
        plan.quantized_input_policy(),
        atlas_core::QuantizedInputPolicy::NoneF32
    );
    require_ok(plan.validate_stream_topology());
}

#[test]
fn deepseek_stream_operations_carry_the_configured_epsilons_and_iterations() {
    // Distinct values prove which config field feeds which plan field: the
    // reference uses one RMS epsilon for the HC norm, the site norm and the
    // final norm, and `hc_eps` only inside hc_pre/hc_post/hc_head.
    let mut value = deepseek_v4_config_value();
    value["rms_norm_eps"] = serde_json::json!(1e-5);
    value["hc_eps"] = serde_json::json!(1e-7);
    value["hc_sinkhorn_iters"] = serde_json::json!(7);
    let (_directory, checkpoint) = realistic_deepseek_v4_checkpoint("I8");
    let plan =
        require_ok(DeepSeekV4FlashAdapter.build_plan(&deepseek_v4_config_from(value), &checkpoint));
    let mix = require_ok(atlas_core::HyperConnectionPlan::new(
        STREAMS as u32,
        HIDDEN,
        7,
        1e-5,
        1e-7,
        1e-5,
    ));
    for layer in 0..LAYERS {
        for site in SITES {
            assert_eq!(
                operation_of(&plan, OperationKind::StreamMix { layer, site }).hyper_connection(),
                Some(mix)
            );
            assert_eq!(
                operation_of(&plan, OperationKind::StreamCombine { layer, site })
                    .hyper_connection(),
                Some(mix)
            );
        }
    }
    assert_eq!(
        operation_of(&plan, OperationKind::StreamCollapse).stream_collapse(),
        Some(require_ok(atlas_core::StreamCollapsePlan::new(
            STREAMS as u32,
            HIDDEN,
            1e-5,
            1e-7
        )))
    );
    assert_eq!(
        operation_of(&plan, OperationKind::FinalNormalization).normalization(),
        Some(atlas_core::NormalizationPlan::Rms(require_ok(
            atlas_core::RmsNormalizationPlan::new(HIDDEN, 1e-5)
        )))
    );
    for layer in 0..LAYERS {
        match operation_of(&plan, OperationKind::Attention { layer }).attention() {
            Some(atlas_core::AttentionPlan::LatentSink(attention)) => {
                assert_eq!(attention.epsilon(), 1e-5);
            }
            other => panic!("layer {layer} attention is {other:?}"),
        }
    }
}

fn expected_latent_plan(layer: u32) -> atlas_core::LatentSinkAttentionPlan {
    use atlas_core::{
        AttentionCompression, CompressorGeometry, IndexerGeometry, RopePlan, YarnPlan,
    };
    let yarn = require_ok(YarnPlan::new(16.0, 512, 32.0, 1.0));
    let (rope, compression) = match layer {
        0 => (
            require_ok(RopePlan::new(10000.0, None)),
            AttentionCompression::None,
        ),
        1 => (
            require_ok(RopePlan::new(160000.0, Some(yarn))),
            require_ok(AttentionCompression::compressed(
                4,
                require_ok(CompressorGeometry::new(128, 2)),
                Some(require_ok(IndexerGeometry::new(
                    2,
                    128,
                    require_ok(CompressorGeometry::new(128, 2)),
                ))),
            )),
        ),
        _ => (
            require_ok(RopePlan::new(160000.0, Some(yarn))),
            require_ok(AttentionCompression::compressed(
                128,
                require_ok(CompressorGeometry::new(128, 1)),
                None,
            )),
        ),
    };
    require_ok(atlas_core::LatentSinkAttentionPlan::new(
        HIDDEN,
        2,
        128,
        64,
        128,
        2,
        128,
        1e-6,
        8,
        rope,
        compression,
    ))
}

#[test]
fn deepseek_attention_plans_follow_compress_ratios_and_rope() {
    let plan = deepseek_plan();
    for layer in 0..LAYERS {
        assert_eq!(
            operation_of(&plan, OperationKind::Attention { layer }).attention(),
            Some(atlas_core::AttentionPlan::LatentSink(expected_latent_plan(
                layer
            ))),
            "layer {layer}"
        );
    }
}

#[test]
fn deepseek_attention_groups_hold_latent_tensors_but_no_stream_or_site_norm_tensors() {
    let plan = deepseek_plan();
    for (layer, expected_members) in [(0_u32, 13_usize), (1, 24), (2, 17)] {
        let (kind, members) = required_members(&plan, OperationKind::Attention { layer });
        assert_eq!(kind, WeightGroupKind::Attention { layer });
        assert_eq!(members.len(), expected_members, "layer {layer}");
        for (name, _) in &members {
            assert!(
                name.starts_with(&format!("layers.{layer}.attn.")),
                "{name} is not an attention tensor"
            );
        }
        let has = |name: &str, role: TensorRole| {
            members.contains(&(format!("layers.{layer}.attn.{name}"), role))
        };
        assert!(has("attn_sink", TensorRole::AttentionSink));
        assert!(has("wq_a.weight", TensorRole::QueryDownWeight));
        assert!(has("wq_a.scale", TensorRole::QueryDownScale));
        assert!(has("wo_a.weight", TensorRole::OutputDownWeight));
        assert!(has("wo_b.scale", TensorRole::OutputUpScale));
        assert!(has("q_norm.weight", TensorRole::QueryNormalization));
        assert!(has("kv_norm.weight", TensorRole::KeyValueNormalization));
        assert_eq!(
            has("compressor.ape", TensorRole::CompressorPositionBias),
            layer != 0
        );
        assert_eq!(
            has("indexer.wq_b.weight", TensorRole::IndexerQueryUpWeight),
            layer == 1
        );
        assert_eq!(
            has(
                "indexer.compressor.norm.weight",
                TensorRole::IndexerCompressorNormalization
            ),
            layer == 1
        );
    }
}

#[test]
fn deepseek_hyper_connection_stream_collapse_head_and_norm_groups_are_regrouped() {
    let plan = deepseek_plan();
    for layer in 0..LAYERS {
        for (site, label, norm) in [
            (HyperConnectionSite::Attention, "attn", "attn_norm"),
            (HyperConnectionSite::FeedForward, "ffn", "ffn_norm"),
        ] {
            let (kind, members) = required_members(&plan, OperationKind::StreamMix { layer, site });
            assert_eq!(kind, WeightGroupKind::HyperConnection { layer, site });
            let p = format!("layers.{layer}");
            assert_eq!(
                members,
                named(&[
                    (&format!("{p}.hc_{label}_fn"), TensorRole::Weight),
                    (&format!("{p}.hc_{label}_base"), TensorRole::Auxiliary),
                    (&format!("{p}.hc_{label}_scale"), TensorRole::Auxiliary),
                    (&format!("{p}.{norm}.weight"), TensorRole::Normalization),
                ])
            );
            assert_eq!(
                operation_of(&plan, OperationKind::StreamCombine { layer, site })
                    .required_weight_groups()
                    .len(),
                0
            );
        }
    }
    let (kind, members) = required_members(&plan, OperationKind::StreamCollapse);
    assert_eq!(kind, WeightGroupKind::StreamCollapse);
    assert_eq!(
        members,
        named(&[
            ("hc_head_fn", TensorRole::Weight),
            ("hc_head_base", TensorRole::Auxiliary),
            ("hc_head_scale", TensorRole::Auxiliary),
        ])
    );
    let (kind, members) = required_members(&plan, OperationKind::LanguageModelHead);
    assert_eq!(kind, WeightGroupKind::LanguageModelHead);
    assert_eq!(members, named(&[("head.weight", TensorRole::Weight)]));
    let (kind, members) = required_members(&plan, OperationKind::FinalNormalization);
    assert_eq!(kind, WeightGroupKind::Normalization);
    assert_eq!(
        members,
        named(&[("norm.weight", TensorRole::Normalization)])
    );
    assert!(
        plan.weight_groups()
            .all(|group| !matches!(group.kind(), WeightGroupKind::FeedForwardAuxiliary { .. }))
    );
}

#[test]
fn deepseek_routing_is_hashed_for_hash_layers_and_scored_after() {
    use atlas_core::{
        HashedRoutingPlan, RoutingPlan, RoutingScore, RoutingWeightNormalization, ScoredRoutingPlan,
    };
    let plan = deepseek_plan();
    for layer in 0..LAYERS {
        let sparse = operation_of(&plan, OperationKind::SparseExperts { layer });
        let candidates: Vec<_> = match sparse.routed_weight_groups() {
            Some(routed) => routed.candidates().collect(),
            None => panic!("routed candidates missing"),
        };
        let expected = if layer < 1 {
            RoutingPlan::Hashed(require_ok(HashedRoutingPlan::new(
                HIDDEN,
                candidates,
                TOP_K as usize,
                VOCABULARY,
                RoutingScore::SqrtSoftplus,
                RoutingWeightNormalization::Sum,
                1.5,
            )))
        } else {
            RoutingPlan::Scored(require_ok(ScoredRoutingPlan::new(
                HIDDEN,
                candidates,
                TOP_K as usize,
                RoutingScore::SqrtSoftplus,
                true,
                RoutingWeightNormalization::Sum,
                1.5,
            )))
        };
        let operation = operation_of(&plan, OperationKind::Routing { layer });
        assert_eq!(operation.routing(), Some(&expected), "layer {layer}");
        let (kind, members) = required_members(&plan, OperationKind::Routing { layer });
        assert_eq!(kind, WeightGroupKind::Router { layer });
        let state = if layer < 1 {
            (
                format!("layers.{layer}.ffn.gate.tid2eid"),
                TensorRole::RouterHashTable,
            )
        } else {
            (
                format!("layers.{layer}.ffn.gate.bias"),
                TensorRole::RouterSelectionBias,
            )
        };
        let mut expected_members = vec![
            (
                format!("layers.{layer}.ffn.gate.weight"),
                TensorRole::Weight,
            ),
            state,
        ];
        expected_members.sort();
        assert_eq!(members, expected_members);
    }
}

#[test]
fn deepseek_sparse_experts_list_candidates_in_ascending_expert_order_with_a_shared_expert() {
    let plan = deepseek_plan();
    for layer in 0..LAYERS {
        let sparse = operation_of(&plan, OperationKind::SparseExperts { layer });
        let routed = match sparse.routed_weight_groups() {
            Some(value) => value,
            None => panic!("routed candidates missing"),
        };
        assert_eq!(routed.max_active(), TOP_K as usize);
        let experts: Vec<u32> = routed
            .candidates()
            .map(|id| match plan.weight_group(id).map(|group| group.kind()) {
                Some(WeightGroupKind::Expert { layer: l, expert }) if *l == layer => *expert,
                other => panic!("candidate {id:?} is {other:?}"),
            })
            .collect();
        assert_eq!(experts, (0..EXPERTS as u32).collect::<Vec<_>>());

        let shared_ids: Vec<_> = sparse.required_weight_groups().collect();
        assert_eq!(shared_ids.len(), 1, "only the shared expert is required");
        assert_eq!(
            plan.weight_group(shared_ids[0]).map(|group| group.kind()),
            Some(&WeightGroupKind::SharedExpert { layer })
        );
        let expert = match sparse.expert_execution() {
            Some(value) => value,
            None => panic!("expert plan missing"),
        };
        assert_eq!(
            expert.weight_source(),
            atlas_core::RoutingWeightSource::Normalized
        );
        assert_eq!(
            expert.weight_placement(),
            atlas_core::RoutingWeightPlacement::BeforeDown
        );
        assert_eq!(expert.clamp_limit(), 10.0);
        assert_eq!(expert.hidden_size(), HIDDEN);
        assert_eq!(expert.intermediate_size(), 128);
        assert_eq!(expert.shared_group(), Some(shared_ids[0]));
    }
}

#[test]
fn deepseek_plan_binds_every_non_mtp_checkpoint_tensor_exactly_once() {
    let plan = deepseek_plan();
    let mut expected: Vec<String> = deepseek_tensor_fixtures("I8", [VOCABULARY, HIDDEN])
        .into_iter()
        .map(|tensor| tensor.name)
        .collect();
    expected.sort();
    let mut planned: Vec<String> = plan
        .tensors()
        .map(|tensor| tensor.name().to_owned())
        .collect();
    planned.sort();
    assert_eq!(planned, expected);

    let mut grouped = Vec::new();
    for group in plan.weight_groups() {
        grouped.extend(group.tensors());
    }
    let grouped_count = grouped.len();
    grouped.sort();
    grouped.dedup();
    assert_eq!(grouped.len(), grouped_count, "a tensor sits in two groups");
    assert_eq!(grouped.len(), plan.tensors().count(), "an unbound tensor");
}

#[test]
fn deepseek_normalization_follows_scoring_function_and_norm_topk_prob() {
    use atlas_core::{RoutingPlan, RoutingScore, RoutingWeightNormalization};
    let build = |scoring: &str, norm_topk_prob: bool| {
        let mut value = deepseek_v4_config_value();
        value["scoring_func"] = serde_json::json!(scoring);
        value["norm_topk_prob"] = serde_json::json!(norm_topk_prob);
        let (_directory, checkpoint) = realistic_deepseek_v4_checkpoint("I8");
        DeepSeekV4FlashAdapter.build_plan(&deepseek_v4_config_from(value), &checkpoint)
    };
    for (scoring, expected_score) in [
        ("sigmoid", RoutingScore::Sigmoid),
        ("sqrtsoftplus", RoutingScore::SqrtSoftplus),
    ] {
        let plan = require_ok(build(scoring, true));
        match operation_of(&plan, OperationKind::Routing { layer: 1 }).routing() {
            Some(RoutingPlan::Scored(scored)) => {
                assert_eq!(scored.score(), expected_score);
                assert_eq!(scored.normalization(), RoutingWeightNormalization::Sum);
            }
            other => panic!("{other:?}"),
        }
    }
    let softmax = require_ok(build("softmax", false));
    match operation_of(&softmax, OperationKind::Routing { layer: 1 }).routing() {
        Some(RoutingPlan::Scored(scored)) => {
            assert_eq!(scored.score(), RoutingScore::Softmax);
            assert_eq!(scored.normalization(), RoutingWeightNormalization::None);
        }
        other => panic!("{other:?}"),
    }
    match operation_of(&softmax, OperationKind::Routing { layer: 0 }).routing() {
        Some(RoutingPlan::Hashed(hashed)) => {
            assert_eq!(hashed.score(), RoutingScore::Softmax);
            assert_eq!(hashed.normalization(), RoutingWeightNormalization::None);
        }
        other => panic!("{other:?}"),
    }
    // The reference normalizes exactly when the score is not softmax; a config
    // that says otherwise cannot be executed faithfully.
    assert!(matches!(
        build("softmax", true),
        Err(ModelError::NormTopkProbDisagreesWithReference {
            scoring_function: DeepSeekScoringFunction::Softmax,
            norm_topk_prob: true,
        })
    ));
    assert!(matches!(
        build("sqrtsoftplus", false),
        Err(ModelError::NormTopkProbDisagreesWithReference {
            scoring_function: DeepSeekScoringFunction::SqrtSoftplus,
            norm_topk_prob: false,
        })
    ));
}

fn config_error(mutate: impl FnOnce(&mut serde_json::Value)) -> ModelError {
    let mut value = deepseek_v4_config_value();
    mutate(&mut value);
    let config = deepseek_v4_config_from(value);
    match config.validate() {
        Ok(()) => panic!("config validation must fail"),
        Err(error) => error,
    }
}

#[test]
fn deepseek_config_validates_every_field_the_plan_needs() {
    require_ok(deepseek_v4_config().validate());
    assert!(matches!(
        config_error(|v| v["scoring_func"] = serde_json::json!("relu")),
        ModelError::UnsupportedScoringFunction { ref value } if value == "relu"
    ));
    assert!(matches!(
        config_error(|v| v["rope_scaling"]["type"] = serde_json::json!("linear")),
        ModelError::UnsupportedRopeScaling { ref kind } if kind == "linear"
    ));
    assert!(matches!(
        config_error(|v| v["compress_ratios"] = serde_json::json!([0, 4, 64, 0])),
        ModelError::UnsupportedCompressionRatio {
            layer: 2,
            ratio: 64
        }
    ));
    assert!(matches!(
        config_error(|v| v["compress_ratios"] = serde_json::json!([0, 4, 128])),
        ModelError::InvalidCompressionRatioCount {
            expected: 4,
            actual: 3
        }
    ));
    for (field, value) in [
        ("hc_sinkhorn_iters", serde_json::json!(0)),
        ("qk_rope_head_dim", serde_json::json!(0)),
        ("sliding_window", serde_json::json!(0)),
        ("index_topk", serde_json::json!(0)),
    ] {
        assert!(
            matches!(
                config_error(|v| v[field] = value.clone()),
                ModelError::InvalidZero { field: actual } if actual == field
            ),
            "{field}"
        );
    }
    for (field, value) in [
        ("rms_norm_eps", serde_json::json!(0.0)),
        ("rms_norm_eps", serde_json::json!(-1e-6)),
        ("hc_eps", serde_json::json!(0.0)),
        ("routed_scaling_factor", serde_json::json!(0.0)),
        ("routed_scaling_factor", serde_json::json!(-1.5)),
        ("rope_theta", serde_json::json!(1.0)),
        ("compress_rope_theta", serde_json::json!(0.5)),
    ] {
        assert!(
            matches!(
                config_error(|v| v[field] = value.clone()),
                ModelError::InvalidConfigValue { field: actual, .. } if actual == field
            ),
            "{field} = {value}"
        );
    }
    for (path, value) in [
        ("factor", serde_json::json!(0.0)),
        ("original_max_position_embeddings", serde_json::json!(0)),
        ("beta_fast", serde_json::json!(-1.0)),
        ("beta_slow", serde_json::json!(0.0)),
    ] {
        assert!(
            matches!(
                config_error(|v| v["rope_scaling"][path] = value.clone()),
                ModelError::InvalidConfigValue {
                    field: "rope_scaling",
                    ..
                }
            ),
            "rope_scaling.{path}"
        );
    }
    for width in [3, 128, 130] {
        assert!(
            matches!(
                config_error(|v| v["qk_rope_head_dim"] = serde_json::json!(width)),
                ModelError::InvalidConfigValue {
                    field: "qk_rope_head_dim",
                    ..
                }
            ),
            "qk_rope_head_dim {width}"
        );
    }
    assert!(matches!(
        config_error(|v| v["hc_mult"] = serde_json::json!(1)),
        ModelError::InvalidConfigValue {
            field: "hc_mult",
            ..
        }
    ));
}

#[test]
fn deepseek_config_requires_every_new_field_to_be_present() {
    for field in [
        "scoring_func",
        "routed_scaling_factor",
        "norm_topk_prob",
        "rms_norm_eps",
        "hc_eps",
        "hc_sinkhorn_iters",
        "qk_rope_head_dim",
        "sliding_window",
        "index_topk",
        "rope_theta",
        "compress_rope_theta",
        "rope_scaling",
    ] {
        let mut value = deepseek_v4_config_value();
        if let Some(map) = value.as_object_mut() {
            map.remove(field);
        }
        assert!(
            serde_json::from_value::<DeepSeekV4FlashConfig>(value).is_err(),
            "missing {field} must not deserialize"
        );
    }
    for field in [
        "factor",
        "original_max_position_embeddings",
        "beta_fast",
        "beta_slow",
        "type",
    ] {
        let mut value = deepseek_v4_config_value();
        if let Some(map) = value["rope_scaling"].as_object_mut() {
            map.remove(field);
        }
        assert!(
            serde_json::from_value::<DeepSeekV4FlashConfig>(value).is_err(),
            "missing rope_scaling.{field} must not deserialize"
        );
    }
}

#[test]
fn deepseek_config_exposes_the_new_fields() {
    let config = deepseek_v4_config();
    assert_eq!(
        require_ok(config.scoring_function()),
        DeepSeekScoringFunction::SqrtSoftplus
    );
    assert_eq!(config.routed_scaling_factor(), 1.5);
    assert!(config.norm_topk_prob());
    assert_eq!(config.rms_norm_eps(), 1e-6);
    assert_eq!(config.hc_eps(), 1e-6);
    assert_eq!(config.hc_sinkhorn_iters(), 20);
    assert_eq!(config.rope_head_dim(), 64);
    assert_eq!(config.sliding_window(), 8);
    assert_eq!(config.index_topk(), 4);
    assert_eq!(config.rope_theta(), 10000.0);
    assert_eq!(config.compress_rope_theta(), 160000.0);
    assert_eq!(
        config.yarn(),
        DeepSeekYarn {
            factor: 16.0,
            original_max_position_embeddings: 512,
            beta_fast: 32.0,
            beta_slow: 1.0,
        }
    );
}

#[test]
fn deepseek_fp4_expert_rejects_an_incompatible_storage_dtype() {
    let config = deepseek_v4_config();
    let (_directory, checkpoint) = realistic_deepseek_v4_checkpoint("F8_E4M3");

    let result = DeepSeekV4FlashAdapter.build_plan(&config, &checkpoint);

    assert!(matches!(
        result,
        Err(ModelError::UnexpectedTensorDType {
            expected: StoredDType::I8,
            actual: StoredDType::F8E4M3,
            ..
        })
    ));
}

#[test]
fn deepseek_adapter_rejects_checkpoint_shape_not_declared_by_the_model() {
    let config = deepseek_v4_config();
    let (_directory, checkpoint) =
        realistic_deepseek_v4_checkpoint_with_options("I8", &["mtp.0.attn_norm.weight"], [1, 1]);

    let result = DeepSeekV4FlashAdapter.build_plan(&config, &checkpoint);

    assert!(matches!(
        result,
        Err(ModelError::UnexpectedTensorShape {
            ref name,
            ref expected,
            ref actual,
        }) if name == "embed.weight" && expected == &[16, 128] && actual == &[1, 1]
    ));
}

#[test]
fn deepseek_adapter_rejects_missing_configured_mtp_namespace() {
    let config = deepseek_v4_config();
    let (_directory, checkpoint) = realistic_deepseek_v4_checkpoint_with_mtp("I8", &[]);

    let result = DeepSeekV4FlashAdapter.build_plan(&config, &checkpoint);

    assert!(matches!(
        result,
        Err(ModelError::MtpLayerSetMismatch {
            configured_layers: 1,
            ref discovered_layers,
        }) if discovered_layers.is_empty()
    ));
}

#[test]
fn deepseek_adapter_rejects_an_unconfigured_or_malformed_mtp_namespace() {
    let config = deepseek_v4_config();
    let (_extra_directory, extra_checkpoint) =
        realistic_deepseek_v4_checkpoint_with_mtp("I8", &["mtp.0.weight", "mtp.1.weight"]);
    let extra = DeepSeekV4FlashAdapter.build_plan(&config, &extra_checkpoint);
    assert!(matches!(
        extra,
        Err(ModelError::MtpLayerSetMismatch {
            configured_layers: 1,
            ref discovered_layers,
        }) if discovered_layers == &[0, 1]
    ));

    let (_malformed_directory, malformed_checkpoint) =
        realistic_deepseek_v4_checkpoint_with_mtp("I8", &["mtp.next.weight"]);
    let malformed = DeepSeekV4FlashAdapter.build_plan(&config, &malformed_checkpoint);
    assert!(matches!(
        malformed,
        Err(ModelError::InvalidMtpTensorName { ref name }) if name == "mtp.next.weight"
    ));
}

#[test]
fn synthetic_plan_tensor_ids_do_not_change_when_unrelated_tensors_are_added() {
    let config = SyntheticMoeConfig::tiny();
    let names = synthetic_names(&config);
    let (_first_directory, first_checkpoint) = checkpoint(&names);
    let mut extended_names = names;
    extended_names.push("aaa.unrelated.weight".to_owned());
    let (_second_directory, second_checkpoint) = checkpoint(&extended_names);

    let first = require_ok(SyntheticMoeAdapter.build_plan(&config, &first_checkpoint));
    let second = require_ok(SyntheticMoeAdapter.build_plan(&config, &second_checkpoint));
    let first_id = first
        .tensors()
        .find(|tensor| tensor.name() == "token_embedding.weight")
        .map(|tensor| tensor.id());
    let second_id = second
        .tensors()
        .find(|tensor| tensor.name() == "token_embedding.weight")
        .map(|tensor| tensor.id());

    assert_eq!(first_id, second_id);
    assert_eq!(
        first_id,
        Some(atlas_core::TensorId::from_name("token_embedding.weight"))
    );
}

#[test]
fn synthetic_plan_tensor_ids_do_not_change_when_tensors_are_resharded() {
    let config = SyntheticMoeConfig::tiny();
    let names = synthetic_names(&config);
    let (_first_directory, first_checkpoint) = sharded_checkpoint(&names, false);
    let (_second_directory, second_checkpoint) = sharded_checkpoint(&names, true);

    let first = require_ok(SyntheticMoeAdapter.build_plan(&config, &first_checkpoint));
    let second = require_ok(SyntheticMoeAdapter.build_plan(&config, &second_checkpoint));
    let first_ids: Vec<_> = first
        .tensors()
        .map(|tensor| (tensor.name(), tensor.id()))
        .collect();
    let second_ids: Vec<_> = second
        .tensors()
        .map(|tensor| (tensor.name(), tensor.id()))
        .collect();

    assert_eq!(first_ids, second_ids);
}

#[test]
fn official_deepseek_v4_config_fields_deserialize_and_validate() {
    let json = r#"{
        "num_hidden_layers": 43,
        "n_routed_experts": 256,
        "num_experts_per_tok": 6,
        "n_shared_experts": 1,
        "hidden_size": 4096,
        "vocab_size": 129280,
        "num_nextn_predict_layers": 1,
        "moe_intermediate_size": 2048,
        "num_hash_layers": 3,
        "num_attention_heads": 64,
        "head_dim": 512,
        "qk_rope_head_dim": 64,
        "q_lora_rank": 1024,
        "o_groups": 8,
        "o_lora_rank": 1024,
        "sliding_window": 128,
        "compress_ratios": [0, 0, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 0],
        "index_n_heads": 64,
        "index_head_dim": 128,
        "index_topk": 512,
        "hc_mult": 4,
        "hc_eps": 1e-06,
        "hc_sinkhorn_iters": 20,
        "rms_norm_eps": 1e-06,
        "scoring_func": "sqrtsoftplus",
        "routed_scaling_factor": 1.5,
        "norm_topk_prob": true,
        "rope_theta": 10000,
        "compress_rope_theta": 160000,
        "rope_scaling": {
            "beta_fast": 32,
            "beta_slow": 1,
            "factor": 16,
            "original_max_position_embeddings": 65536,
            "type": "yarn"
        },
        "swiglu_limit": 10.0,
        "expert_dtype": "fp4",
        "quantization_config": {
            "weight_block_size": [128, 128],
            "scale_fmt": "ue8m0"
        }
    }"#;
    let config: DeepSeekV4FlashConfig = require_ok(serde_json::from_str(json));

    require_ok(config.validate());
    assert_eq!(config.layers(), 43);
    assert_eq!(config.experts(), 256);
    assert_eq!(config.top_k(), 6);
    assert_eq!(config.shared_experts(), Some(1));
    assert_eq!(config.nextn_predict_layers(), 1);
    assert_eq!(config.weight_block_size(), Some([128, 128]));
    assert_eq!(config.expert_dtype(), DeepSeekExpertDType::Fp4);
    assert_eq!(config.scale_format(), Some(DeepSeekScaleFormat::Ue8m0));
    assert_eq!(
        require_ok(config.scoring_function()),
        DeepSeekScoringFunction::SqrtSoftplus
    );
    assert_eq!(config.routed_scaling_factor(), 1.5);
    assert!(config.norm_topk_prob());
    assert_eq!(config.rms_norm_eps(), 1e-6);
    assert_eq!(config.hc_eps(), 1e-6);
    assert_eq!(config.hc_sinkhorn_iters(), 20);
    assert_eq!(config.rope_head_dim(), 64);
    assert_eq!(config.sliding_window(), 128);
    assert_eq!(config.index_topk(), 512);
    assert_eq!(config.rope_theta(), 10000.0);
    assert_eq!(config.compress_rope_theta(), 160000.0);
    assert_eq!(config.swiglu_limit(), 10.0);
    assert_eq!(
        config.yarn(),
        DeepSeekYarn {
            factor: 16.0,
            original_max_position_embeddings: 65536,
            beta_fast: 32.0,
            beta_slow: 1.0,
        }
    );
}

#[test]
fn deepseek_v4_config_rejects_a_zero_quantization_block_dimension() {
    let mut value = deepseek_v4_config_value();
    value["quantization_config"]["weight_block_size"] = serde_json::json!([128, 0]);
    let config = deepseek_v4_config_from(value);

    assert!(matches!(
        config.validate(),
        Err(ModelError::InvalidWeightBlock {
            block_size: [128, 0]
        })
    ));
}

#[test]
fn synthetic_adapter_rejects_a_missing_required_tensor() {
    let config = SyntheticMoeConfig::tiny();
    let (_directory, checkpoint) = checkpoint(&["token_embedding.weight".to_owned()]);
    let result = SyntheticMoeAdapter.build_plan(&config, &checkpoint);

    assert!(result.is_err());
}

#[test]
fn adapters_declare_unquantized_f32_inputs_by_default() {
    let synthetic = SyntheticMoeConfig::tiny();
    let (_synthetic_directory, synthetic_checkpoint) = checkpoint(&synthetic_names(&synthetic));
    let synthetic_plan =
        require_ok(SyntheticMoeAdapter.build_plan(&synthetic, &synthetic_checkpoint));
    assert_eq!(
        synthetic_plan.quantized_input_policy(),
        atlas_core::QuantizedInputPolicy::NoneF32
    );

    let (_deepseek_directory, deepseek_checkpoint) = realistic_deepseek_v4_checkpoint("I8");
    let deepseek_plan =
        require_ok(DeepSeekV4FlashAdapter.build_plan(&deepseek_v4_config(), &deepseek_checkpoint));
    assert_eq!(
        deepseek_plan.quantized_input_policy(),
        atlas_core::QuantizedInputPolicy::NoneF32
    );
}
