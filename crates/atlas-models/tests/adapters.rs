use std::fs;

use atlas_checkpoint::{CheckpointIndex, CheckpointSource};
use atlas_core::{
    LogicalElementKind, OperationKind, PackedElementOrder, PlanExclusionReason, StoredDType,
    TensorRole, WeightGroupKind,
};
use atlas_models::{
    ModelAdapter, ModelError,
    deepseek_v4::{
        DeepSeekExpertDType, DeepSeekScaleFormat, DeepSeekV4FlashAdapter, DeepSeekV4FlashConfig,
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

fn realistic_deepseek_v4_checkpoint(
    expert_weight_dtype: &'static str,
) -> (tempfile::TempDir, CheckpointIndex) {
    realistic_deepseek_v4_checkpoint_with_options(
        expert_weight_dtype,
        &["mtp.0.attn_norm.weight"],
        [16, 8],
    )
}

fn realistic_deepseek_v4_checkpoint_with_mtp(
    expert_weight_dtype: &'static str,
    mtp_names: &[&str],
) -> (tempfile::TempDir, CheckpointIndex) {
    realistic_deepseek_v4_checkpoint_with_options(expert_weight_dtype, mtp_names, [16, 8])
}

fn realistic_deepseek_v4_checkpoint_with_options(
    expert_weight_dtype: &'static str,
    mtp_names: &[&str],
    embedding_shape: [u64; 2],
) -> (tempfile::TempDir, CheckpointIndex) {
    let mut tensors = vec![
        TensorFixture::new("embed.weight", "BF16", embedding_shape),
        TensorFixture::new("layers.0.attn.attn_sink", "F32", [2]),
        TensorFixture::new("layers.0.attn.q_norm.weight", "BF16", [4]),
        TensorFixture::new("layers.0.attn.kv_norm.weight", "BF16", [4]),
        TensorFixture::new("layers.0.attn.wq_a.weight", "F8_E4M3", [4, 8]),
        TensorFixture::new("layers.0.attn.wq_a.scale", "F8_E8M0", [2, 4]),
        TensorFixture::new("layers.0.attn.wq_b.weight", "F8_E4M3", [8, 4]),
        TensorFixture::new("layers.0.attn.wq_b.scale", "F8_E8M0", [4, 2]),
        TensorFixture::new("layers.0.attn.wkv.weight", "F8_E4M3", [4, 8]),
        TensorFixture::new("layers.0.attn.wkv.scale", "F8_E8M0", [2, 4]),
        TensorFixture::new("layers.0.attn.wo_a.weight", "F8_E4M3", [4, 8]),
        TensorFixture::new("layers.0.attn.wo_a.scale", "F8_E8M0", [2, 4]),
        TensorFixture::new("layers.0.attn.wo_b.weight", "F8_E4M3", [8, 4]),
        TensorFixture::new("layers.0.attn.wo_b.scale", "F8_E8M0", [4, 2]),
        TensorFixture::new("layers.0.attn_norm.weight", "BF16", [8]),
        TensorFixture::new("layers.0.hc_attn_base", "F32", [8]),
        TensorFixture::new("layers.0.hc_attn_fn", "F32", [8, 16]),
        TensorFixture::new("layers.0.hc_attn_scale", "F32", [3]),
        TensorFixture::new("layers.0.ffn.gate.weight", "BF16", [1, 8]),
        TensorFixture::new("layers.0.ffn.gate.bias", "F32", [1]),
    ];
    for (projection, weight_shape, scale_shape) in [
        ("w1", [4, 4], [4, 1]),
        ("w3", [4, 4], [4, 1]),
        ("w2", [8, 2], [8, 1]),
    ] {
        tensors.push(TensorFixture::quantized(
            &format!("layers.0.ffn.experts.0.{projection}.weight"),
            expert_weight_dtype,
            weight_shape,
        ));
        tensors.push(TensorFixture::quantized(
            &format!("layers.0.ffn.experts.0.{projection}.scale"),
            "F8_E8M0",
            scale_shape,
        ));
    }
    for projection in ["w1", "w2", "w3"] {
        let (weight_shape, scale_shape) = if projection == "w2" {
            ([8, 4], [4, 2])
        } else {
            ([4, 8], [2, 4])
        };
        tensors.push(TensorFixture::quantized(
            &format!("layers.0.ffn.shared_experts.{projection}.weight"),
            "F8_E4M3",
            weight_shape,
        ));
        tensors.push(TensorFixture::quantized(
            &format!("layers.0.ffn.shared_experts.{projection}.scale"),
            "F8_E8M0",
            scale_shape,
        ));
    }
    tensors.extend([
        TensorFixture::new("layers.0.ffn_norm.weight", "BF16", [8]),
        TensorFixture::new("layers.0.hc_ffn_base", "F32", [8]),
        TensorFixture::new("layers.0.hc_ffn_fn", "F32", [8, 16]),
        TensorFixture::new("layers.0.hc_ffn_scale", "F32", [3]),
        TensorFixture::new("norm.weight", "BF16", [8]),
        TensorFixture::new("head.weight", "BF16", [16, 8]),
        TensorFixture::new("hc_head_base", "F32", [2]),
        TensorFixture::new("hc_head_fn", "F32", [2, 16]),
        TensorFixture::new("hc_head_scale", "F32", [1]),
    ]);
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

fn deepseek_v4_config() -> DeepSeekV4FlashConfig {
    require_ok(serde_json::from_str(
        r#"{
            "num_hidden_layers": 1,
            "n_routed_experts": 1,
            "num_experts_per_tok": 1,
            "n_shared_experts": 1,
            "hidden_size": 8,
            "vocab_size": 16,
            "num_nextn_predict_layers": 1,
            "moe_intermediate_size": 4,
            "num_hash_layers": 0,
            "num_attention_heads": 2,
            "head_dim": 4,
            "q_lora_rank": 4,
            "o_groups": 1,
            "o_lora_rank": 4,
            "compress_ratios": [0, 0],
            "index_n_heads": 2,
            "index_head_dim": 2,
            "hc_mult": 2,
            "expert_dtype": "fp4",
            "quantization_config": {
                "weight_block_size": [2, 2],
                "scale_fmt": "ue8m0"
            }
        }"#,
    ))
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

#[test]
fn deepseek_adapter_keeps_model_specific_names_at_the_adapter_boundary() {
    let config = deepseek_v4_config();
    let (_directory, checkpoint) = realistic_deepseek_v4_checkpoint("I8");
    let plan = require_ok(DeepSeekV4FlashAdapter.build_plan(&config, &checkpoint));
    let expert = plan.operations()[3]
        .expert_execution()
        .expect("expert semantics");
    assert_eq!(
        expert.weight_placement(),
        atlas_core::RoutingWeightPlacement::BeforeDown
    );

    assert_eq!(plan.name(), "deepseek-v4-flash");
    assert_eq!(
        plan.operations()[1].attention(),
        Some(atlas_core::AttentionPlan::Unsupported)
    );
    assert_eq!(plan.tensors().count(), 41);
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
    assert!(matches!(
        plan.operations()[2].routing(),
        Some(atlas_core::RoutingPlan::Unsupported)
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
    assert_eq!(weight.shape(), &[4, 4]);
    assert_eq!(
        weight.logical_element_kind(),
        LogicalElementKind::Float4E2M1
    );
    assert_eq!(weight.logical_shape(), &[4, 8]);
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
    assert_eq!(attention.shape(), &[4, 8]);
    assert_eq!(attention.logical_shape(), &[4, 8]);
    assert_eq!(attention.packed_layout(), None);
    assert_eq!(
        attention
            .quantization()
            .map(|metadata| metadata.block_size()),
        Some([2, 2])
    );

    let sparse = match plan
        .operations()
        .iter()
        .find(|operation| matches!(operation.kind(), OperationKind::SparseExperts { .. }))
    {
        Some(value) => value,
        None => panic!("sparse-expert operation missing"),
    };
    let routed = match sparse.routed_weight_groups() {
        Some(value) => value,
        None => panic!("routed expert candidates missing"),
    };
    assert_eq!(routed.candidates().len(), 1);
    assert_eq!(routed.max_active(), 1);
    assert!(routed.candidates().all(|id| {
        plan.weight_groups()
            .find(|group| group.id() == id)
            .is_some_and(|group| matches!(group.kind(), WeightGroupKind::Expert { .. }))
    }));
    assert_eq!(sparse.required_weight_groups().len(), 2);
    assert!(
        sparse
            .required_weight_groups()
            .filter_map(|id| plan.weight_groups().find(|group| group.id() == id))
            .any(|group| matches!(group.kind(), WeightGroupKind::FeedForwardAuxiliary { .. }))
    );
    assert!(
        sparse
            .required_weight_groups()
            .filter_map(|id| plan.weight_groups().find(|group| group.id() == id))
            .any(|group| matches!(group.kind(), WeightGroupKind::SharedExpert { .. }))
    );
    let expert = match plan
        .weight_groups()
        .find(|group| matches!(group.kind(), WeightGroupKind::Expert { .. }))
    {
        Some(value) => value,
        None => panic!("expert weight group missing"),
    };
    let roles: Vec<TensorRole> = expert.members().map(|member| member.role()).collect();
    assert!(roles.contains(&TensorRole::ExpertGateWeight));
    assert!(roles.contains(&TensorRole::ExpertGateScale));
    assert!(roles.contains(&TensorRole::ExpertUpWeight));
    assert!(roles.contains(&TensorRole::ExpertUpScale));
    assert!(roles.contains(&TensorRole::ExpertDownWeight));
    assert!(roles.contains(&TensorRole::ExpertDownScale));
    assert!(matches!(
        plan.exclusions(),
        [exclusion]
            if exclusion.namespace_prefix() == "mtp."
                && exclusion.tensor_count() == 1
                && exclusion.reason() == PlanExclusionReason::UnsupportedExecutionScope
    ));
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
        }) if name == "embed.weight" && expected == &[16, 8] && actual == &[1, 1]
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
        "q_lora_rank": 1024,
        "o_groups": 8,
        "o_lora_rank": 1024,
        "compress_ratios": [0, 0, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 0],
        "index_n_heads": 64,
        "index_head_dim": 128,
        "hc_mult": 4,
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
}

#[test]
fn deepseek_v4_config_rejects_a_zero_quantization_block_dimension() {
    let json = r#"{
        "num_hidden_layers": 1,
        "n_routed_experts": 1,
        "num_experts_per_tok": 1,
        "n_shared_experts": 1,
        "hidden_size": 8,
        "vocab_size": 16,
        "num_nextn_predict_layers": 0,
        "moe_intermediate_size": 4,
        "num_hash_layers": 0,
        "num_attention_heads": 2,
        "head_dim": 4,
        "q_lora_rank": 4,
        "o_groups": 1,
        "o_lora_rank": 4,
        "compress_ratios": [0],
        "index_n_heads": 2,
        "index_head_dim": 2,
        "hc_mult": 2,
        "expert_dtype": "fp4",
        "quantization_config": {
            "weight_block_size": [128, 0],
            "scale_fmt": "ue8m0"
        }
    }"#;
    let config: DeepSeekV4FlashConfig = require_ok(serde_json::from_str(json));

    assert!(config.validate().is_err());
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
