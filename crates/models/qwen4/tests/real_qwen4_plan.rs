#![recursion_limit = "512"]

use std::{fs, path::PathBuf};

use atlas_checkpoint::{CheckpointIndex, CheckpointSource};
use atlas_core::{HyperConnectionSite, OperationKind, WeightGroupKind};
use atlas_model_api::ModelAdapter;
use atlas_model_qwen4::{Qwen4Adapter, Qwen4Config, Qwen4LayerKind};
use atlas_testkit::ok as require_ok;

fn root() -> PathBuf {
    match std::env::var_os("ATLAS_QWEN4_ROOT") {
        Some(value) => PathBuf::from(value),
        None => PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../../models/Qwen4-35B-A3B-OBLITERATED"),
    }
}

#[test]
#[ignore = "requires the local Qwen4-35B-A3B checkpoint"]
fn official_checkpoint_builds_and_validates_the_full_plan() {
    let root = root();
    let config: Qwen4Config = require_ok(serde_json::from_slice(&require_ok(fs::read(
        root.join("config.json"),
    ))));
    require_ok(config.validate());
    let checkpoint = require_ok(CheckpointIndex::open(CheckpointSource::Manifest(
        root.join("model.safetensors.index.json"),
    )));
    let plan = require_ok(Qwen4Adapter.build_plan(&config, &checkpoint));
    let operations = plan.operations();
    println!("operations: {}", operations.len());

    assert_eq!(operations[0].kind(), &OperationKind::Embedding);
    let tail = operations.len() - 2;
    assert_eq!(operations[tail].kind(), &OperationKind::StreamCollapse);
    assert_eq!(
        operations[tail + 1].kind(),
        &OperationKind::LanguageModelHead
    );
    assert!(
        operations
            .iter()
            .all(|op| op.kind() != &OperationKind::FinalNormalization)
    );

    let (attn, ffn) = (
        HyperConnectionSite::Attention,
        HyperConnectionSite::FeedForward,
    );
    let mut cursor = 1;
    for layer in 0..config.layers() {
        let mut expected = Vec::new();
        if layer == 1 {
            expected.push(OperationKind::NgramEmbedding { layer });
        }
        expected.push(OperationKind::StreamMix { layer, site: attn });
        expected.push(match config.layer_kind(layer) {
            Some(Qwen4LayerKind::LinearAttention) => OperationKind::TokenMix { layer },
            Some(Qwen4LayerKind::IndexedAttention) => OperationKind::Attention { layer },
            None => panic!("layer {layer} has no kind"),
        });
        expected.extend([
            OperationKind::StreamCombine { layer, site: attn },
            OperationKind::StreamMix { layer, site: ffn },
            OperationKind::Routing { layer },
            OperationKind::SparseExperts { layer },
            OperationKind::StreamCombine { layer, site: ffn },
        ]);
        let actual: Vec<_> = operations[cursor..cursor + expected.len()]
            .iter()
            .map(|op| op.kind().clone())
            .collect();
        assert_eq!(actual, expected, "layer {layer}");
        if layer == 0 || layer == 3 {
            println!("layer {layer}: {actual:?}");
        }
        cursor += expected.len();
    }
    assert_eq!(cursor, tail);

    let mut candidates = 0;
    for op in operations {
        if let OperationKind::SparseExperts { .. } = op.kind() {
            let routed = match op.routed_weight_groups() {
                Some(value) => value,
                None => panic!("sparse experts without routed groups"),
            };
            assert_eq!(routed.candidates().len(), 256);
            assert_eq!(routed.max_active(), 8);
            candidates += routed.candidates().len();
        }
    }
    assert_eq!(candidates, 10_240);
    assert_eq!(config.max_context(), 1_048_576);
    let ix = config.indexer();
    assert_eq!(
        (ix.heads, ix.head_dim, ix.ratio, ix.budget),
        (4, 128, 4, 2048)
    );
}

#[test]
#[ignore = "requires the local Qwen4-35B-A3B q4 pack"]
fn q4_pack_builds_a_plan_with_packed_expert_groups_and_no_bf16_experts() {
    let root = match std::env::var_os("ATLAS_QWEN4_Q4_ROOT") {
        Some(value) => PathBuf::from(value),
        None => PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../../models/Qwen4-35B-A3B-OBLITERATED-q4"),
    };
    let config: Qwen4Config = require_ok(serde_json::from_slice(&require_ok(fs::read(
        root.join("config.json"),
    ))));
    require_ok(config.validate());
    let checkpoint = require_ok(CheckpointIndex::open(CheckpointSource::Manifest(
        root.join("model.safetensors.index.json"),
    )));
    let plan = require_ok(Qwen4Adapter.build_plan(&config, &checkpoint));
    assert!(plan.tensors().all(
        |tensor| !tensor.name().ends_with("mlp.experts.gate_up_proj")
            && !tensor.name().ends_with("mlp.experts.down_proj")
    ));
    let by_id: std::collections::BTreeMap<_, _> =
        plan.tensors().map(|tensor| (tensor.id(), tensor)).collect();
    let mut expert_groups = 0_u64;
    for group in plan.weight_groups() {
        if !matches!(group.kind(), WeightGroupKind::Expert { .. }) {
            continue;
        }
        expert_groups += 1;
        let mut bytes = 0_u64;
        for member in group.members() {
            let spec = require_ok(by_id.get(&member.tensor()).ok_or("member tensor in plan"));
            bytes += require_ok(member.resolve(spec)).byte_len();
        }
        assert_eq!(bytes, 1_769_480);
    }
    assert_eq!(expert_groups, 10_240);
}

#[test]
#[ignore = "requires the local Qwen4-35B-A3B q4d8 pack"]
fn q4d8_pack_builds_and_validates_the_full_plan() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../../models/Qwen4-35B-A3B-OBLITERATED-q4d8");
    let config: Qwen4Config = require_ok(serde_json::from_slice(&require_ok(fs::read(
        root.join("config.json"),
    ))));
    let checkpoint = require_ok(CheckpointIndex::open(CheckpointSource::Manifest(
        root.join("model.safetensors.index.json"),
    )));
    let int8 = require_ok(atlas_model_qwen4::Qwen4DenseInt8::detect(
        &config,
        &checkpoint,
    ));
    assert!(!int8.is_empty());
    println!("int8 matrices: {}", int8.len());
    require_ok(Qwen4Adapter.build_plan(&config, &checkpoint));
}

#[test]
#[ignore = "requires the local Qwen4-35B-A3B q4d8 pack with the mtp head"]
fn q4d8_pack_with_the_mtp_head_builds_a_ten_operation_draft_segment() {
    let root = match std::env::var_os("ATLAS_QWEN4_Q4D8_MTP_ROOT") {
        Some(value) => PathBuf::from(value),
        None => {
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../models/Qwen4-35B-A3B-q4d8")
        }
    };
    let config: Qwen4Config = require_ok(serde_json::from_slice(&require_ok(fs::read(
        root.join("config.json"),
    ))));
    let checkpoint = require_ok(CheckpointIndex::open(CheckpointSource::Manifest(
        root.join("model.safetensors.index.json"),
    )));
    let plan = require_ok(Qwen4Adapter.build_plan(&config, &checkpoint));
    let draft = plan.draft_operations();
    assert_eq!(draft.len(), 10);
    assert_eq!(
        draft.last().map(|op| op.kind()),
        Some(&OperationKind::LanguageModelHead)
    );
}
