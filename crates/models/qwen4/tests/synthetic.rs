#![recursion_limit = "512"]

mod common;

use std::collections::BTreeMap;

use atlas_core::{HyperConnectionSite, StoredDType, TensorId, TensorRole, WeightGroupKind};
use atlas_model_api::{ModelAdapter, ModelError};
use atlas_model_qwen4::{
    Qwen4Adapter, Qwen4ExpertFormat, Qwen4LayerKind, resolve_tensor_inventory, tensor_inventory,
    tensor_inventory_for, weight_groups, weight_summary, weight_summary_for,
};
use atlas_testkit::ok as require_ok;

use common::{checkpoint, mtp_tensors, parse, tiny_config, tiny_config_json};

fn full_checkpoint_tensors() -> Vec<(String, &'static str, Vec<u64>)> {
    let config = tiny_config();
    let mut tensors: Vec<_> = require_ok(tensor_inventory(&config))
        .iter()
        .map(|entry| {
            let dtype = if entry.dtype() == StoredDType::I64 {
                "I64"
            } else {
                "BF16"
            };
            (entry.name().to_owned(), dtype, entry.shape().to_vec())
        })
        .collect();
    tensors.push((
        "model.visual.patch_embed.proj.weight".to_owned(),
        "BF16",
        vec![2],
    ));
    tensors
}

#[test]
fn layer_kinds_follow_the_declared_types() {
    let config = tiny_config();
    assert_eq!(config.layer_kind(0), Some(Qwen4LayerKind::LinearAttention));
    assert_eq!(config.layer_kind(3), Some(Qwen4LayerKind::IndexedAttention));
    assert_eq!(config.layer_kind(4), None);
    assert_eq!(config.rotary_dim(), 4);
    assert_eq!(config.ngram_layer_ids(), &[2]);
}

#[test]
fn inventory_counts_match_the_architecture() {
    let inventory = require_ok(tensor_inventory(&tiny_config()));
    // embed + head + mixer(3) + 4 layers * (2 hc * 4 + router, 3 shared, shared gate, 2 fused)
    // + 3 linear * 9 + 1 indexed * 9 + ple 9 small + 2 shards
    let expected = 2 + 3 + 4 * (8 + 7) + 3 * 9 + 9 + 9 + 2;
    assert_eq!(inventory.len(), expected);
    let names: std::collections::BTreeSet<_> = inventory.iter().map(|e| e.name()).collect();
    assert_eq!(names.len(), inventory.len());
}

#[test]
fn group_list_per_layer_type() {
    let groups = require_ok(weight_groups(&tiny_config()));
    let kinds = |layer: u32| -> Vec<WeightGroupKind> {
        groups
            .iter()
            .filter(|g| match g.kind() {
                WeightGroupKind::HyperConnection { layer: l, .. }
                | WeightGroupKind::Attention { layer: l }
                | WeightGroupKind::TokenMixer { layer: l }
                | WeightGroupKind::NgramEmbedding { layer: l }
                | WeightGroupKind::Router { layer: l }
                | WeightGroupKind::SharedExpert { layer: l } => *l == layer,
                _ => false,
            })
            .map(|g| g.kind().clone())
            .collect()
    };
    let attention = HyperConnectionSite::Attention;
    let feed_forward = HyperConnectionSite::FeedForward;
    assert_eq!(
        kinds(0),
        vec![
            WeightGroupKind::HyperConnection {
                layer: 0,
                site: attention
            },
            WeightGroupKind::TokenMixer { layer: 0 },
            WeightGroupKind::HyperConnection {
                layer: 0,
                site: feed_forward
            },
            WeightGroupKind::Router { layer: 0 },
            WeightGroupKind::SharedExpert { layer: 0 },
        ]
    );
    assert_eq!(kinds(1)[0], WeightGroupKind::NgramEmbedding { layer: 1 });
    assert_eq!(kinds(3)[1], WeightGroupKind::Attention { layer: 3 });
    let experts = groups
        .iter()
        .filter(|g| matches!(g.kind(), WeightGroupKind::Expert { .. }))
        .count();
    assert_eq!(experts, 4 * 4);
    assert!(matches!(groups[0].kind(), WeightGroupKind::Embedding));
    assert!(matches!(
        groups.last().map(|g| g.kind()),
        Some(WeightGroupKind::LanguageModelHead)
    ));
}

#[test]
fn every_member_resolves_and_only_tables_are_ungrouped() {
    let config = tiny_config();
    let inventory = require_ok(tensor_inventory(&config));
    let specs: BTreeMap<TensorId, _> = inventory
        .iter()
        .map(|e| (TensorId::from_name(e.name()), e.spec()))
        .collect();
    let groups = require_ok(weight_groups(&config));
    let mut grouped = std::collections::BTreeSet::new();
    for group in &groups {
        for member in group.members() {
            let spec = &specs[&member.tensor()];
            require_ok(member.resolve(spec));
            grouped.insert(member.tensor());
        }
    }
    for entry in &inventory {
        let id = TensorId::from_name(entry.name());
        assert_eq!(
            grouped.contains(&id),
            entry.role() != TensorRole::NgramTable,
            "{}",
            entry.name()
        );
    }
}

#[test]
fn inventory_resolves_against_a_matching_index() {
    let (_directory, index) = checkpoint(&full_checkpoint_tensors());
    let specs = require_ok(resolve_tensor_inventory(&tiny_config(), &index));
    assert_eq!(
        specs.len(),
        require_ok(tensor_inventory(&tiny_config())).len()
    );
}

#[test]
fn missing_wrong_shaped_and_unexpected_tensors_are_refused() {
    let mut tensors = full_checkpoint_tensors();
    let removed = tensors.remove(3);
    let (_d, index) = checkpoint(&tensors);
    assert!(matches!(
        resolve_tensor_inventory(&tiny_config(), &index),
        Err(ModelError::MissingTensor { name }) if name == removed.0
    ));

    let mut tensors = full_checkpoint_tensors();
    tensors[0].2 = vec![3, 3];
    let (_d, index) = checkpoint(&tensors);
    assert!(matches!(
        resolve_tensor_inventory(&tiny_config(), &index),
        Err(ModelError::UnexpectedTensorShape { .. })
    ));

    let mut tensors = full_checkpoint_tensors();
    tensors.push((
        "model.language_model.layers.0.surprise.weight".to_owned(),
        "BF16",
        vec![1],
    ));
    let (_d, index) = checkpoint(&tensors);
    assert!(matches!(
        resolve_tensor_inventory(&tiny_config(), &index),
        Err(ModelError::UnexpectedTensor { name }) if name.ends_with("surprise.weight")
    ));
}

#[test]
fn ngram_geometry_matches_hand_computed_values() {
    let geometries = require_ok(tiny_config().ngram_geometries());
    assert_eq!(geometries.len(), 1);
    let geometry = &geometries[0];
    assert_eq!(geometry.layer(), 1);
    assert_eq!(geometry.head_vocab_sizes(), &[11, 13, 17, 19]);
    assert_eq!(geometry.head_offsets(), &[0, 11, 24, 41]);
    assert_eq!(geometry.total_rows(), 60);
    assert_eq!(geometry.padded_rows(), 60);
    assert_eq!(
        (
            geometry.shards(),
            geometry.shard_rows(),
            geometry.row_width()
        ),
        (2, 30, 2)
    );
    assert_eq!(geometry.multipliers().len(), 3);
    assert!(geometry.multipliers().iter().all(|m| m % 2 == 1 && *m > 0));
}

#[test]
fn summary_matches_hand_computed_bytes() {
    let summary = require_ok(weight_summary(&tiny_config()));
    assert_eq!(summary.expert_group_count, 16);
    // (gate_up 2*4 x 8 + down 8 x 4) BF16 elements
    assert_eq!(summary.expert_group_bytes, (64 + 32) * 2);
    assert_eq!(summary.expert_total_bytes, 16 * 96 * 2);
    assert_eq!(summary.ngram_table_bytes, 60 * 2 * 2);
    let inventory = require_ok(tensor_inventory(&tiny_config()));
    let total: u64 = inventory
        .iter()
        .map(|e| e.shape().iter().product::<u64>() * u64::from(e.dtype().bits_per_element()) / 8)
        .sum();
    assert_eq!(
        summary.always_resident_bytes + summary.expert_total_bytes + summary.ngram_table_bytes,
        total
    );
}

#[test]
fn unsupported_configurations_are_refused() {
    let mutate = |f: &dyn Fn(&mut serde_json::Value)| {
        let mut value = tiny_config_json();
        f(&mut value["text_config"]);
        parse(&value).validate()
    };
    assert!(matches!(
        mutate(&|c| c["layer_types"][0] = "sliding_attention".into()),
        Err(ModelError::UnsupportedLayerType { layer: 0, .. })
    ));
    assert!(matches!(
        mutate(&|c| c["layer_types"] = serde_json::json!(["linear_attention"])),
        Err(ModelError::InvalidLayerTypeCount { .. })
    ));
    assert!(matches!(
        mutate(&|c| c["num_experts"] = 0.into()),
        Err(ModelError::InvalidZero {
            field: "num_experts"
        })
    ));
    assert!(matches!(
        mutate(&|c| c["dtype"] = "float32".into()),
        Err(ModelError::UnsupportedDType { .. })
    ));
    assert!(matches!(
        mutate(&|c| c["ple_layer_ids"] = serde_json::json!([4])),
        Err(ModelError::InvalidConfigValue {
            field: "ple_layer_ids",
            ..
        })
    ));
    assert!(matches!(
        mutate(&|c| c["ple_layer_ids"] = serde_json::json!([5])),
        Err(ModelError::InvalidConfigValue {
            field: "ple_layer_ids",
            ..
        })
    ));
    assert!(matches!(
        mutate(&|c| c["split_ngram_parts"] = 7.into()),
        Ok(())
    ));
    assert!(tiny_config().validate().is_ok());
    assert!(tiny_config().ngram_geometries().is_ok());
    let mut value = tiny_config_json();
    value["text_config"]["split_ngram_parts"] = 7.into();
    assert!(matches!(
        parse(&value).ngram_geometries(),
        Err(ModelError::InvalidConfigValue {
            field: "split_ngram_parts",
            ..
        })
    ));
}

const PACK_MANIFEST: &str = r#"{"schema":"atlas.qwen4-q4-pack/v1","quantization":{"value_format":"e2m1","block_size":16,"scale_dtype":"F8_E4M3","tensor_scale":true}}"#;

fn packed_config() -> atlas_model_qwen4::Qwen4Config {
    let mut value = tiny_config_json();
    value["text_config"]["hidden_size"] = serde_json::json!(32);
    value["text_config"]["moe_intermediate_size"] = serde_json::json!(16);
    value["text_config"]["shared_expert_intermediate_size"] = serde_json::json!(16);
    parse(&value)
}

fn packed_checkpoint_tensors(
    config: &atlas_model_qwen4::Qwen4Config,
) -> Vec<(String, &'static str, Vec<u64>)> {
    require_ok(tensor_inventory_for(config, Qwen4ExpertFormat::PackedE2m1))
        .iter()
        .map(|entry| {
            let dtype = match entry.dtype() {
                StoredDType::I64 => "I64",
                StoredDType::U8 => "U8",
                StoredDType::F8E4M3 => "F8_E4M3",
                StoredDType::F32 => "F32",
                _ => "BF16",
            };
            (entry.name().to_owned(), dtype, entry.shape().to_vec())
        })
        .collect()
}

fn build_with_manifest(manifest: Option<&str>) -> Result<atlas_core::ModelPlan, ModelError> {
    let config = packed_config();
    let (directory, index) = checkpoint(&packed_checkpoint_tensors(&config));
    if let Some(contents) = manifest {
        require_ok(std::fs::write(
            directory.path().join("quant_manifest.json"),
            contents,
        ));
    }
    Qwen4Adapter.build_plan(&config, &index)
}

#[test]
fn a_packed_checkpoint_with_a_manifest_builds_a_plan_without_bf16_experts() {
    let plan = require_ok(build_with_manifest(Some(PACK_MANIFEST)));
    assert!(
        plan.tensors()
            .all(|tensor| !tensor.name().ends_with("experts.gate_up_proj")
                && !tensor.name().ends_with("experts.down_proj"))
    );
    let expert_group = require_ok(
        plan.weight_groups()
            .find(|group| matches!(group.kind(), WeightGroupKind::Expert { .. }))
            .ok_or("no expert group"),
    );
    let roles: Vec<_> = expert_group.members().map(|member| member.role()).collect();
    assert_eq!(
        roles,
        [
            TensorRole::ExpertGateUpWeight,
            TensorRole::ExpertGateUpScale,
            TensorRole::ExpertGateUpTensorScale,
            TensorRole::ExpertDownWeight,
            TensorRole::ExpertDownScale,
            TensorRole::ExpertDownTensorScale,
        ]
    );
}

#[test]
fn a_packed_checkpoint_with_an_mtp_head_keeps_the_draft_experts_bf16() {
    let config = packed_config();
    let mut tensors = packed_checkpoint_tensors(&config);
    tensors.extend(mtp_tensors(&config));
    let (directory, index) = checkpoint(&tensors);
    require_ok(std::fs::write(
        directory.path().join("quant_manifest.json"),
        PACK_MANIFEST,
    ));
    let plan = require_ok(Qwen4Adapter.build_plan(&config, &index));
    assert_eq!(plan.draft_operations().len(), 10);
    for name in [
        "mtp.layers.0.mlp.experts.gate_up_proj",
        "mtp.layers.0.mlp.experts.down_proj",
    ] {
        let tensor = require_ok(
            plan.tensors()
                .find(|tensor| tensor.name() == name)
                .ok_or("mtp expert tensor"),
        );
        assert_eq!(tensor.stored_dtype(), StoredDType::Bf16);
    }
    let draft_experts = plan
        .draft_weight_groups()
        .iter()
        .filter_map(|id| plan.weight_group(*id))
        .filter(|group| matches!(group.kind(), WeightGroupKind::Expert { layer: 4, .. }))
        .count();
    assert_eq!(draft_experts, 4);
    assert!(plan.holds_packed_experts());
}

#[test]
fn packed_expert_group_bytes_match_the_pack_layout() {
    let summary = require_ok(weight_summary_for(
        &packed_config(),
        Qwen4ExpertFormat::PackedE2m1,
    ));
    // hidden 32, intermediate 16: gate_up 32x32 (512 B + 64 B scales),
    // down 32x16 (256 B + 32 B scales), two F32 tensor scales.
    assert_eq!(summary.expert_group_bytes, 512 + 64 + 256 + 32 + 8);
}

#[test]
fn a_bf16_checkpoint_without_a_manifest_still_builds_the_bf16_plan() {
    let (_directory, index) = checkpoint(&full_checkpoint_tensors());
    let plan = require_ok(Qwen4Adapter.build_plan(&tiny_config(), &index));
    assert!(
        plan.tensors()
            .any(|tensor| tensor.name().ends_with("experts.gate_up_proj"))
    );
}

#[test]
fn each_unsupported_manifest_value_is_refused() {
    for (field, replacement) in [
        ("schema", PACK_MANIFEST.replace("pack/v1", "pack/v2")),
        ("value_format", PACK_MANIFEST.replace("e2m1", "int4")),
        ("block_size", PACK_MANIFEST.replace(":16", ":32")),
        ("scale_dtype", PACK_MANIFEST.replace("F8_E4M3", "F8_E8M0")),
        ("tensor_scale", PACK_MANIFEST.replace("true", "false")),
    ] {
        match build_with_manifest(Some(&replacement)) {
            Err(ModelError::UnsupportedQuantManifest { field: actual, .. }) => {
                assert_eq!(actual, field);
            }
            other => panic!("{field}: expected UnsupportedQuantManifest, got {other:?}"),
        }
    }
}

#[test]
fn a_malformed_manifest_is_a_typed_error() {
    assert!(matches!(
        build_with_manifest(Some("{")),
        Err(ModelError::QuantManifest(_))
    ));
}

#[test]
fn a_packed_checkpoint_without_a_manifest_is_refused_as_missing_bf16_experts() {
    assert!(matches!(
        build_with_manifest(None),
        Err(ModelError::MissingTensor { .. })
    ));
}
