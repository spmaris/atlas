#![recursion_limit = "512"]

use std::{collections::BTreeMap, fs, path::PathBuf};

use atlas_checkpoint::{CheckpointIndex, CheckpointSource};
use atlas_core::{TensorId, TensorRole, WeightGroupKind};
use atlas_model_qwen4::{
    Qwen4Config, resolve_tensor_inventory, tensor_inventory, weight_groups, weight_summary,
};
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
fn official_checkpoint_matches_the_declared_inventory_and_groups() {
    let root = root();
    let config: Qwen4Config = require_ok(serde_json::from_slice(&require_ok(fs::read(
        root.join("config.json"),
    ))));
    require_ok(config.validate());
    let checkpoint = require_ok(CheckpointIndex::open(CheckpointSource::Manifest(
        root.join("model.safetensors.index.json"),
    )));
    let specs = require_ok(resolve_tensor_inventory(&config, &checkpoint));
    let inventory = require_ok(tensor_inventory(&config));
    println!("text tensors resolved: {}", specs.len());
    assert_eq!(specs.len(), inventory.len());
    let by_id: BTreeMap<TensorId, _> = specs.iter().map(|s| (s.id(), s)).collect();

    let groups = require_ok(weight_groups(&config));
    for group in &groups {
        for member in group.members() {
            let spec = match by_id.get(&member.tensor()) {
                Some(value) => value,
                None => panic!("group {:?} names an unresolved tensor", group.id()),
            };
            require_ok(member.resolve(spec));
        }
    }
    let expert_groups = groups
        .iter()
        .filter(|g| matches!(g.kind(), WeightGroupKind::Expert { .. }))
        .count();
    println!("groups: {} total, {expert_groups} expert", groups.len());
    assert_eq!(expert_groups, 40 * 256);

    for geometry in require_ok(config.ngram_geometries()) {
        let mut stored = BTreeMap::new();
        for entry in &inventory {
            stored.insert(entry.name().to_owned(), entry.role());
        }
        let prefix = format!(
            "model.language_model.layers.{}.ple.ple_embedding.",
            geometry.layer()
        );
        let read = |name: &str, role: TensorRole| -> Vec<i64> {
            assert_eq!(stored[&format!("{prefix}{name}")], role);
            let tensor = require_ok(
                checkpoint
                    .tensor_by_name(&format!("{prefix}{name}"))
                    .ok_or("absent"),
            );
            let payload = require_ok(checkpoint.read_tensor_payload_exact(
                tensor.name(),
                tensor.shape().iter().product::<u64>() * 8,
            ));
            payload
                .bytes()
                .as_chunks::<8>()
                .0
                .iter()
                .map(|b| i64::from_le_bytes(*b))
                .collect()
        };
        let as_i64 = |values: &[u64]| values.iter().map(|v| *v as i64).collect::<Vec<_>>();
        assert_eq!(
            read("layer_multipliers", TensorRole::NgramMultipliers),
            geometry.multipliers()
        );
        assert_eq!(
            read("ngram_heads_offsets", TensorRole::NgramHeadOffsets),
            as_i64(geometry.head_offsets())
        );
        assert_eq!(
            read(
                "ngram_heads_vocab_sizes",
                TensorRole::NgramHeadVocabularySizes
            ),
            as_i64(geometry.head_vocab_sizes())
        );
        println!(
            "ngram layer {}: rows {} (padded {}), shards {} x {} rows x {} wide, table {} bytes",
            geometry.layer(),
            geometry.total_rows(),
            geometry.padded_rows(),
            geometry.shards(),
            geometry.shard_rows(),
            geometry.row_width(),
            geometry.table_bytes()
        );
    }

    let summary = require_ok(weight_summary(&config));
    println!("{summary:#?}");
    println!(
        "always resident {:.3} GiB, expert group {:.3} MiB x {}, experts {:.2} GiB, ngram tables {:.2} GiB",
        summary.always_resident_bytes as f64 / (1u64 << 30) as f64,
        summary.expert_group_bytes as f64 / (1u64 << 20) as f64,
        summary.expert_group_count,
        summary.expert_total_bytes as f64 / (1u64 << 30) as f64,
        summary.ngram_table_bytes as f64 / (1u64 << 30) as f64,
    );
}
