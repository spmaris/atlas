//! Dumps a tiny synthetic checkpoint plus the oracle's per-position stage
//! outputs so an external PyTorch run of upstream `model.py` can be compared
//! against them. Ignored: it needs `ATLAS_ORACLE_DUMP_DIR` (outside the repo).
//! The comparison itself lives outside the repository.
use std::collections::BTreeMap;
use std::path::Path;

use atlas_oracle::config::{ModelArgs, NumericsMode};
use atlas_oracle::safetensors::Checkpoint;
use atlas_oracle::sequence::{self, ForwardSequenceOptions, SequenceOutput};
use atlas_oracle::summary::{Stage, StageValue};
use atlas_oracle::synthetic;

const TOKENS: [u32; 37] = [
    3, 7, 1, 12, 5, 5, 9, 0, 14, 2, 8, 11, 4, 6, 13, 15, 1, 10, 3, 3, 7, 12, 9, 2, 5, 14, 0, 8, 6,
    11, 4, 13, 1, 15, 10, 7, 2,
];

fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn write(path: &Path, bytes: &[u8]) {
    std::fs::write(path, bytes).expect("write dump file");
}

/// Tiny config with four layers: hash/no compression, ratio 4 + indexer,
/// ratio 8 (non-overlap compressor; 128 never produces a row on a short
/// sequence), no compression. Small window and `index_topk` so the window
/// slides and the indexer discards rows. With 2 indexer heads many scores are
/// exactly 0.0 (every head ReLU-ed to zero), which exercises top-k tie order;
/// with 8 heads ties are rare and the rest of the pipeline can be compared.
fn config(index_heads: usize) -> serde_json::Value {
    let mut config = synthetic::tiny_config_json();
    config["n_layers"] = serde_json::json!(4);
    config["compress_ratios"] = serde_json::json!([0, 4, 8, 0]);
    config["index_topk"] = serde_json::json!(2);
    config["window_size"] = serde_json::json!(8);
    config["index_n_heads"] = serde_json::json!(index_heads);
    config
}

fn dump_mode(dir: &Path, name: &str, output: &SequenceOutput) {
    let out = dir.join(name);
    std::fs::create_dir_all(&out).expect("create mode dir");
    let mut tensors: BTreeMap<String, (Vec<usize>, Vec<f32>)> = BTreeMap::new();
    let mut routing: BTreeMap<String, Vec<Vec<usize>>> = BTreeMap::new();
    let mut tokens = Vec::new();
    for position in &output.positions {
        tokens.push(position.selected_token);
        for Stage { name, value } in &position.stages {
            match value {
                StageValue::Tensor { shape, values } => {
                    let entry = tensors
                        .entry(name.clone())
                        .or_insert_with(|| (shape.clone(), Vec::new()));
                    entry.1.extend_from_slice(values);
                }
                StageValue::Routing {
                    ids,
                    scores,
                    weights,
                } => {
                    routing.entry(name.clone()).or_default().push(ids.clone());
                    let s = tensors
                        .entry(format!("{name}_scores"))
                        .or_insert_with(|| (vec![scores.len()], Vec::new()));
                    s.1.extend_from_slice(scores);
                    let w = tensors
                        .entry(format!("{name}_weights"))
                        .or_insert_with(|| (vec![weights.len()], Vec::new()));
                    w.1.extend_from_slice(weights);
                }
                StageValue::Token(_) => {}
            }
        }
    }
    for stage in &output.sequence_stages {
        if let StageValue::Tensor { shape, values } = &stage.value {
            tensors.insert(stage.name.clone(), (shape.clone(), values.clone()));
        }
    }
    let mut shapes = serde_json::Map::new();
    for (name, (shape, values)) in &tensors {
        write(&out.join(format!("{name}.bin")), &f32_bytes(values));
        shapes.insert(name.clone(), serde_json::json!(shape));
    }
    let selections: Vec<Vec<serde_json::Value>> = output
        .selections
        .iter()
        .map(|per_layer| {
            per_layer
                .iter()
                .map(|s| {
                    serde_json::json!({
                        "layer": s.layer, "position": s.position,
                        "window": s.window, "compressed": s.compressed,
                    })
                })
                .collect()
        })
        .collect();
    let manifest = serde_json::json!({
        "shapes": shapes, "routing_ids": routing,
        "selected_tokens": tokens, "selections": selections,
    });
    write(&out.join("manifest.json"), manifest.to_string().as_bytes());
}

fn dump_scenario(dir: &Path, index_heads: usize) {
    let config = config(index_heads);
    let args = ModelArgs::from_json_str(&config.to_string()).expect("args");
    let tensors = synthetic::tiny_tensors(&args, 0x5EED);
    let checkpoint_dir = dir.join("checkpoint");
    std::fs::create_dir_all(&checkpoint_dir).expect("create checkpoint dir");
    synthetic::write_checkpoint(&checkpoint_dir, &config, &tensors, 2).expect("write checkpoint");
    write(
        &dir.join("tokens.json"),
        serde_json::json!(TOKENS.to_vec()).to_string().as_bytes(),
    );
    let checkpoint = Checkpoint::open(&checkpoint_dir).expect("open checkpoint");
    for (name, numerics) in [
        ("rust_f32", NumericsMode::F32),
        ("rust_qat", NumericsMode::UpstreamQat),
    ] {
        let options = ForwardSequenceOptions {
            tokens: TOKENS.to_vec(),
            layers: args.n_layers,
            numerics,
            pin_routing: BTreeMap::new(),
        };
        let output = match sequence::forward_sequence(&checkpoint, &args, &options) {
            Ok(output) => output,
            Err(error) => panic!("forward_sequence failed: {error}"),
        };
        dump_mode(dir, name, &output);
    }
}

#[test]
#[ignore = "requires ATLAS_ORACLE_DUMP_DIR (outside the repo); feeds the external PyTorch comparison"]
fn dump_sequence_oracle_for_torch_comparison() {
    let dir = match std::env::var("ATLAS_ORACLE_DUMP_DIR") {
        Ok(value) => std::path::PathBuf::from(value),
        Err(_) => panic!("set ATLAS_ORACLE_DUMP_DIR to a directory outside the repository"),
    };
    dump_scenario(&dir.join("heads8"), 8);
    dump_scenario(&dir.join("heads2"), 2);
}
