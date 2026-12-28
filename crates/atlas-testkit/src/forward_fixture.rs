use std::fs;

use atlas_checkpoint::{CheckpointIndex, CheckpointSource};
use atlas_models::synthetic::SyntheticMoeConfig;

use crate::ok;

pub fn synthetic_tensor_values(name: &str, shape: &[u64]) -> Vec<f32> {
    let count = shape.iter().product::<u64>() as usize;
    let mut values = Vec::with_capacity(count);
    if name == "token_embedding.weight" {
        for index in 0..count {
            let token = (index / 8) as f32;
            let dim = (index % 8) as f32;
            values.push((token + 1.0) * 0.125 + (dim - 3.5) * 0.25);
        }
    } else if name.ends_with(".attention.norm.weight") {
        for index in 0..count {
            let layer = if name.starts_with("layers.0.") {
                0.0_f32
            } else {
                1.0_f32
            };
            values.push(1.0 + 0.05 * (index as f32 + layer));
        }
    } else if name.contains(".attention.") {
        let proj_bias = if name.contains(".query.") {
            0.1_f32
        } else if name.contains(".key.") {
            -0.05_f32
        } else if name.contains(".value.") {
            0.15_f32
        } else {
            0.2_f32
        };
        let layer_scale = if name.starts_with("layers.0.") {
            1.0_f32
        } else {
            0.75_f32
        };
        for index in 0..count {
            let row = index / 8;
            let col = index % 8;
            let diag = if row == col { 0.5_f32 } else { 0.0_f32 };
            let off = (((row * 3 + col * 5) % 7) as f32 - 3.0) * 0.02;
            values.push(layer_scale * (diag + off + proj_bias * 0.05));
        }
    } else if name == "layers.0.router.weight" {
        // Make experts 5 and 2 clearly win on layer 0 for token 3 at position 4.
        for expert in 0..shape[0] {
            let boost = match expert {
                5 => 3.0_f32,
                2 => 2.0_f32,
                7 => 0.5_f32,
                _ => -0.25_f32 * (expert as f32 + 1.0),
            };
            for col in 0..shape[1] {
                values.push(if col == 0 {
                    boost
                } else {
                    0.01 * (col as f32) * (expert as f32 + 1.0)
                });
            }
        }
    } else if name == "layers.1.router.weight" {
        // Make experts 6 and 1 clearly win on layer 1.
        for expert in 0..shape[0] {
            let boost = match expert {
                6 => 3.5_f32,
                1 => 1.75_f32,
                4 => 0.25_f32,
                _ => -0.3_f32 * (expert as f32 + 1.0),
            };
            for col in 0..shape[1] {
                values.push(if col == 0 {
                    boost
                } else {
                    -0.01 * (col as f32) * (expert as f32 + 1.0)
                });
            }
        }
    } else if name.contains(".experts.") {
        let layer = if name.starts_with("layers.0.") {
            0_usize
        } else {
            1_usize
        };
        let expert = name
            .split(".experts.")
            .nth(1)
            .and_then(|rest| rest.split('.').next())
            .and_then(|digits| digits.parse::<usize>().ok())
            .unwrap_or(0);
        let proj = if name.ends_with(".gate.weight") {
            1.0_f32
        } else if name.ends_with(".up.weight") {
            1.25_f32
        } else {
            0.8_f32
        };
        for index in 0..count {
            let row = index / 8;
            let col = index % 8;
            let diag = if row == col {
                0.2_f32 * proj * (1.0 + 0.1 * expert as f32 + 0.05 * layer as f32)
            } else {
                0.01_f32 * (((row + col + expert + layer) % 5) as f32 - 2.0)
            };
            values.push(diag);
        }
    } else if name == "final_norm.weight" {
        for index in 0..count {
            values.push(1.0 + 0.1 * (index as f32));
        }
    } else if name == "lm_head.weight" {
        for vocab in 0..shape[0] {
            for col in 0..shape[1] {
                // Make vocabulary entry 11 have a strong positive alignment
                let scale = if vocab == 11 {
                    2.5_f32
                } else {
                    ((vocab as f32) - 8.0) * 0.15
                };
                values.push(scale * (1.0 + 0.05 * col as f32));
            }
        }
    } else {
        values.resize(count, 0.0);
    }
    values
}

pub fn synthetic_tensor_declarations(config: &SyntheticMoeConfig) -> Vec<(String, Vec<u64>)> {
    let h = u64::from(config.hidden_size());
    let v = u64::from(config.vocabulary_size());
    let e = u64::from(config.experts());
    let mut list = vec![("token_embedding.weight".to_owned(), vec![v, h])];
    for layer in 0..config.layers() {
        list.push((format!("layers.{layer}.attention.norm.weight"), vec![h]));
        for proj in ["query", "key", "value", "output"] {
            list.push((
                format!("layers.{layer}.attention.{proj}.weight"),
                vec![h, h],
            ));
        }
        list.push((format!("layers.{layer}.router.weight"), vec![e, h]));
        for expert in 0..config.experts() {
            for proj in ["gate", "up", "down"] {
                list.push((
                    format!("layers.{layer}.experts.{expert}.{proj}.weight"),
                    vec![h, h],
                ));
            }
        }
    }
    list.push(("final_norm.weight".to_owned(), vec![h]));
    list.push(("lm_head.weight".to_owned(), vec![v, h]));
    list
}

pub fn build_synthetic_checkpoint(
    config: &SyntheticMoeConfig,
) -> (
    tempfile::TempDir,
    CheckpointIndex,
    std::collections::BTreeMap<String, Vec<f32>>,
) {
    let dir = ok(tempfile::tempdir());
    let mut header = serde_json::Map::new();
    let mut payload = Vec::new();
    let mut weights = std::collections::BTreeMap::new();
    for (name, shape) in synthetic_tensor_declarations(config) {
        let values = synthetic_tensor_values(&name, &shape);
        let start = payload.len();
        for &value in &values {
            payload.extend_from_slice(&value.to_le_bytes());
        }
        let end = payload.len();
        header.insert(
            name.clone(),
            serde_json::json!({
                "dtype": "F32",
                "shape": shape,
                "data_offsets": [start, end]
            }),
        );
        weights.insert(name, values);
    }
    let header_bytes = ok(serde_json::to_vec(&header));
    let mut file_bytes = (header_bytes.len() as u64).to_le_bytes().to_vec();
    file_bytes.extend_from_slice(&header_bytes);
    file_bytes.extend_from_slice(&payload);
    let path = dir.path().join("synthetic.safetensors");
    ok(fs::write(&path, file_bytes));
    let index = ok(CheckpointIndex::open(CheckpointSource::SingleFile(path)));
    (dir, index, weights)
}
