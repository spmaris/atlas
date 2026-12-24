//! The official DeepSeek-V4.1-Flash config and shard layout without its tensor
//! data: shard files hold the real header and a hole where the payload is.

use std::{
    collections::{BTreeMap, BTreeSet},
    fs::File,
    io::Write,
    path::{Path, PathBuf},
};

use atlas_checkpoint::{CheckpointError, CheckpointIndex, CheckpointSource};
use atlas_core::ModelPlan;
use atlas_models::{
    ModelAdapter, ModelError,
    deepseek_v41::{DeepSeekV41Adapter, DeepSeekV41Config, is_excluded_tensor},
};

use crate::ok;

const CONFIG: &str = include_str!("deepseek_v41_fixture/config.json");
const TENSORS: &str = include_str!("deepseek_v41_fixture/tensors.txt");
/// Routed experts per layer of [`Layout::reduced`].
const REDUCED_EXPERTS: u64 = 8;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TensorEntry {
    pub dtype: &'static str,
    pub shape: Vec<u64>,
    pub shard: u64,
}

/// The official `config.json`.
pub fn official_config() -> serde_json::Value {
    ok(serde_json::from_str(CONFIG))
}

/// A config and the tensors of a checkpoint, both open to edits.
pub struct Layout {
    pub config: serde_json::Value,
    pub tensors: BTreeMap<String, TensorEntry>,
}

impl Layout {
    pub fn official() -> Self {
        let mut tensors = BTreeMap::new();
        for line in TENSORS.lines().filter(|line| !line.starts_with('#')) {
            let fields: Vec<&'static str> = line.split(' ').collect();
            let [pattern, dtype, shape, shard] = fields[..] else {
                panic!("malformed line {line}");
            };
            let shape: Vec<u64> = shape.split('x').map(|size| ok(size.parse())).collect();
            for (name, first) in expand(pattern) {
                let shard = match (shard.strip_prefix('+'), first) {
                    (Some(offset), Some(first)) => first + ok(offset.parse::<u64>()),
                    _ => ok(shard.parse()),
                };
                let entry = TensorEntry {
                    dtype,
                    shape: shape.clone(),
                    shard,
                };
                assert_eq!(tensors.insert(name, entry), None, "{line} repeats a tensor");
            }
        }
        Self {
            config: official_config(),
            tensors,
        }
    }

    /// The official layout with 8 routed experts per layer, for tests that
    /// build many plans.
    pub fn reduced() -> Self {
        let mut layout = Self::official();
        layout.config["text_config"]["n_routed_experts"] = REDUCED_EXPERTS.into();
        layout.tensors.retain(|name, _| {
            match name
                .strip_prefix("layers.")
                .and_then(|name| name.split_once(".experts."))
                .and_then(|(_, rest)| rest.split_once('.'))
            {
                Some((expert, _)) => ok(expert.parse::<u64>()) < REDUCED_EXPERTS,
                None => true,
            }
        });
        for (name, tensor) in &mut layout.tensors {
            if name.starts_with("layers.") && name.contains(".gate.") {
                tensor.shape[0] = REDUCED_EXPERTS;
            }
        }
        layout
    }

    /// Writes every shard but those in `absent`, and an index naming them all.
    pub fn write(&self, absent: &[u64]) -> LayoutCheckpoint {
        let dir = ok(tempfile::tempdir());
        let mut weight_map = serde_json::Map::new();
        let mut shards: BTreeMap<u64, serde_json::Map<String, serde_json::Value>> = BTreeMap::new();
        let mut ends: BTreeMap<u64, u64> = BTreeMap::new();
        for (name, tensor) in &self.tensors {
            weight_map.insert(name.clone(), shard_file(tensor.shard).into());
            let start = ends.entry(tensor.shard).or_default();
            let end = *start + tensor.shape.iter().product::<u64>() * element_bytes(tensor.dtype);
            shards.entry(tensor.shard).or_default().insert(
                name.clone(),
                serde_json::json!({
                    "dtype": tensor.dtype, "shape": tensor.shape, "data_offsets": [*start, end],
                }),
            );
            *start = end;
        }
        for (shard, header) in shards {
            if !absent.contains(&shard) {
                let header = ok(serde_json::to_vec(&header));
                let mut file = ok(File::create(dir.path().join(shard_file(shard))));
                ok(file.write_all(&(header.len() as u64).to_le_bytes()));
                ok(file.write_all(&header));
                ok(file.set_len(8 + header.len() as u64 + ends[&shard]));
            }
        }
        let manifest = dir.path().join("model.safetensors.index.json");
        let index = serde_json::json!({ "weight_map": weight_map });
        ok(std::fs::write(&manifest, ok(serde_json::to_vec(&index))));
        let config = dir.path().join("config.json");
        ok(std::fs::write(config, ok(serde_json::to_vec(&self.config))));
        LayoutCheckpoint { dir, manifest }
    }

    pub fn parsed_config(&self) -> DeepSeekV41Config {
        ok(serde_json::from_value(self.config.clone()))
    }

    /// Writes the whole checkpoint and builds its plan.
    pub fn plan(&self) -> Result<ModelPlan, ModelError> {
        let checkpoint = self.write(&[]);
        DeepSeekV41Adapter.build_plan(&self.parsed_config(), &ok(checkpoint.index()))
    }

    /// The shards that hold only tensors the plan excludes.
    pub fn excluded_shards(&self) -> Vec<u64> {
        let needed: BTreeSet<u64> = self
            .tensors
            .iter()
            .filter(|(name, _)| !is_excluded_tensor(name))
            .map(|(_, tensor)| tensor.shard)
            .collect();
        let all: BTreeSet<u64> = self.tensors.values().map(|tensor| tensor.shard).collect();
        all.difference(&needed).copied().collect()
    }
}

pub struct LayoutCheckpoint {
    dir: tempfile::TempDir,
    manifest: PathBuf,
}

impl LayoutCheckpoint {
    pub fn root(&self) -> &Path {
        self.dir.path()
    }

    /// Opens the checkpoint, accepting absent shards of excluded tensors.
    pub fn index(&self) -> Result<CheckpointIndex, CheckpointError> {
        CheckpointIndex::open_with_absent(
            CheckpointSource::Manifest(self.manifest.clone()),
            is_excluded_tensor,
        )
    }
}

fn shard_file(shard: u64) -> String {
    format!("model-{shard:05}-of-00048.safetensors")
}

fn element_bytes(dtype: &str) -> u64 {
    match dtype {
        "F32" => 4,
        "BF16" => 2,
        "I8" | "F8_E4M3" | "F8_E8M0" => 1,
        other => panic!("unexpected dtype {other}"),
    }
}

/// Every name `pattern` stands for, with the first index of each.
fn expand(pattern: &str) -> Vec<(String, Option<u64>)> {
    let Some((head, rest)) = pattern.split_once('[') else {
        return vec![(pattern.to_owned(), None)];
    };
    let Some((indices, tail)) = rest.split_once(']') else {
        panic!("unclosed index list in {pattern}");
    };
    let tails = expand(tail);
    let mut names = Vec::new();
    for range in indices.split(',') {
        let (first, last) = range.split_once('-').unwrap_or((range, range));
        for index in ok(first.parse::<u64>())..=ok(last.parse::<u64>()) {
            for (tail, _) in &tails {
                names.push((format!("{head}{index}{tail}"), Some(index)));
            }
        }
    }
    names
}
