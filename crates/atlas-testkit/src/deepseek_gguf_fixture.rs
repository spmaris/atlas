//! A tiny DeepSeek V4 checkpoint written again as GGUF, with the names, types
//! and metadata llama.cpp's converter writes.

use std::{collections::BTreeMap, path::PathBuf};

use atlas_oracle::formats::{e4m3_decode, ue8m0_decode};

use crate::{
    deepseek_adapter_fixture::AdapterTiny,
    gguf_writer::{self, GgufWriter, MetaValue, dequantize_q8_0, mxfp4_blocks, quantize_q8_0},
    ok,
};

/// How the matrices the published checkpoint stores as FP8 or BF16 are written.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DenseStorage {
    /// The same values: E4M3 times a power of two fits BF16.
    Bf16,
    /// Also for the matrices published as F32, as the files of ggml-org have it.
    Q8_0,
    /// F32 with the values that `Q8_0` rounds to.
    F32OfQ8_0,
}

pub struct GgufTiny {
    pub dir: tempfile::TempDir,
    /// The first part.
    pub path: PathBuf,
}

/// Shape of one expert and the blocks of each expert.
type ExpertStack = (Vec<u64>, BTreeMap<u64, Vec<u8>>);

/// Atlas name after `layers.N.` and GGUF name after `blk.N.`.
const LAYER_NAMES: &[(&str, &str)] = &[
    ("attn.attn_sink", "attn_sinks.weight"),
    ("attn.wq_a.weight", "attn_q_a.weight"),
    ("attn.wq_b.weight", "attn_q_b.weight"),
    ("attn.q_norm.weight", "attn_q_a_norm.weight"),
    ("attn.wkv.weight", "attn_kv.weight"),
    ("attn.kv_norm.weight", "attn_kv_a_norm.weight"),
    ("attn.wo_a.weight", "attn_output_a.weight"),
    ("attn.wo_b.weight", "attn_output_b.weight"),
    ("attn.compressor.ape", "attn_compressor_ape.weight"),
    ("attn.compressor.wkv.weight", "attn_compressor_kv.weight"),
    (
        "attn.compressor.wgate.weight",
        "attn_compressor_gate.weight",
    ),
    ("attn.compressor.norm.weight", "attn_compressor_norm.weight"),
    ("attn.indexer.wq_b.weight", "indexer.attn_q_b.weight"),
    ("attn.indexer.weights_proj.weight", "indexer.proj.weight"),
    (
        "attn.indexer.compressor.ape",
        "indexer_compressor_ape.weight",
    ),
    (
        "attn.indexer.compressor.wkv.weight",
        "indexer_compressor_kv.weight",
    ),
    (
        "attn.indexer.compressor.wgate.weight",
        "indexer_compressor_gate.weight",
    ),
    (
        "attn.indexer.compressor.norm.weight",
        "indexer_compressor_norm.weight",
    ),
    ("ffn.gate.weight", "ffn_gate_inp.weight"),
    ("ffn.gate.bias", "exp_probs_b.bias"),
    ("ffn.gate.tid2eid", "ffn_gate_tid2eid.weight"),
    ("ffn.shared_experts.w1.weight", "ffn_gate_shexp.weight"),
    ("ffn.shared_experts.w2.weight", "ffn_down_shexp.weight"),
    ("ffn.shared_experts.w3.weight", "ffn_up_shexp.weight"),
];

fn gguf_name(name: &str) -> String {
    match name {
        "embed.weight" => return "token_embd.weight".to_owned(),
        "norm.weight" => return "output_norm.weight".to_owned(),
        "head.weight" => return "output.weight".to_owned(),
        _ => {}
    }
    if let Some(part) = name.strip_prefix("hc_head_") {
        return format!("output_hc_{part}.weight");
    }
    let Some((layer, part)) = name
        .strip_prefix("layers.")
        .and_then(|rest| rest.split_once('.'))
    else {
        panic!("no GGUF name for {name}");
    };
    if let Some((_, target)) = LAYER_NAMES.iter().find(|(atlas, _)| *atlas == part) {
        return format!("blk.{layer}.{target}");
    }
    match part {
        "attn_norm.weight" | "ffn_norm.weight" => format!("blk.{layer}.{part}"),
        _ if part.starts_with("hc_") => format!("blk.{layer}.{part}.weight"),
        _ => panic!("no GGUF name for {name}"),
    }
}

pub(crate) fn floats(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

pub(crate) fn bf16_values(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|b| f32::from_bits(u32::from(u16::from_le_bytes([b[0], b[1]])) << 16))
        .collect()
}

/// `(GGUF type, bytes)` of a matrix with these values.
pub(crate) fn matrix(values: &[f32], storage: DenseStorage) -> (u32, Vec<u8>) {
    match storage {
        DenseStorage::Bf16 => {
            let bytes = values.iter().flat_map(|value| {
                assert_eq!(value.to_bits() & 0xffff, 0, "{value} does not fit BF16");
                ((value.to_bits() >> 16) as u16).to_le_bytes()
            });
            (gguf_writer::BF16, bytes.collect())
        }
        DenseStorage::Q8_0 => (gguf_writer::Q8_0, quantize_q8_0(values)),
        DenseStorage::F32OfQ8_0 => (
            gguf_writer::F32,
            floats(&dequantize_q8_0(&quantize_q8_0(values))),
        ),
    }
}

impl AdapterTiny {
    /// Writes this checkpoint as `parts` GGUF files with experts as MXFP4.
    pub fn as_gguf(&self, dense: DenseStorage, parts: usize) -> GgufTiny {
        self.as_gguf_with(dense, parts, |_| true)
    }

    /// [`Self::as_gguf`] with only the metadata keys `keep` accepts.
    pub fn as_gguf_with(
        &self,
        dense: DenseStorage,
        parts: usize,
        keep: impl Fn(&str) -> bool,
    ) -> GgufTiny {
        let index = self.index();
        let read = |name: &str| ok(self.oracle.read_all(name));
        let mut tensors = GgufWriter::default();
        // Stacks by GGUF name, one matrix per expert.
        let mut stacks: BTreeMap<String, ExpertStack> = BTreeMap::new();
        for tensor in index.tensors() {
            let name = tensor.name();
            if name.ends_with(".scale") {
                continue;
            }
            let shape = tensor.shape().to_vec();
            if let Some((layer, expert)) = name.split_once(".ffn.experts.") {
                let fields: Vec<&str> = expert.split('.').collect();
                let part = match fields[1] {
                    "w1" => "gate",
                    "w2" => "down",
                    _ => "up",
                };
                let blocks = mxfp4_blocks(&read(name), &read(&name.replace(".weight", ".scale")));
                let key = format!(
                    "{}.ffn_{part}_exps.weight",
                    layer.replace("layers.", "blk.")
                );
                let stack = stacks
                    .entry(key)
                    .or_insert_with(|| (vec![shape[0], shape[1] * 2], BTreeMap::new()));
                stack.1.insert(ok(fields[0].parse()), blocks);
                continue;
            }
            let bytes = read(name);
            let (type_id, bytes) = match tensor.dtype() {
                atlas_core::StoredDType::F8E4M3 => {
                    let scales = read(&name.replace(".weight", ".scale"));
                    let columns = shape[1] as usize;
                    let values: Vec<f32> = bytes
                        .iter()
                        .enumerate()
                        .map(|(at, code)| {
                            let (row, column) = (at / columns, at % columns);
                            let block = row / 128 * columns.div_ceil(128) + column / 128;
                            e4m3_decode(*code) * ue8m0_decode(scales[block])
                        })
                        .collect();
                    matrix(&values, dense)
                }
                // Norms, position tables and the router keep their type class.
                atlas_core::StoredDType::Bf16
                    if shape.len() == 2 && !name.ends_with("ffn.gate.weight") =>
                {
                    matrix(&bf16_values(&bytes), dense)
                }
                atlas_core::StoredDType::Bf16 if shape.len() == 1 => {
                    (gguf_writer::F32, floats(&bf16_values(&bytes)))
                }
                atlas_core::StoredDType::Bf16 => (gguf_writer::BF16, bytes),
                atlas_core::StoredDType::F32 if shape.len() == 2 && dense != DenseStorage::Bf16 => {
                    let (values, _) = bytes.as_chunks::<4>();
                    let values: Vec<f32> = values.iter().map(|b| f32::from_le_bytes(*b)).collect();
                    matrix(&values, dense)
                }
                atlas_core::StoredDType::F32 => (gguf_writer::F32, bytes),
                atlas_core::StoredDType::I64 => {
                    let narrow = bytes
                        .as_chunks::<8>()
                        .0
                        .iter()
                        .flat_map(|b| b[..4].to_vec());
                    (gguf_writer::I32, narrow.collect())
                }
                other => panic!("{name} has unexpected dtype {other:?}"),
            };
            tensors = tensors.tensor(&gguf_name(name), type_id, &shape, bytes);
        }
        for (name, (matrix, experts)) in stacks {
            let shape = [experts.len() as u64, matrix[0], matrix[1]];
            let bytes = experts.into_values().flatten().collect();
            tensors = tensors.tensor(&name, gguf_writer::MXFP4, &shape, bytes);
        }
        let mut metadata = GgufWriter::default();
        for (key, value) in self.gguf_metadata() {
            if keep(&key) {
                metadata = metadata.with(&key, value);
            }
        }
        write_parts(metadata, tensors, parts)
    }

    /// The keys llama.cpp's converter writes for DeepSeek V4.
    fn gguf_metadata(&self) -> Vec<(String, MetaValue)> {
        let path = self.dir.path().join("inference").join("config.json");
        let config: serde_json::Value = ok(serde_json::from_slice(&ok(std::fs::read(path))));
        let count =
            |key: &str| MetaValue::U32(ok(u32::try_from(config[key].as_u64().unwrap_or(0))));
        let number = |key: &str| MetaValue::F32(config[key].as_f64().unwrap_or(0.0) as f32);
        let layers = self.args.n_layers;
        let clamp = || MetaValue::Array(6, vec![number("swiglu_limit"); layers]);
        // One entry more than there are layers, as in the real file.
        let ratios = config["compress_ratios"].as_array().map(|all| {
            all.iter()
                .map(|ratio| MetaValue::I32(ratio.as_i64().unwrap_or(0) as i32))
                .collect()
        });
        let mut all = vec![(
            "general.architecture".to_owned(),
            MetaValue::text("deepseek4"),
        )];
        for (key, value) in [
            ("block_count", MetaValue::U32(layers as u32)),
            ("embedding_length", count("dim")),
            ("expert_count", count("n_routed_experts")),
            ("expert_used_count", count("n_activated_experts")),
            ("expert_shared_count", count("n_shared_experts")),
            ("expert_feed_forward_length", count("moe_inter_dim")),
            ("expert_gating_func", MetaValue::U32(4)),
            ("expert_weights_scale", number("route_scale")),
            ("expert_weights_norm", MetaValue::Bool(true)),
            ("hash_layer_count", count("n_hash_layers")),
            ("swiglu_clamp_exp", clamp()),
            ("swiglu_clamp_shexp", clamp()),
            ("attention.head_count", count("n_heads")),
            ("attention.key_length", count("head_dim")),
            ("attention.q_lora_rank", count("q_lora_rank")),
            ("attention.output_group_count", count("o_groups")),
            ("attention.output_lora_rank", count("o_lora_rank")),
            (
                "attention.compress_ratios",
                MetaValue::Array(5, ratios.unwrap_or_default()),
            ),
            (
                "attention.compress_rope_freq_base",
                number("compress_rope_theta"),
            ),
            ("attention.indexer.head_count", count("index_n_heads")),
            ("attention.indexer.key_length", count("index_head_dim")),
            ("attention.indexer.top_k", count("index_topk")),
            ("attention.layer_norm_rms_epsilon", number("norm_eps")),
            ("attention.sliding_window", count("window_size")),
            ("rope.dimension_count", count("rope_head_dim")),
            ("rope.freq_base", number("rope_theta")),
            ("rope.scaling.type", MetaValue::text("yarn")),
            ("rope.scaling.factor", number("rope_factor")),
            (
                "rope.scaling.original_context_length",
                count("original_seq_len"),
            ),
            ("rope.scaling.yarn_beta_fast", number("beta_fast")),
            ("rope.scaling.yarn_beta_slow", number("beta_slow")),
            ("hyper_connection.count", count("hc_mult")),
            (
                "hyper_connection.sinkhorn_iterations",
                count("hc_sinkhorn_iters"),
            ),
            ("hyper_connection.epsilon", number("hc_eps")),
        ] {
            all.push((format!("deepseek4.{key}"), value));
        }
        all
    }
}

/// One file, or `parts` files of which the first holds only metadata.
fn write_parts(metadata: GgufWriter, tensors: GgufWriter, parts: usize) -> GgufTiny {
    let dir = ok(tempfile::tempdir());
    if parts == 1 {
        let path = dir.path().join("tiny.gguf");
        let whole = GgufWriter {
            tensors: tensors.tensors,
            ..metadata
        };
        ok(std::fs::write(&path, whole.build()));
        return GgufTiny { dir, path };
    }
    let total = tensors.tensors.len();
    let share = total.div_ceil(parts - 1);
    let path_of = |part: usize| {
        dir.path()
            .join(format!("tiny-{:05}-of-{parts:05}.gguf", part + 1))
    };
    for part in 0..parts {
        let mut file = if part == 0 {
            metadata.clone()
        } else {
            GgufWriter {
                tensors: tensors
                    .tensors
                    .iter()
                    .skip((part - 1) * share)
                    .take(share)
                    .cloned()
                    .collect(),
                ..GgufWriter::default()
            }
        };
        file = file
            .with("split.no", MetaValue::U16(part as u16))
            .with("split.count", MetaValue::U16(parts as u16))
            .with("split.tensors.count", MetaValue::I32(total as i32));
        ok(std::fs::write(path_of(part), file.build()));
    }
    let path = path_of(0);
    GgufTiny { dir, path }
}

impl GgufTiny {
    pub fn load(&self) -> (atlas_checkpoint::CheckpointIndex, atlas_core::ModelPlan) {
        use atlas_models::{
            ModelAdapter,
            deepseek_v4::{DeepSeekV4FlashAdapter, DeepSeekV4FlashConfig, map_gguf_tensors},
        };
        let gguf = ok(atlas_checkpoint::Gguf::open(&self.path));
        let config = ok(DeepSeekV4FlashConfig::from_gguf(&gguf, None)).config;
        let map = ok(map_gguf_tensors(&gguf, config.layers(), config.experts()));
        assert!(map.unused.is_empty(), "{:?}", map.unused);
        let index = ok(atlas_checkpoint::CheckpointIndex::from_gguf(
            gguf, &map.views,
        ));
        let plan = ok(DeepSeekV4FlashAdapter.build_plan(&config, &index));
        (index, plan)
    }
}
