//! A tiny DeepSeek-V4.1 checkpoint written again as GGUF, with the names, types
//! and metadata of Unsloth's files of the released model.

use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
};

use atlas_checkpoint::{CheckpointIndex, Gguf};
use atlas_core::{ModelPlan, QuantizedInputPolicy};
use atlas_models::{
    ModelAdapter, ModelError,
    deepseek_v41::{DeepSeekV41Adapter, DeepSeekV41Config, map_gguf_tensors},
};
use atlas_oracle::{
    config::NumericsMode,
    deepseek_v41::{DeepSeekV41Config as OracleConfig, hashing::NgramHash},
    formats::{e4m3_decode, ue8m0_decode},
    safetensors::TensorSpec,
};
use serde_json::Value;

use crate::{
    deepseek_gguf_fixture::{DenseStorage, bf16_values, floats, matrix},
    deepseek_v41_engine_fixture::EngineTiny,
    deepseek_v41_tiny_fixture::{tiny_shards, tiny_token_classes},
    gguf_writer::{self, GgufWriter, MetaValue, dequantize_q5_k, mxfp4_blocks, quantize_q5_k},
    ok,
};

const PREFIX: &str = "deepseek41";
const TABLES: &str = "per_layer_token_embd.weight";

/// How the joined Engram tables are written.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TableStorage {
    Dense(DenseStorage),
    /// Needs rows of a multiple of 256 values.
    Q5K,
    /// F32 with the values that `Q5K` rounds to.
    F32OfQ5K,
}

/// Which file holds the joined Engram tables.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TablePlace {
    /// The one file of the model.
    SameFile,
    /// The last part of a split model.
    LastPart,
    /// A file made for itself, under the name of the last part.
    RenamedToLastPart,
    /// A file made for itself, while the last part is missing.
    Apart,
}

#[derive(Clone, Copy, Debug)]
pub struct GgufForm {
    pub dense: DenseStorage,
    pub table: TableStorage,
    pub place: TablePlace,
}

pub type Metadata = BTreeMap<String, MetaValue>;

pub struct V41Gguf {
    directory: tempfile::TempDir,
    /// The first part.
    pub path: PathBuf,
    /// The file with the Engram tables, if it must be named.
    pub table: Option<PathBuf>,
}

/// `(name in GGUF, name in the checkpoint)` of what a layer holds beside its
/// experts and Engram tables.
const LAYER_NAMES: &[(&str, &str)] = &[
    ("attn_sinks.weight", "attn.attn_sink"),
    ("attn_q_a.weight", "attn.wq_a.weight"),
    ("attn_q_b.weight", "attn.wq_b.weight"),
    ("attn_q_a_norm.weight", "attn.q_norm.weight"),
    ("attn_kv.weight", "attn.wkv.weight"),
    ("attn_kv_a_norm.weight", "attn.kv_norm.weight"),
    ("attn_output_a.weight", "attn.wo_a.weight"),
    ("attn_output_b.weight", "attn.wo_b.weight"),
    ("attn_compressor_kv.weight", "attn.compressor.wkv.weight"),
    (
        "attn_compressor_gate.weight",
        "attn.compressor.wgate.weight",
    ),
    ("attn_compressor_norm.weight", "attn.compressor.norm.weight"),
    ("indexer.attn_q_b.weight", "attn.indexer.wq_b.weight"),
    ("indexer.proj.weight", "attn.indexer.weights_proj.weight"),
    ("indexer.attn_k.weight", "attn.indexer.wk.weight"),
    ("indexer.k_norm.weight", "attn.indexer.k_norm.weight"),
    ("engram_kv.weight", "engram.wkv.weight"),
    ("ffn_gate_inp.weight", "ffn.gate.weight"),
    ("exp_probs_b.bias", "ffn.gate.bias"),
    ("exp_probs_b_vl.bias", "ffn.gate.bias_vl"),
    ("ffn_gate_shexp.weight", "ffn.shared_experts.w1.weight"),
    ("ffn_down_shexp.weight", "ffn.shared_experts.w2.weight"),
    ("ffn_up_shexp.weight", "ffn.shared_experts.w3.weight"),
    ("attn_norm.weight", "attn_norm.weight"),
    ("ffn_norm.weight", "ffn_norm.weight"),
    ("hc_attn_fn.weight", "hc_attn_fn"),
    ("hc_attn_base.weight", "hc_attn_base"),
    ("hc_attn_scale.weight", "hc_attn_scale"),
    ("hc_ffn_fn.weight", "hc_ffn_fn"),
    ("hc_ffn_base.weight", "hc_ffn_base"),
    ("hc_ffn_scale.weight", "hc_ffn_scale"),
];

fn gguf_name(name: &str) -> String {
    match name {
        "embed.weight" => return "token_embd.weight".to_owned(),
        "norm.weight" => return "output_norm.weight".to_owned(),
        "head.weight" => return "output.weight".to_owned(),
        _ => {}
    }
    let parts = name
        .strip_prefix("layers.")
        .and_then(|rest| rest.split_once('.'));
    let target = parts.and_then(|(layer, part)| {
        let (target, _) = LAYER_NAMES.iter().find(|(_, atlas)| *atlas == part)?;
        Some(format!("blk.{layer}.{target}"))
    });
    match target {
        Some(target) => target,
        None => panic!("no GGUF name for {name}"),
    }
}

/// The values of an FP8 matrix with one scale per `block` rows and columns.
fn fp8_values(codes: &TensorSpec, scales: &TensorSpec, block: [usize; 2]) -> Vec<f32> {
    let columns = codes.shape[1];
    let across = columns.div_ceil(block[1]);
    codes
        .bytes
        .iter()
        .enumerate()
        .map(|(at, code)| {
            let (row, column) = (at / columns, at % columns);
            let scale = scales.bytes[row / block[0] * across + column / block[1]];
            e4m3_decode(*code) * ue8m0_decode(scale)
        })
        .collect()
}

fn wide(shape: &[usize]) -> Vec<u64> {
    shape.iter().map(|size| *size as u64).collect()
}

/// The tensors of the file, the joined tables apart.
fn tensors(config: &OracleConfig, form: GgufForm) -> (GgufWriter, Option<GgufWriter>) {
    let specs: BTreeMap<String, TensorSpec> = tiny_shards(config)
        .into_iter()
        .flatten()
        .map(|spec| (spec.name.clone(), spec))
        .collect();
    let mut file = GgufWriter::default();
    for (name, spec) in &specs {
        let scales = specs.get(&name.replace(".weight", ".scale"));
        let skipped = [".scale", "engram.embed.weight", "engram.q_weight"];
        if skipped.iter().any(|end| name.ends_with(end)) || name.contains(".ffn.experts.") {
            continue;
        }
        if let Some(stem) = name.strip_suffix("k_weight") {
            let query = bf16_values(&specs[&format!("{stem}q_weight")].bytes);
            let key = bf16_values(&spec.bytes);
            let folded: Vec<f32> = query.iter().zip(&key).map(|(q, k)| q * k).collect();
            let layer = stem.trim_start_matches("layers.");
            let layer = layer.trim_end_matches(".engram.");
            file = file.tensor(
                &format!("blk.{layer}.engram_gate.weight"),
                gguf_writer::F32,
                &wide(&spec.shape),
                floats(&folded),
            );
            continue;
        }
        let (type_id, bytes) = match (spec.dtype, scales) {
            ("F8_E4M3", Some(scales)) => matrix(&fp8_values(spec, scales, [32, 32]), form.dense),
            ("BF16", _) if spec.shape.len() == 2 && !name.ends_with("ffn.gate.weight") => {
                matrix(&bf16_values(&spec.bytes), form.dense)
            }
            ("BF16", _) => (gguf_writer::F32, floats(&bf16_values(&spec.bytes))),
            ("F32", _) => (gguf_writer::F32, spec.bytes.clone()),
            (other, _) => panic!("{name} has unexpected dtype {other}"),
        };
        file = file.tensor(&gguf_name(name), type_id, &wide(&spec.shape), bytes);
    }
    for layer in 0..config.n_layers {
        for (part, target) in [("w1", "gate"), ("w2", "down"), ("w3", "up")] {
            let mut blocks = Vec::new();
            let mut shape = Vec::new();
            for expert in 0..config.n_routed_experts {
                let name = format!("layers.{layer}.ffn.experts.{expert}.{part}");
                let codes = &specs[&format!("{name}.weight")];
                blocks.extend(mxfp4_blocks(
                    &codes.bytes,
                    &specs[&format!("{name}.scale")].bytes,
                ));
                shape = vec![
                    config.n_routed_experts as u64,
                    codes.shape[0] as u64,
                    codes.shape[1] as u64 * 2,
                ];
            }
            let name = format!("blk.{layer}.ffn_{target}_exps.weight");
            file = file.tensor(&name, gguf_writer::MXFP4, &shape, blocks);
        }
    }
    let table = config.engram.as_ref().map(|engram| {
        let mut values = Vec::new();
        for layer in &engram.layer_ids {
            let name = format!("layers.{layer}.engram.embed");
            let codes = &specs[&format!("{name}.weight")];
            values.extend(fp8_values(codes, &specs[&format!("{name}.scale")], [1, 32]));
        }
        let shape = [
            (values.len() / engram.head_dim) as u64,
            engram.head_dim as u64,
        ];
        let (type_id, bytes) = match form.table {
            TableStorage::Dense(storage) => matrix(&values, storage),
            TableStorage::Q5K => (gguf_writer::Q5_K, quantize_q5_k(&values)),
            TableStorage::F32OfQ5K => (
                gguf_writer::F32,
                floats(&dequantize_q5_k(&quantize_q5_k(&values))),
            ),
        };
        GgufWriter::default().tensor(TABLES, type_id, &shape, bytes)
    });
    (file, table)
}

/// The keys of the released file, with the values of a tiny config.
fn metadata(json: &Value, config: &OracleConfig) -> Metadata {
    let number = |key: &str| match json[key].as_f64() {
        Some(value) => value,
        None => panic!("{key} is not a number"),
    };
    let u32s =
        |values: Vec<u32>| MetaValue::Array(4, values.into_iter().map(MetaValue::U32).collect());
    let list = |key: &str| {
        let values = json[key].as_array().map(|all| {
            all.iter()
                .filter_map(|value| value.as_u64())
                .map(|value| value as u32)
                .collect()
        });
        u32s(values.unwrap_or_default())
    };
    let mut keys: Vec<(&str, MetaValue)> = vec![
        ("context_length", MetaValue::U32(1 << 20)),
        ("attention.head_count_kv", MetaValue::U32(1)),
        ("expert_gating_func", MetaValue::U32(4)),
        ("expert_weights_norm", MetaValue::Bool(true)),
        ("rope.scaling.type", MetaValue::text("yarn")),
        ("hash_layer_count", MetaValue::U32(0)),
        ("attention.kv_source_layers", list("kv_source_layers")),
        (
            "attention.indexer.source_layers",
            list("index_source_layers"),
        ),
        (
            "attention.indexer.candidate_source_layer",
            MetaValue::I32(number("candidate_source_layer") as i32),
        ),
    ];
    for (key, source) in [
        ("block_count", "n_layers"),
        ("embedding_length", "dim"),
        ("attention.head_count", "n_heads"),
        ("expert_count", "n_routed_experts"),
        ("expert_used_count", "n_activated_experts"),
        ("expert_shared_count", "n_shared_experts"),
        ("expert_feed_forward_length", "moe_inter_dim"),
        ("attention.key_length", "head_dim"),
        ("attention.value_length", "head_dim"),
        ("rope.dimension_count", "rope_head_dim"),
        ("attention.q_lora_rank", "q_lora_rank"),
        ("attention.sliding_window", "window_size"),
        ("attention.indexer.head_count", "index_n_heads"),
        ("attention.indexer.key_length", "index_head_dim"),
        ("attention.indexer.top_k", "index_topk"),
        ("attention.output_group_count", "o_groups"),
        ("attention.output_lora_rank", "o_lora_rank"),
        ("hyper_connection.count", "hc_mult"),
        ("hyper_connection.sinkhorn_iterations", "hc_sinkhorn_iters"),
        (
            "attention.indexer.candidate_top_k_blocks",
            "candidate_topk_blocks",
        ),
        (
            "attention.indexer.candidate_block_size",
            "candidate_block_size",
        ),
        ("rope.scaling.original_context_length", "original_seq_len"),
    ] {
        keys.push((key, MetaValue::U32(number(source) as u32)));
    }
    for (key, source) in [
        ("rope.scaling.factor", "rope_factor"),
        ("rope.scaling.yarn_beta_fast", "beta_fast"),
        ("rope.scaling.yarn_beta_slow", "beta_slow"),
        ("rope.freq_base", "rope_theta"),
        ("attention.layer_norm_rms_epsilon", "norm_eps"),
        ("expert_weights_scale", "route_scale"),
        ("attention.compress_rope_freq_base", "compress_rope_theta"),
        ("hyper_connection.epsilon", "hc_eps"),
    ] {
        keys.push((key, MetaValue::F32(number(source) as f32)));
    }
    let limit = || MetaValue::F32(number("swiglu_limit") as f32);
    for key in ["swiglu_clamp_exp", "swiglu_clamp_shexp"] {
        let limits = (0..config.n_layers).map(|_| limit()).collect();
        keys.push((key, MetaValue::Array(6, limits)));
    }
    // The released file appends the ratios of three drafter layers.
    let ratios = config.compress_ratios.iter().copied().chain([0; 3]);
    let ratios = ratios.map(|ratio| MetaValue::I32(ratio as i32)).collect();
    keys.push(("attention.compress_ratios", MetaValue::Array(5, ratios)));
    let classes = tiny_token_classes(config.vocab_size);
    if let Some(engram) = &config.engram {
        let hash = ok(NgramHash::new(engram, &classes));
        let u64s = |lists: &[Vec<u64>]| {
            MetaValue::Array(
                10,
                lists
                    .iter()
                    .flatten()
                    .copied()
                    .map(MetaValue::U64)
                    .collect(),
            )
        };
        let mut first = 0;
        let mut offsets = Vec::new();
        for (layer, rows) in hash.offsets.iter().zip(&engram.num_embeddings) {
            offsets.push(layer.iter().map(|offset| first + offset).collect());
            first += *rows as u64;
        }
        let class_of = classes.class_of_token.iter();
        let class_of = class_of
            .map(|class| MetaValue::I32(*class as i32))
            .collect();
        let count = |value: usize| MetaValue::U32(value as u32);
        keys.extend([
            ("ple.layers", list("engram_layer_ids")),
            ("ple.ngram_size", count(engram.max_ngram_size)),
            ("ple.heads_per_ngram", count(engram.n_heads)),
            ("embedding_length_per_layer_input", count(engram.head_dim)),
            ("ple.layer_multipliers", u64s(&hash.multipliers)),
            ("ple.head_offsets", u64s(&offsets)),
            ("ple.head_vocab_sizes", u64s(&hash.primes)),
            ("engram.vocab_size", count(engram.vocab_size)),
            ("engram.pad_token_id", count(engram.pad_id)),
            (
                "engram.compressed_vocab_size",
                count(engram.compressed_vocab_size),
            ),
            ("engram.token_map", MetaValue::Array(5, class_of)),
        ]);
    }
    let mut all: Metadata = keys
        .into_iter()
        .map(|(key, value)| (format!("{PREFIX}.{key}"), value))
        .collect();
    let mut tokens: Vec<MetaValue> = (1..config.vocab_size)
        .map(|token| MetaValue::Text(format!("t{token}")))
        .collect();
    tokens.push(MetaValue::text("<\u{ff5c}deepseek_image\u{ff5c}>"));
    all.insert(
        "tokenizer.ggml.tokens".to_owned(),
        MetaValue::Array(8, tokens),
    );
    all.insert("general.architecture".to_owned(), MetaValue::text(PREFIX));
    all
}

fn with_split(file: GgufWriter, number: usize, count: usize, tensors: usize) -> GgufWriter {
    file.with("split.no", MetaValue::U16(number as u16))
        .with("split.count", MetaValue::U16(count as u16))
        .with("split.tensors.count", MetaValue::I32(tensors as i32))
}

impl EngineTiny {
    pub fn as_gguf(&self, form: GgufForm) -> V41Gguf {
        self.as_gguf_with(form, |_| {})
    }

    /// [`Self::as_gguf`] with edited metadata.
    pub fn as_gguf_with(&self, form: GgufForm, edit: impl FnOnce(&mut Metadata)) -> V41Gguf {
        let config = ok(OracleConfig::from_json(self.config()));
        let mut keys = metadata(self.config(), &config);
        edit(&mut keys);
        let mut head = GgufWriter::default();
        for (key, value) in keys {
            head = head.with(&key, value);
        }
        let (mut model, table) = tensors(&config, form);
        let directory = ok(tempfile::tempdir());
        let place = |name: &str| directory.path().join(name);
        let write = |path: &Path, file: GgufWriter| ok(std::fs::write(path, file.build()));
        if form.place == TablePlace::SameFile {
            head.tensors = model.tensors;
            head.tensors
                .extend(table.into_iter().flat_map(|table| table.tensors));
            let path = place("tiny.gguf");
            write(&path, head);
            return V41Gguf {
                directory,
                path,
                table: None,
            };
        }
        let Some(table) = table else {
            panic!("a model without Engram layers has no table to place");
        };
        let total = model.tensors.len() + 1;
        let rest = model.tensors.split_off(total / 2);
        let second = GgufWriter {
            tensors: rest,
            ..GgufWriter::default()
        };
        let part = |number: usize| place(&format!("tiny-{number:05}-of-00004.gguf"));
        for (number, file) in [head, model, second].into_iter().enumerate() {
            write(&part(number + 1), with_split(file, number, 4, total));
        }
        let own = place("tables.gguf_file");
        let (table_path, number, count) = match form.place {
            TablePlace::Apart => (own, 0, 1),
            TablePlace::RenamedToLastPart => (part(4), 0, 1),
            TablePlace::LastPart | TablePlace::SameFile => (part(4), 3, 4),
        };
        write(&table_path, with_split(table, number, count, total));
        V41Gguf {
            path: part(1),
            table: (form.place == TablePlace::Apart).then_some(table_path),
            directory,
        }
    }
}

impl V41Gguf {
    pub fn root(&self) -> &Path {
        self.directory.path()
    }

    pub fn open(&self) -> Gguf {
        ok(match &self.table {
            Some(table) => Gguf::open_with_replacement(&self.path, table),
            None => Gguf::open(&self.path),
        })
    }

    /// The configuration from the metadata alone, the index and the plan.
    pub fn load(&self, mode: NumericsMode) -> (CheckpointIndex, ModelPlan) {
        let (index, plan, config) = ok(self.try_load());
        let plan = match mode {
            NumericsMode::F32 => plan,
            NumericsMode::UpstreamQat => plan.with_quantized_input_policy(
                QuantizedInputPolicy::DynamicBlockFp8Ue8m0(ok(config.quantized_input_policy())),
            ),
        };
        (index, plan)
    }

    pub fn try_load(&self) -> Result<(CheckpointIndex, ModelPlan, DeepSeekV41Config), ModelError> {
        let gguf = self.open();
        let config = DeepSeekV41Config::from_gguf(&gguf, None)?.config;
        let map = map_gguf_tensors(&gguf, &config)?;
        assert!(map.unused.is_empty(), "{:?}", map.unused);
        let index = ok(CheckpointIndex::from_gguf(gguf, &map.views));
        match DeepSeekV41Adapter.build_plan(&config, &index) {
            Ok(plan) => Ok((index, plan, config)),
            Err(error) => Err(error),
        }
    }

    /// The token classes that the file holds.
    pub fn token_classes(&self) -> Vec<u32> {
        match ok(atlas_models::deepseek_v41::gguf_token_classes(&self.open())) {
            Some(classes) => classes,
            None => panic!("the file has no token classes"),
        }
    }
}
