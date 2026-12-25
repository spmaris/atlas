//! The tiny window-only DeepSeek-V4 checkpoint with an Engram layer before the
//! first and the last attention. Its projections have the 128 x 128 scale blocks
//! of the other tensors or the 32 x 32 of a released DeepSeek-V4.1 checkpoint. Hash constants and expected values come from the
//! oracle.

use std::path::PathBuf;

use atlas_checkpoint::CheckpointIndex;
use atlas_core::{
    EngramPlan, Fp8BlockEdge, ModelPlan, Operation, OperationKind, QuantizationMetadata,
    StoredDType, TensorId, TensorRole, TensorSpec, WeightGroup, WeightGroupId, WeightGroupKind,
    WeightGroupMember,
};
use atlas_oracle::config::ModelArgs;
use atlas_oracle::deepseek_v41::{
    TokenClasses,
    config::EngramConfig,
    engram::Engram,
    hashing::NgramHash,
    matrix::{QuantFormat, QuantMatrix},
};
use atlas_oracle::formats::{bf16_to_f32, e4m3_encode, e4m3_lut, f32_to_bf16_bits, ue8m0_decode};
use atlas_oracle::safetensors::TensorSpec as StoredTensor;
use atlas_oracle::synthetic;

use crate::backend::hyper_connection::values;
use crate::deepseek_adapter_fixture::{AdapterTiny, adapter_tiny_with, inference_config};
use crate::ok;

pub const LAYERS: [usize; 2] = [0, 2];
pub const PAD_TOKEN: u32 = 2;
pub const EOS_TOKEN: u32 = 1;
/// Class of each of the 16 tokens; 8, 12 and 15 share one with another token.
pub const CLASS_OF_TOKEN: [u32; 16] = [0, 1, 2, 3, 4, 5, 6, 7, 3, 8, 9, 10, 4, 11, 12, 5];
const CLASSES: usize = 13;
const NGRAM: usize = 4;
const HEADS: usize = 2;
const ROW: usize = 64;
const EMBED: usize = (NGRAM - 1) * HEADS * ROW;
/// Sums of the primes from 100 up, restarting for each n-gram size.
const TABLE_ROWS: [usize; 2] = [
    101 + 103 + 107 + 109 + 113 + 127,
    131 + 137 + 139 + 149 + 151 + 157,
];
const EPSILON: f32 = 1e-5;

pub struct EngramLayer {
    pub module: Engram,
    /// E4M3 codes and E8M0 scales of the table.
    codes: Vec<u8>,
    scales: Vec<u8>,
}

pub struct EngramTiny {
    pub base: AdapterTiny,
    pub hash: NgramHash,
    pub layers: Vec<EngramLayer>,
    edge: Fp8BlockEdge,
}

fn picks(seed: u64, count: usize, choices: &[f32]) -> Vec<u8> {
    values(seed, count, 1.0)
        .into_iter()
        .map(|unit| ((unit + 1.0) / 2.0 * choices.len() as f32) as usize)
        .map(|at| e4m3_encode(choices[at]))
        .collect()
}

/// BF16 values, which both the file and the oracle hold.
fn weight(seed: u64, count: usize) -> Vec<f32> {
    values(seed, count, 1.5)
        .into_iter()
        .map(|value| bf16_to_f32(f32_to_bf16_bits(value)))
        .collect()
}

fn bf16_bytes(values: &[f32]) -> Vec<u8> {
    let bits = values.iter().map(|value| f32_to_bf16_bits(*value));
    bits.flat_map(u16::to_le_bytes).collect()
}

fn name(layer: usize, tensor: &str) -> String {
    format!("layers.{layer}.engram.{tensor}")
}

/// One layer's tensors and the oracle's view of them. The projection's codes
/// and scales make every sum exact, so the order of summation does not matter.
fn layer(index: usize, args: &ModelArgs, edge: usize) -> (EngramLayer, Vec<StoredTensor>) {
    let (id, rows) = (LAYERS[index], TABLE_ROWS[index]);
    let seed = 1000 * (index as u64 + 1);
    let (streams, dim) = (args.hc_mult, args.dim);
    let out = (streams + 1) * dim;
    let codes = picks(seed, rows * ROW, &[-1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.75]);
    let scales: Vec<u8> = (0..rows * ROW / 32)
        .map(|at| 126 + (at % 3) as u8)
        .collect();
    let projection = picks(seed + 1, out * EMBED, &[-2.0, -1.0, 0.0, 1.0, 1.5]);
    let columns = EMBED / edge;
    let blocks: Vec<u8> = (0..out / edge * columns)
        .map(|at| 119 + (at % 3) as u8)
        .collect();
    let small_blocks = (0..out / 32)
        .flat_map(|row| (0..EMBED / 32).map(move |column| (row * 32 / edge, column * 32 / edge)))
        .map(|(row, column)| blocks[row * columns + column])
        .collect();
    let query = weight(seed + 2, streams * dim);
    let key = weight(seed + 3, streams * dim);
    let stored = |tensor: &str, dtype, shape: [usize; 2], bytes: Vec<u8>| {
        StoredTensor::new(&name(id, tensor), dtype, shape.to_vec(), bytes)
    };
    let tensors = vec![
        stored("embed.weight", "F8_E4M3", [rows, ROW], codes.clone()),
        stored("embed.scale", "F8_E8M0", [rows, ROW / 32], scales.clone()),
        stored("wkv.weight", "F8_E4M3", [out, EMBED], projection.clone()),
        stored("wkv.scale", "F8_E8M0", [out / edge, columns], blocks),
        stored("q_weight", "BF16", [streams, dim], bf16_bytes(&query)),
        stored("k_weight", "BF16", [streams, dim], bf16_bytes(&key)),
    ];
    let module = Engram {
        wkv: QuantMatrix {
            format: QuantFormat::Fp8,
            out,
            inp: EMBED,
            codes: projection,
            scales: small_blocks,
        },
        q_weight: query,
        k_weight: key,
        dim,
        norm_eps: EPSILON,
    };
    let layer = EngramLayer {
        module,
        codes,
        scales,
    };
    (layer, tensors)
}

pub fn engram_tiny(seed: u64) -> EngramTiny {
    engram_tiny_with_blocks(seed, Fp8BlockEdge::Edge128)
}

/// [`engram_tiny`] with projections scaled in blocks of `edge`.
pub fn engram_tiny_with_blocks(seed: u64, edge: Fp8BlockEdge) -> EngramTiny {
    let mut inference = inference_config();
    inference["compress_ratios"] = serde_json::json!([0, 0, 0, 0]);
    let args = ok(ModelArgs::from_json_str(&inference.to_string()));
    let mut tensors = synthetic::tiny_tensors(&args, seed);
    let mut layers = Vec::new();
    for index in 0..LAYERS.len() {
        let (built, stored) = layer(index, &args, edge.get() as usize);
        layers.push(built);
        tensors.extend(stored);
    }
    let config = EngramConfig {
        layer_ids: LAYERS.to_vec(),
        num_embeddings: TABLE_ROWS.to_vec(),
        max_ngram_size: NGRAM,
        vocab_size: 100,
        n_heads: HEADS,
        head_dim: ROW,
        pad_id: PAD_TOKEN as usize,
        compressed_vocab_size: CLASSES,
    };
    let classes = TokenClasses {
        class_of_token: CLASS_OF_TOKEN.to_vec(),
    };
    EngramTiny {
        hash: ok(NgramHash::new(&config, &classes)),
        base: adapter_tiny_with(inference, args, tensors),
        layers,
        edge,
    }
}

impl EngramTiny {
    pub fn index(&self) -> CheckpointIndex {
        self.base.index()
    }

    /// Every file that holds tensor data.
    pub fn shards(&self) -> Vec<PathBuf> {
        let entries = ok(std::fs::read_dir(self.base.dir.path()));
        entries
            .map(|entry| ok(entry).path())
            .filter(|path| path.extension().is_some_and(|kind| kind == "safetensors"))
            .collect()
    }

    /// The base model's plan with the Engram operations.
    pub fn plan(&self, index: &CheckpointIndex) -> ModelPlan {
        let base = self.base.plan(index);
        let mut tensors: Vec<TensorSpec> = base.tensors().cloned().collect();
        let mut groups: Vec<WeightGroup> = base.weight_groups().cloned().collect();
        let mut operations = Vec::new();
        for operation in base.operations() {
            let position = match operation.kind() {
                OperationKind::StreamMix { layer, site }
                    if *site == atlas_core::HyperConnectionSite::Attention =>
                {
                    LAYERS.iter().position(|id| *id == *layer as usize)
                }
                _ => None,
            };
            if let Some(position) = position {
                operations.push(self.declare(position, &mut tensors, &mut groups));
            }
            operations.push(operation.clone());
        }
        ok(ModelPlan::new(base.name(), tensors, groups, operations))
            .with_residual_streams(base.residual_streams())
    }

    fn declare(
        &self,
        position: usize,
        tensors: &mut Vec<TensorSpec>,
        groups: &mut Vec<WeightGroup>,
    ) -> Operation {
        let id = LAYERS[position];
        let (streams, dim) = (self.base.args.hc_mult as u64, self.base.args.dim as u64);
        let (rows, embed, row) = (TABLE_ROWS[position] as u64, EMBED as u64, ROW as u64);
        let out = (streams + 1) * dim;
        let edge = u64::from(self.edge.get());
        let mut declare = |tensor: &str, dtype, shape: [u64; 2], block: Option<[u32; 2]>| {
            let full = name(id, tensor);
            let scale = full.replace(".weight", ".scale");
            let quantization = block.map(|block| {
                QuantizationMetadata::new_block(block, Some(TensorId::from_name(&scale)))
            });
            let tensor = TensorId::from_name(&full);
            tensors.push(TensorSpec::new(
                tensor,
                full,
                shape.to_vec(),
                dtype,
                quantization,
            ));
            tensor
        };
        use StoredDType::{Bf16, F8E4M3, F8E8M0};
        let table = declare("embed.weight", F8E4M3, [rows, row], Some([1, 32]));
        let table_scale = declare("embed.scale", F8E8M0, [rows, row / 32], None);
        let members = [
            (
                declare(
                    "wkv.weight",
                    F8E4M3,
                    [out, embed],
                    Some([self.edge.get(); 2]),
                ),
                TensorRole::EngramKeyValueWeight,
            ),
            (
                declare("wkv.scale", F8E8M0, [out / edge, embed / edge], None),
                TensorRole::EngramKeyValueScale,
            ),
            (
                declare("q_weight", Bf16, [streams, dim], None),
                TensorRole::EngramQueryWeight,
            ),
            (
                declare("k_weight", Bf16, [streams, dim], None),
                TensorRole::EngramKeyWeight,
            ),
        ];
        let layer = id as u32;
        let group = WeightGroupId::new(1_000_000 + id as u64);
        groups.push(WeightGroup::new(
            group,
            WeightGroupKind::NgramEmbedding { layer },
            members
                .map(|(tensor, role)| WeightGroupMember::new(tensor, role))
                .to_vec(),
        ));
        let multipliers = self.hash.multipliers[position].iter();
        let plan = ok(EngramPlan::new(
            streams as u32,
            dim,
            NGRAM as u32,
            HEADS as u32,
            row,
            self.hash.primes[position].clone(),
            multipliers.map(|value| ok(i64::try_from(*value))).collect(),
            CLASSES as u32,
            PAD_TOKEN,
            EPSILON,
            table,
            Some(table_scale),
        ));
        Operation::with_engram(layer, group, plan)
    }

    /// The oracle's looked-up values for the newest of `tokens`.
    pub fn looked_up(&self, position: usize, tokens: &[u32]) -> Vec<f32> {
        let classes: Vec<u32> = tokens
            .iter()
            .map(|token| CLASS_OF_TOKEN[*token as usize])
            .collect();
        let layer = &self.layers[position];
        let rows = self.hash.rows(position, &classes);
        rows.into_iter()
            .flat_map(|row| {
                let start = row as usize * ROW;
                (start..start + ROW).map(|at| {
                    e4m3_lut()[usize::from(layer.codes[at])] * ue8m0_decode(layer.scales[at / 32])
                })
            })
            .collect()
    }
}
