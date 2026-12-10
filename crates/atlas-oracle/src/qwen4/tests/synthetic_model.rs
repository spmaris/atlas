//! End-to-end smoke test on a tiny pseudo-random checkpoint: wiring, state
//! progression, capture and the typed errors.
use std::path::Path;

use super::super::model::{Qwen4Model, StageData};
use super::super::ple_hash::PleHash;
use super::super::{Precision, Qwen4Config};
use super::{tiny_config, tiny_config_json};
use crate::error::OracleError;
use crate::formats::f32_to_bf16_bits;
use crate::safetensors::{TensorSpec, write_safetensors};

const P: &str = "model.language_model.";

struct Builder {
    specs: Vec<TensorSpec>,
    seed: u64,
}

impl Builder {
    fn bf16(&mut self, name: &str, shape: &[usize], scale: f32) {
        let count: usize = shape.iter().product();
        let mut bytes = Vec::with_capacity(count * 2);
        for _ in 0..count {
            self.seed = self
                .seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let unit = ((self.seed >> 40) as f32 / (1_u64 << 24) as f32) - 0.5;
            bytes.extend(f32_to_bf16_bits(unit * scale).to_le_bytes());
        }
        self.specs
            .push(TensorSpec::new(name, "BF16", shape.to_vec(), bytes));
    }

    fn i64s(&mut self, name: &str, values: &[i64]) {
        let bytes = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        self.specs
            .push(TensorSpec::new(name, "I64", vec![values.len()], bytes));
    }

    fn hyper(&mut self, p: &str, cfg: &Qwen4Config, inject: bool) {
        let s = cfg.stream_width();
        self.bf16(&format!("{p}hc_norm.weight"), &[s], 0.2);
        self.bf16(
            &format!("{p}input_mix_weight_down.weight"),
            &[cfg.hc_lowrank, s],
            1.0,
        );
        self.bf16(
            &format!("{p}input_mix_weight_up.weight"),
            &[s, cfg.hc_lowrank],
            1.0,
        );
        if inject {
            self.bf16(
                &format!("{p}block_inject_weight.weight"),
                &[cfg.hc_count, s],
                1.0,
            );
        }
    }
}

fn write_checkpoint(dir: &Path, cfg: &Qwen4Config) {
    let mut b = Builder {
        specs: Vec::new(),
        seed: 7,
    };
    let (h, s, v) = (cfg.hidden, cfg.stream_width(), cfg.vocab_size);
    b.bf16("lm_head.weight", &[v, h], 1.0);
    b.bf16(&format!("{P}embed_tokens.weight"), &[v, h], 1.0);
    b.hyper(&format!("{P}hyper_connection_mixer."), cfg, false);
    for i in 0..cfg.layers.len() {
        let p = format!("{P}layers.{i}.");
        b.hyper(&format!("{p}attn_hyper_connection."), cfg, true);
        b.hyper(&format!("{p}mlp_hyper_connection."), cfg, true);
        let (e, f, sf) = (cfg.experts, cfg.moe_inter, cfg.shared_inter);
        b.bf16(&format!("{p}mlp.experts.gate_up_proj"), &[e, 2 * f, h], 0.5);
        b.bf16(&format!("{p}mlp.experts.down_proj"), &[e, h, f], 0.5);
        b.bf16(&format!("{p}mlp.gate.weight"), &[e, h], 1.0);
        b.bf16(
            &format!("{p}mlp.shared_expert.gate_proj.weight"),
            &[sf, h],
            0.5,
        );
        b.bf16(
            &format!("{p}mlp.shared_expert.up_proj.weight"),
            &[sf, h],
            0.5,
        );
        b.bf16(
            &format!("{p}mlp.shared_expert.down_proj.weight"),
            &[h, sf],
            0.5,
        );
        b.bf16(&format!("{p}mlp.shared_expert_gate.weight"), &[1, h], 0.5);
        if i == 0 {
            let (nv, dv, cd) = (cfg.gdn_value_heads, cfg.gdn_value_dim, cfg.gdn_conv_dim());
            let n = |x: &str| format!("{p}linear_attn.{x}");
            b.bf16(&n("in_proj_qkv.weight"), &[cd, h], 1.0);
            b.bf16(&n("in_proj_z.weight"), &[nv * dv, h], 1.0);
            b.bf16(&n("in_proj_b.weight"), &[nv, h], 1.0);
            b.bf16(&n("in_proj_a.weight"), &[nv, h], 1.0);
            b.bf16(&n("conv1d.weight"), &[cd, 1, cfg.gdn_conv_kernel], 1.0);
            b.bf16(&n("A_log"), &[nv], 1.0);
            b.bf16(&n("dt_bias"), &[nv], 1.0);
            b.bf16(&n("norm.weight"), &[dv], 1.0);
            b.bf16(&n("out_proj.weight"), &[h, nv * dv], 1.0);
        } else {
            let (nh, nkv, hd) = (cfg.heads, cfg.kv_heads, cfg.head_dim);
            let n = |x: &str| format!("{p}self_attn.{x}");
            b.bf16(&n("q_proj.weight"), &[nh * hd * 2, h], 1.0);
            b.bf16(&n("k_proj.weight"), &[nkv * hd, h], 1.0);
            b.bf16(&n("v_proj.weight"), &[nkv * hd, h], 1.0);
            b.bf16(&n("o_proj.weight"), &[h, nh * hd], 1.0);
            b.bf16(&n("q_norm.weight"), &[hd], 0.2);
            b.bf16(&n("k_norm.weight"), &[hd], 0.2);
            let ih = 4;
            b.bf16(&n("indexer.index_qk_proj.weight"), &[3 * ih, h], 1.0);
            b.bf16(&n("indexer.q_layernorm.weight"), &[ih], 0.2);
            b.bf16(&n("indexer.k_layernorm.weight"), &[ih], 0.2);
        }
        if i == 0 {
            let d = cfg.ple_embed_dim;
            let n = |x: &str| format!("{p}ple.{x}");
            b.bf16(&n("conv1d.weight"), &[s, 1, cfg.ple_conv_kernel], 1.0);
            b.bf16(&n("key_proj.weight"), &[s, d], 0.5);
            b.bf16(&n("value_proj.weight"), &[h, d], 0.5);
            for x in ["norm_key", "norm_query", "norm_conv"] {
                b.bf16(&n(&format!("{x}.weight")), &[s], 0.2);
            }
            let hash = PleHash::new(cfg, 0);
            let q = |x: &str| n(&format!("ple_embedding.{x}"));
            b.i64s(&q("layer_multipliers"), &hash.multipliers);
            b.i64s(&q("ngram_heads_vocab_sizes"), &hash.head_sizes);
            b.i64s(&q("ngram_heads_offsets"), &hash.head_offsets);
            let total: i64 = hash.head_sizes.iter().sum();
            let shard_rows = (total as usize).div_ceil(cfg.ngram_shards);
            for j in 0..cfg.ngram_shards {
                b.bf16(
                    &q(&format!("ngram_embedding.shard_{j}.weight")),
                    &[shard_rows, cfg.ple_row_width()],
                    1.0,
                );
            }
        }
    }
    write_safetensors(&dir.join("model-00001-of-00001.safetensors"), &b.specs).unwrap();
    let map: serde_json::Map<String, serde_json::Value> = b
        .specs
        .iter()
        .map(|t| (t.name.clone(), "model-00001-of-00001.safetensors".into()))
        .collect();
    let index = serde_json::json!({"weight_map": map});
    std::fs::write(dir.join("model.safetensors.index.json"), index.to_string()).unwrap();
}

fn ple_on_layer_zero(t: &mut serde_json::Value) {
    t["ple_layer_ids"] = serde_json::json!([1]);
}

#[test]
fn tiny_model_steps_deterministically_and_reports_typed_errors() {
    let dir = tempfile::tempdir().unwrap();
    let cfg = tiny_config(&ple_on_layer_zero);
    write_checkpoint(dir.path(), &cfg);
    std::fs::write(
        dir.path().join("config.json"),
        tiny_config_json(&ple_on_layer_zero),
    )
    .unwrap();
    for mode in [Precision::F32, Precision::Bf16] {
        let model = Qwen4Model::open(dir.path(), mode).unwrap();
        let mut a = model.new_state();
        let mut b = model.new_state();
        for token in [3_u32, 9, 5] {
            let plain = model.step(&mut a, token, false).unwrap();
            let full = model.step(&mut b, token, true).unwrap();
            assert_eq!(plain.logits, full.logits);
            assert_eq!(plain.logits.len(), cfg.vocab_size);
            assert!(plain.logits.iter().all(|x| x.is_finite()));
            assert!(plain.stages.is_empty());
            for name in [
                "embedding",
                "L00_ple",
                "L00_attn_in",
                "L01_attn_out",
                "L01_mlp_in",
                "L01_router_logits",
                "L01_router_ids",
                "L01_router_weights",
                "L01_moe_out",
                "L01_stream_out",
                "final_hidden",
                "logits",
            ] {
                assert!(full.stage(name).is_some(), "{name}");
            }
            assert!(full.stage("L01_ple").is_none());
            match full.stage("L00_router_ids") {
                Some(StageData::I32(ids)) => assert_eq!(ids.len(), cfg.experts_per_token),
                other => panic!("router ids: {other:?}"),
            }
        }
        assert_eq!(a.position(), 3);
        for position in 3..12 {
            let out = model.step(&mut a, (position % 7) as u32, true).unwrap();
            assert!(out.logits.iter().all(|x| x.is_finite()));
            match out.stage("L01_index_groups") {
                Some(StageData::I32(groups)) => {
                    assert!(position >= 5, "{position}");
                    assert_eq!(groups.len(), 2);
                }
                None => assert!(position < 5, "{position}"),
                other => panic!("index groups: {other:?}"),
            }
        }
        let err = model.step(&mut a, 1, false).unwrap_err();
        assert_eq!(
            err,
            OracleError::ContextExceeded {
                position: 12,
                limit: 12
            }
        );
        let mut c = model.new_state();
        let err = model.step(&mut c, 64, false).unwrap_err();
        assert_eq!(
            err,
            OracleError::InvalidToken {
                token: 64,
                vocab_size: 64
            }
        );
    }
}
