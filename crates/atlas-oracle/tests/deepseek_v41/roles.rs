//! Layer roles of the released model, from its `inference/config.json`.
use atlas_oracle::deepseek_v41::DeepSeekV41Config;
use atlas_oracle::deepseek_v41::math::{Rotary, YarnParams};
use atlas_oracle::deepseek_v41::roles::{CandidateRole, LayerRole, SelectionRole};
use atlas_oracle::error::OracleError;

/// The fields of the official file that this reference reads.
pub fn released_config() -> serde_json::Value {
    let ratios: Vec<usize> = (0..43)
        .map(|layer| match layer {
            2..=19 => 2,
            20..=39 => 1,
            _ => 0,
        })
        .collect();
    serde_json::json!({
        "vocab_size": 129280, "dim": 5120, "moe_inter_dim": 2304, "n_layers": 40,
        "n_heads": 64, "n_routed_experts": 384, "n_shared_experts": 1,
        "n_activated_experts": 6, "score_func": "sqrtsoftplus", "route_scale": 1.5,
        "swiglu_limit": 10.0, "q_lora_rank": 1280, "head_dim": 512, "rope_head_dim": 64,
        "norm_eps": 1e-20, "o_groups": 8, "o_lora_rank": 1024, "window_size": 128,
        "kv_source_layers": [2, 8, 14, 20],
        "index_source_layers": [2, 8, 14, 20, 24, 28, 32, 36],
        "original_seq_len": 65536, "rope_theta": 10000, "rope_factor": 16,
        "beta_fast": 32, "beta_slow": 1, "index_n_heads": 32, "index_head_dim": 128,
        "index_topk": 512, "candidate_source_layer": 20, "candidate_topk_blocks": 2048,
        "candidate_block_size": 8, "hc_mult": 4, "hc_sinkhorn_iters": 20, "hc_eps": 1e-06,
        "engram_layer_ids": [1, 14], "engram_vocab_size": 16000000,
        "engram_num_embeddings": [384006168, 384016682], "engram_max_ngram_size": 4,
        "engram_pad_id": 2, "engram_compressed_vocab_size": 99092, "engram_n_heads": 8,
        "engram_head_dim": 256, "dtype": "fp8", "expert_dtype": "fp4",
        "compress_rope_theta": 160000, "compress_ratios": ratios,
    })
}

fn roles(json: &serde_json::Value) -> Result<Vec<LayerRole>, OracleError> {
    match DeepSeekV41Config::from_json(json) {
        Ok(config) => config.layer_roles(),
        Err(error) => Err(error),
    }
}

#[test]
fn released_layers_get_their_sources() {
    let roles = match roles(&released_config()) {
        Ok(roles) => roles,
        Err(error) => panic!("{error}"),
    };
    assert_eq!(roles.len(), 40);
    for (layer, role) in roles.into_iter().enumerate() {
        let (ratio, kv_source, selection_source) = match layer {
            0 | 1 => {
                assert_eq!(role, LayerRole::WindowOnly);
                continue;
            }
            2..=19 => (2, 2 + (layer - 2) / 6 * 6, 2 + (layer - 2) / 6 * 6),
            _ => (1, 20, layer / 4 * 4),
        };
        let selection = match layer {
            _ if layer != selection_source => SelectionRole::Shared(selection_source),
            20 => SelectionRole::Own(CandidateRole::Produce),
            2 | 8 | 14 => SelectionRole::Own(CandidateRole::None),
            _ => SelectionRole::Own(CandidateRole::Restrict),
        };
        let expected = LayerRole::Compressed {
            ratio,
            kv_source,
            selection,
        };
        assert_eq!(role, expected, "layer {layer}");
    }
}

#[test]
fn contradictory_sources_are_refused() {
    for (field, value) in [
        ("kv_source_layers", serde_json::json!([8, 14, 20])),
        ("kv_source_layers", serde_json::json!([2, 8, 14, 21])),
        ("kv_source_layers", serde_json::json!([1, 2, 8, 14, 20])),
        ("index_source_layers", serde_json::json!([2, 8, 14, 24])),
        ("candidate_source_layer", serde_json::json!(21)),
        ("candidate_source_layer", serde_json::json!(14)),
        ("compress_ratios", serde_json::json!([0, 0, 2])),
        ("dim", serde_json::json!(5000)),
        ("score_func", serde_json::json!("softmax")),
    ] {
        let mut json = released_config();
        json[field] = value;
        assert!(
            matches!(roles(&json), Err(OracleError::InvalidConfig { .. })),
            "{field}"
        );
    }
}

#[test]
fn yarn_keeps_fast_pairs_and_slows_the_others() {
    let plain = Rotary::new(64, 160_000.0, None);
    let yarn = YarnParams {
        original_seq_len: 65_536,
        factor: 16.0,
        beta_fast: 32.0,
        beta_slow: 1.0,
    };
    let scaled = Rotary::new(64, 160_000.0, Some(yarn));
    // The ramp runs from floor(64 ln(65536 / 64 pi) / (2 ln 160000)) = 15 to
    // ceil(64 ln(65536 / 2 pi) / (2 ln 160000)) = 25.
    for (pair, (a, b)) in plain
        .frequencies()
        .iter()
        .zip(scaled.frequencies())
        .enumerate()
    {
        let kept = 1.0 - ((pair as f32 - 15.0) / 10.0).clamp(0.0, 1.0);
        let expected = a / 16.0 * (1.0 - kept) + a * kept;
        assert!(
            (b - expected).abs() <= 1e-6 * a,
            "pair {pair}: {b} {expected}"
        );
    }
    assert_eq!(plain.frequencies()[0], 1.0);
}
