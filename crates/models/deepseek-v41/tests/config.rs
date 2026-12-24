use atlas_model_api::ModelError;
use atlas_model_deepseek_v41::DeepSeekV41Config;
use atlas_testkit::{deepseek_v41_fixture::official_config as official, ok};
use serde_json::{Value, json};

fn with(pointer: &str, value: Value) -> Value {
    let mut config = official();
    match config.pointer_mut(pointer) {
        Some(slot) => *slot = value,
        None => panic!("{pointer} is not in the config"),
    }
    config
}

fn rejection(config: Value) -> ModelError {
    let parsed: DeepSeekV41Config = ok(serde_json::from_value(config));
    match parsed.validate() {
        Ok(()) => panic!("the config was accepted"),
        Err(error) => error,
    }
}

/// The field an error names, whatever its kind.
fn field_of(error: &ModelError) -> &'static str {
    match error {
        ModelError::UnsupportedConfigValue { field, .. }
        | ModelError::InvalidConfigValue { field, .. }
        | ModelError::InvalidZero { field }
        | ModelError::InvalidDimensionDivisibility { field, .. } => field,
        ModelError::InvalidTopK { .. } => "num_experts_per_tok",
        ModelError::InvalidCompressionRatioCount { .. } => "compress_ratios",
        ModelError::EngramTableRows { .. } => "engram_num_embeddings",
        other => panic!("unexpected error {other:?}"),
    }
}

#[test]
fn the_official_config_is_accepted() {
    let config: DeepSeekV41Config = ok(serde_json::from_value(official()));
    ok(config.validate());
    assert_eq!(config.layers(), 40);
    assert_eq!(config.max_context(), 1_048_576);
}

#[test]
fn every_unsupported_fixed_value_is_refused() {
    for (pointer, value, field) in [
        ("/architectures", json!(["Other"]), "architectures"),
        ("/model_type", json!("deepseek_v4"), "model_type"),
        ("/dtype", json!("float16"), "dtype"),
        (
            "/quantization_config/quant_method",
            json!("int8"),
            "quant_method",
        ),
        (
            "/quantization_config/activation_scheme",
            json!("static"),
            "activation_scheme",
        ),
        (
            "/quantization_config/weight_block_size",
            json!([128, 128]),
            "weight_block_size",
        ),
        (
            "/quantization_config/scale_fmt",
            json!("float"),
            "scale_fmt",
        ),
        (
            "/quantization_config/expert_dtype",
            json!("fp8"),
            "expert_dtype",
        ),
        (
            "/text_config/model_type",
            json!("other"),
            "text_config.model_type",
        ),
        (
            "/text_config/num_key_value_heads",
            json!(2),
            "num_key_value_heads",
        ),
        ("/text_config/hidden_act", json!("gelu"), "hidden_act"),
        ("/text_config/attention_bias", json!(true), "attention_bias"),
        (
            "/text_config/tie_word_embeddings",
            json!(true),
            "tie_word_embeddings",
        ),
        (
            "/text_config/rope_scaling/rope_type",
            json!("linear"),
            "rope_type",
        ),
        (
            "/text_config/n_shared_experts",
            json!(2),
            "n_shared_experts",
        ),
        (
            "/text_config/scoring_func",
            json!("softmax"),
            "scoring_func",
        ),
        ("/text_config/topk_method", json!("greedy"), "topk_method"),
        (
            "/text_config/norm_topk_prob",
            json!(false),
            "norm_topk_prob",
        ),
    ] {
        let error = rejection(with(pointer, value));
        assert!(
            matches!(error, ModelError::UnsupportedConfigValue { .. }),
            "{pointer}: {error:?}"
        );
        assert_eq!(field_of(&error), field, "{pointer}");
    }
}

#[test]
fn every_zero_dimension_is_refused() {
    for field in [
        "vocab_size",
        "hidden_size",
        "moe_intermediate_size",
        "num_hidden_layers",
        "num_attention_heads",
        "head_dim",
        "qk_rope_head_dim",
        "q_lora_rank",
        "o_lora_rank",
        "o_groups",
        "max_position_embeddings",
        "n_routed_experts",
        "num_experts_per_tok",
        "sliding_window",
        "index_n_heads",
        "index_head_dim",
        "index_topk",
        "candidate_topk_blocks",
        "candidate_block_size",
        "hc_sinkhorn_iters",
        "engram_n_heads",
        "engram_head_dim",
        "engram_vocab_size",
        "engram_compressed_vocab_size",
    ] {
        let error = rejection(with(&format!("/text_config/{field}"), json!(0)));
        assert!(
            matches!(error, ModelError::InvalidZero { field: found } if found == field),
            "{field}: {error:?}"
        );
    }
}

#[test]
fn every_inconsistent_text_value_is_refused() {
    let ratios = |edit: &dyn Fn(&mut Vec<Value>)| {
        let mut config = official();
        match config.pointer_mut("/text_config/compress_ratios") {
            Some(Value::Array(ratios)) => edit(ratios),
            _ => panic!("compress_ratios is not a list"),
        }
        config["text_config"]["compress_ratios"].clone()
    };
    for (field, value) in [
        ("num_experts_per_tok", json!(385)),
        ("hidden_size", json!(5136)),
        ("moe_intermediate_size", json!(2320)),
        ("head_dim", json!(528)),
        ("q_lora_rank", json!(1296)),
        ("o_lora_rank", json!(1040)),
        ("index_head_dim", json!(144)),
        ("engram_head_dim", json!(240)),
        ("num_attention_heads", json!(60)),
        ("qk_rope_head_dim", json!(63)),
        ("qk_rope_head_dim", json!(512)),
        ("qk_rope_head_dim", json!(130)),
        ("hc_mult", json!(1)),
        ("swiglu_limit", json!(0.0)),
        ("rms_norm_eps", json!(0.0)),
        ("routed_scaling_factor", json!(-1.0)),
        ("hc_eps", json!(0.0)),
        ("rope_theta", json!(1.0)),
        ("compress_rope_theta", json!(0.5)),
        // One ratio per trunk and draft layer, from the supported set.
        ("compress_ratios", ratios(&|list| list.truncate(42))),
        ("compress_ratios", ratios(&|list| list[42] = json!(1))),
        ("compress_ratios", ratios(&|list| list[5] = json!(4))),
        // Sources: ascending, existing, compressing, with their readers' ratio.
        ("kv_source_layer_ids", json!([2, 14, 8, 20])),
        ("kv_source_layer_ids", json!([2, 8, 14, 20, 40])),
        ("kv_source_layer_ids", json!([1, 2, 8, 14, 20])),
        ("kv_source_layer_ids", json!([8, 14, 20])),
        ("kv_source_layer_ids", json!([2, 8, 14])),
        ("index_source_layer_ids", json!([2, 8, 14, 24, 28, 32, 36])),
        ("index_source_layer_ids", json!([2, 2, 8, 14, 20])),
        ("index_source_layer_ids", json!([0, 2, 8, 14, 20])),
        // Candidates: a selecting layer whose rows every later one shares.
        ("candidate_source_layer_id", json!(-1)),
        ("candidate_source_layer_id", json!(21)),
        ("candidate_source_layer_id", json!(8)),
        ("engram_layer_ids", json!([14, 1])),
        ("engram_layer_ids", json!([1, 40])),
        ("engram_num_embeddings", json!([384_006_168])),
        ("engram_num_embeddings", json!([384_006_168, 384_016_681])),
        ("engram_num_embeddings", json!([384_006_169, 384_016_682])),
        ("engram_max_ngram_size", json!(1)),
        ("engram_compressed_vocab_size", json!(129_281)),
        ("engram_pad_token_id", json!(3)),
        ("engram_pad_token_id", json!(129_280)),
    ] {
        let error = rejection(with(&format!("/text_config/{field}"), value.clone()));
        assert_eq!(field_of(&error), field, "{value}: {error:?}");
    }
    for field in [
        "factor",
        "beta_fast",
        "beta_slow",
        "original_max_position_embeddings",
    ] {
        let error = rejection(with(
            &format!("/text_config/rope_scaling/{field}"),
            json!(0),
        ));
        assert_eq!(field_of(&error), "rope_scaling", "{field}");
    }
    let error = rejection(with("/image_token_id", json!(129_280)));
    assert_eq!(field_of(&error), "image_token_id");
}

#[test]
fn unknown_and_missing_fields_are_refused() {
    for parent in [
        "",
        "/quantization_config",
        "/text_config",
        "/text_config/rope_scaling",
    ] {
        let mut config = official();
        match config.pointer_mut(parent) {
            Some(Value::Object(fields)) => fields.insert("new_setting".to_owned(), json!(1)),
            _ => panic!("{parent} is not an object"),
        };
        assert!(serde_json::from_value::<DeepSeekV41Config>(config).is_err());
    }
    let mut config = official();
    match config.pointer_mut("/text_config") {
        Some(Value::Object(fields)) => fields.remove("kv_source_layer_ids"),
        _ => panic!("text_config is not an object"),
    };
    assert!(serde_json::from_value::<DeepSeekV41Config>(config).is_err());
}
