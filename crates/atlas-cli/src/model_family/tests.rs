use std::{fs, path::PathBuf};

use atlas_testkit::ok as require_ok;
use atlas_tokenizer::{ChatFormat, ThinkingMode};
use serde::Deserialize;

use super::ModelFamily;
use crate::{
    chat::{capacity, conversation::Conversation},
    error::CliError,
};

fn root_with(config: &str) -> tempfile::TempDir {
    let directory = require_ok(tempfile::tempdir());
    require_ok(fs::write(directory.path().join("config.json"), config));
    directory
}

const TINY_QWEN4_CONFIG: &str = r#"{
    "model_type": "qwen4_moe",
    "text_config": {
        "hidden_size": 8, "num_hidden_layers": 4,
        "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
        "vocab_size": 16, "eos_token_id": 15, "pad_token_id": null, "rms_norm_eps": 1e-6,
        "dtype": "bfloat16", "hidden_act": "silu", "output_gate_type": "sigmoid",
        "tie_word_embeddings": false, "attention_bias": false,
        "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 8,
        "rope_parameters": {"rope_theta": 10000, "partial_rotary_factor": 0.5, "rope_type": "default"},
        "indexer_n_heads": 2, "indexer_kv_heads": 1, "indexer_head_dim": 8,
        "indexer_budget": 2048, "indexer_compress_ratio": 4,
        "linear_conv_kernel_dim": 4, "linear_key_head_dim": 4, "linear_num_key_heads": 2,
        "linear_value_head_dim": 4, "linear_num_value_heads": 4,
        "num_experts": 4, "num_experts_per_tok": 2, "moe_intermediate_size": 4,
        "shared_expert_intermediate_size": 4, "norm_topk_prob": true,
        "hc_count": 2, "hc_lowrank": 3, "ple_layer_ids": [2], "ple_embed_dim": 8,
        "ple_conv_kernel_size": 4, "ngram_size": 3, "heads_per_ngram": 2,
        "ngram_vocab_size_base": 10, "make_ngram_vocab_size_divisible_by": 4,
        "split_ngram_parts": 2, "seed": 1234
    }
}"#;

#[test]
fn deepseek_config_is_detected() {
    let root =
        root_with(r#"{"model_type": "deepseek_v4", "architectures": ["DeepseekV4ForCausalLM"]}"#);
    assert_eq!(
        require_ok(ModelFamily::detect(root.path())),
        ModelFamily::DeepSeekV4
    );
}

#[test]
fn qwen4_config_is_detected_from_the_top_level_model_type() {
    let root = root_with(
        r#"{"model_type": "qwen4_moe", "text_config": {"model_type": "qwen4_moe_text"}}"#,
    );
    assert_eq!(
        require_ok(ModelFamily::detect(root.path())),
        ModelFamily::Qwen4
    );
}

#[test]
fn unknown_model_type_is_a_typed_error() {
    let root = root_with(r#"{"model_type": "llama"}"#);
    match ModelFamily::detect(root.path()) {
        Err(CliError::UnknownModelFamily { model_type, .. }) => {
            assert_eq!(model_type.as_deref(), Some("llama"));
        }
        other => panic!("expected UnknownModelFamily, got {other:?}"),
    }
}

#[test]
fn config_without_model_type_is_unknown() {
    let root = root_with("{}");
    assert!(matches!(
        ModelFamily::detect(root.path()),
        Err(CliError::UnknownModelFamily {
            model_type: None,
            ..
        })
    ));
}

#[test]
fn missing_config_is_a_read_error() {
    let root = require_ok(tempfile::tempdir());
    assert!(matches!(
        ModelFamily::detect(root.path()),
        Err(CliError::ConfigIo { .. })
    ));
}

#[test]
fn deepseek_description_keeps_the_original_constants() {
    let description = ModelFamily::DeepSeekV4.description();
    assert_eq!(description.name, "DeepSeek-V4-Flash");
    assert_eq!(description.tokenizer_file, "tokenizer.json");
    assert_eq!(description.chat_format, ChatFormat::DeepSeekV4);
    assert_eq!(description.thinking_mode, ThinkingMode::Chat);
    assert_eq!(description.qat_blocks, Some((128, 64)));
    assert_eq!(
        description.chat_format.stop_tokens().first(),
        Some(&atlas_tokenizer::END_OF_SENTENCE_TOKEN)
    );
    assert_eq!(
        ModelFamily::DeepSeekV4.render_options(),
        atlas_tokenizer::ChatRenderOptions::default()
    );
    let root = PathBuf::from("unused");
    assert_eq!(
        require_ok(ModelFamily::DeepSeekV4.context_rows(&root, None)),
        capacity::CONTEXT_ROWS
    );
    assert_eq!(
        require_ok(ModelFamily::DeepSeekV4.context_rows(&root, Some(9000))),
        9000
    );
}

#[test]
fn qwen4_description_values() {
    let description = ModelFamily::Qwen4.description();
    assert_eq!(description.name, "Qwen4");
    assert_eq!(
        description.tokenizer_file,
        "tokenizer-compat/tokenizer.json"
    );
    assert_eq!(description.chat_format, ChatFormat::ChatMl);
    assert_eq!(description.thinking_mode, ThinkingMode::Chat);
    assert_eq!(description.qat_blocks, None);
    assert_eq!(
        description.chat_format.stop_tokens().first(),
        Some(&atlas_tokenizer::IM_END_TOKEN)
    );
    let options = ModelFamily::Qwen4.render_options();
    assert_eq!(options.format, ChatFormat::ChatMl);
    assert_eq!(options.thinking_mode, ThinkingMode::Chat);
}

#[test]
fn qwen4_context_rows_default_and_are_bounded_by_the_config() {
    let root = root_with(TINY_QWEN4_CONFIG);
    let family = ModelFamily::Qwen4;
    assert_eq!(require_ok(family.context_rows(root.path(), None)), 4096);
    assert_eq!(
        require_ok(family.context_rows(root.path(), Some(6000))),
        6000
    );
    let limited = root_with(&TINY_QWEN4_CONFIG.replace(
        "\"indexer_budget\": 2048,",
        "\"indexer_budget\": 2048, \"max_position_embeddings\": 3000,",
    ));
    assert_eq!(require_ok(family.context_rows(limited.path(), None)), 3000);
    match family.context_rows(limited.path(), Some(3001)) {
        Err(CliError::ContextBeyondModel { requested, limit }) => {
            assert_eq!((requested, limit), (3001, 3000));
        }
        other => panic!("expected the context refusal, got {other:?}"),
    }
}

#[derive(Deserialize)]
struct CaseMessage {
    role: String,
    content: String,
    reasoning: Option<String>,
}

#[derive(Deserialize)]
struct ChatCase {
    name: String,
    messages: Vec<CaseMessage>,
    thinking_mode: String,
    drop_thinking: bool,
    expected: String,
}

#[derive(Deserialize)]
struct ChatFixture {
    cases: Vec<ChatCase>,
}

/// Conversations the CLI can build: an optional leading system message, then
/// plain user and assistant turns ending on the user, rendered in chat mode.
fn cli_reachable(case: &ChatCase) -> bool {
    case.thinking_mode == "chat"
        && case.drop_thinking
        && case.messages.last().is_some_and(|last| last.role == "user")
        && case.messages.iter().enumerate().all(|(index, message)| {
            message.reasoning.is_none()
                && match message.role.as_str() {
                    "system" => index == 0,
                    "user" | "assistant" => true,
                    _ => false,
                }
        })
}

#[test]
fn qwen4_conversation_renders_like_the_tokenizer_chatml_fixtures() {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../atlas-tokenizer/tests/tokenizer/qwen_chat_golden.json");
    let fixture: ChatFixture = require_ok(serde_json::from_slice(&require_ok(fs::read(path))));
    let mut checked = Vec::new();
    for case in fixture.cases.iter().filter(|case| cli_reachable(case)) {
        let system = match case.messages.first() {
            Some(first) if first.role == "system" => Some(first.content.as_str()),
            _ => None,
        };
        let mut conversation =
            Conversation::with_options(system, ModelFamily::Qwen4.render_options());
        for message in case.messages.iter().skip(usize::from(system.is_some())) {
            if message.role == "user" {
                conversation.push_user(&message.content);
            } else {
                conversation.push_assistant(&message.content);
            }
        }
        assert_eq!(
            require_ok(conversation.render()),
            case.expected,
            "{}",
            case.name
        );
        checked.push(case.name.as_str());
    }
    assert!(checked.len() >= 4, "too few reachable cases: {checked:?}");
}

#[test]
fn both_families_plan_capacity_and_qwen4_reserves_its_state_bytes() {
    use atlas_backend::MemoryModel;
    use atlas_runtime::generation_state_bytes;
    use atlas_testkit::deepseek_adapter_fixture::adapter_tiny;
    use atlas_testkit::qwen4_fixture::write_tiny_qwen4_checkpoint;

    use crate::chat::{
        args::ChatNumerics,
        capacity::{CONTEXT_ROWS, budget},
    };

    let tiny = adapter_tiny(0x5eed_adab);
    let index = tiny.index();
    let deepseek = budget(
        &tiny.plan(&index),
        CONTEXT_ROWS,
        1 << 40,
        1 << 40,
        MemoryModel::Split,
    );
    assert!(require_ok(deepseek).kv_cache_bytes > 0);

    let root = require_ok(tempfile::tempdir());
    require_ok(write_tiny_qwen4_checkpoint(root.path()));
    let (_, plan) = require_ok(ModelFamily::Qwen4.load_plan(root.path(), ChatNumerics::F32));
    let planned = require_ok(budget(
        &plan,
        CONTEXT_ROWS,
        1 << 40,
        1 << 40,
        MemoryModel::Split,
    ));
    let state = require_ok(generation_state_bytes(&plan, CONTEXT_ROWS));
    assert!(state > 0);
    assert_eq!(planned.kv_cache_bytes, state);
}

#[test]
fn deepseek_v41_description_values() {
    let root = root_with(
        r#"{"model_type": "deepseek_v41", "text_config": {"model_type": "deepseek_v41_text"}}"#,
    );
    let family = require_ok(ModelFamily::detect(root.path()));
    assert_eq!(family, ModelFamily::DeepSeekV41);
    let description = family.description();
    assert_eq!(description.name, "DeepSeek-V4.1-Flash");
    assert_eq!(description.tokenizer_file, "tokenizer.json");
    assert_eq!(description.chat_format, ChatFormat::DeepSeekV41);
    assert_eq!(description.thinking_mode, ThinkingMode::Chat);
    assert_eq!(
        description.chat_format.stop_tokens().first(),
        Some(&atlas_tokenizer::END_OF_SENTENCE_TOKEN)
    );
}

/// The released config and tensor headers, with holes for the weights.
#[test]
fn the_released_deepseek_v41_is_planned_and_budgeted_without_its_tables() {
    use atlas_backend::MemoryModel;
    use atlas_core::{KvQuantizationSpan, QuantizedInputPolicy};
    use atlas_runtime::{generation_state_bytes, host_staging_bytes, routed_weight_bytes};
    use atlas_testkit::deepseek_v41_fixture::Layout;

    use crate::chat::{args::ChatNumerics, capacity::budget};

    let layout = Layout::official();
    let checkpoint = layout.write(&layout.excluded_shards());
    let root = checkpoint.root();
    let family = require_ok(ModelFamily::detect(root));
    assert_eq!(require_ok(family.context_rows(root, None)), 4096);
    assert_eq!(
        require_ok(family.context_rows(root, Some(1 << 20))),
        1 << 20
    );
    assert!(matches!(
        family.context_rows(root, Some((1 << 20) + 1)),
        Err(CliError::ContextBeyondModel {
            limit: 1_048_576,
            ..
        })
    ));

    let (_, plan) = require_ok(family.load_plan(root, ChatNumerics::Qat));
    let QuantizedInputPolicy::DynamicBlockFp8Ue8m0(policy) = plan.quantized_input_policy() else {
        panic!("the quantisers are off");
    };
    assert_eq!(policy.activation_block(), 32);
    assert_eq!(policy.kv_span(), KvQuantizationSpan::WholeRow);
    let (_, plain) = require_ok(family.load_plan(root, ChatNumerics::F32));
    assert_eq!(
        plain.quantized_input_policy(),
        QuantizedInputPolicy::NoneF32
    );

    // 40 layers of 384 experts: 3 x 2304 x 5120 codes of 4 bits, and a scale
    // byte per row and 32 columns.
    let expert = 3 * (2304 * 5120 / 2) + (2 * 2304 * 160 + 5120 * 72);
    assert_eq!(expert, 18_800_640);
    assert_eq!(require_ok(routed_weight_bytes(&plan)), 40 * 384 * expert);
    let state = |rows| require_ok(generation_state_bytes(&plan, rows));
    assert_eq!(state(8192) - state(4096), 4096 * 100_608);

    let tables: u64 = [384_006_168_u64, 384_016_682]
        .map(|rows| rows * 264)
        .iter()
        .sum();
    let staging = require_ok(host_staging_bytes(&plan));
    assert!(staging < 4 << 30, "{staging}");
    assert!(tables > 200_000_000_000);
    let planned = require_ok(budget(&plan, 4096, 24 << 30, 64 << 30, MemoryModel::Split));
    // Experts are paged: the buffers beside the store come off as well as the
    // 4 GiB margin.
    let beside = (4 << 30) + atlas_runtime::PAYLOAD_BUFFER_BYTES;
    assert_eq!(planned.host_bytes, (64 << 30) - beside);
    assert_eq!(planned.kv_cache_bytes, state(4096));
    assert_eq!(
        planned.device_weight_bytes,
        (23 << 30) - planned.activation_bytes - planned.kv_cache_bytes
    );
}
