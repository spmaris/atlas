//! Attention rows in pinned host memory on ROCm equal rows on the device, token
//! for token and logit for logit: the tiny model, and the released pack.
//! Ignored: they need the device; the real one also `ATLAS_QWEN4_Q4_ROOT`, in
//! release with --nocapture.

use atlas_backend_rocm::RocmDeviceMemory;
use atlas_core::{LinearArithmetic, Summation};
use atlas_runtime::{GenerationOutcome, Runtime, qwen4_attention_layer_count};
use atlas_testkit::ok;
use atlas_testkit::qwen4_fixture::{
    tiny_config_json, write_packed_qwen4_checkpoint, write_qwen4_checkpoint,
};

use super::qwen4_parking::cases::{assert_same, request};
use super::qwen4_parking::{ids, real_runtime};
use super::qwen4_reuse::runtime;

/// A conversation, the same one gone on with, another one that parks it, and the
/// first gone on with once more: a reused prefix and a return. Returns every
/// turn's outcome.
fn conversations(
    runtime: &mut Runtime<RocmDeviceMemory>,
    [first, more, side]: &[Vec<u64>; 3],
    new_tokens: u64,
) -> Vec<GenerationOutcome> {
    let mut turns = Vec::new();
    let mut prompt = first.clone();
    let outcome = ok(runtime.generate(request(&prompt, new_tokens)));
    prompt.extend(outcome.tokens().iter().map(|token| token.value()));
    prompt.extend_from_slice(more);
    turns.push(outcome);
    let outcome = ok(runtime.generate(request(&prompt, new_tokens)));
    assert!(outcome.reused_prompt_tokens() > 0, "no prefix reused");
    prompt.extend(outcome.tokens().iter().map(|token| token.value()));
    prompt.extend_from_slice(more);
    turns.push(outcome);
    ok(runtime.poison_spare_rows());
    turns.push(ok(runtime.generate(request(side, new_tokens))));
    assert_eq!(runtime.parked_conversation_tokens().len(), 1, "not parked");
    ok(runtime.poison_spare_rows());
    let outcome = ok(runtime.generate(request(&prompt, new_tokens)));
    assert!(outcome.reused_prompt_tokens() > 0, "not returned");
    turns.push(outcome);
    turns
}

fn assert_turns(got: &[GenerationOutcome], want: &[GenerationOutcome]) {
    assert_eq!(got.len(), want.len());
    for (got, want) in got.iter().zip(want) {
        assert_same(got, want);
        assert_eq!(got.reused_prompt_tokens(), want.reused_prompt_tokens());
    }
}

/// The tiny model with two attention layers.
fn checkpoint(packed: bool) -> tempfile::TempDir {
    let mut json = tiny_config_json();
    json["text_config"]["layer_types"] = serde_json::json!([
        "linear_attention",
        "linear_attention",
        "full_attention",
        "full_attention"
    ]);
    let directory = ok(tempfile::tempdir());
    if packed {
        json["text_config"]["hidden_size"] = serde_json::json!(32);
        json["text_config"]["moe_intermediate_size"] = serde_json::json!(16);
        json["text_config"]["shared_expert_intermediate_size"] = serde_json::json!(16);
        ok(write_packed_qwen4_checkpoint(directory.path(), &json));
    } else {
        ok(write_qwen4_checkpoint(directory.path(), &json));
    }
    directory
}

#[test]
#[ignore = "needs ROCm"]
fn rocm_rows_in_host_memory_equal_rows_on_the_device() {
    for packed in [false, true] {
        let directory = checkpoint(packed);
        for arithmetic in [LinearArithmetic::Precise, LinearArithmetic::Fast] {
            for length in [5_usize, 13, 41] {
                let turns = [
                    (0..length as u64).map(|at| (at * 5 + 3) % 15).collect(),
                    vec![2, 9],
                    vec![7, 1, 4, 12, 3],
                ];
                let run = |layers, reserved: bool| {
                    let runtime = runtime(directory.path(), Summation::Sequential)
                        .with_linear_arithmetic(arithmetic)
                        .with_sequence_reuse(128)
                        .with_conversation_parking(Some(1 << 30));
                    let mut runtime = ok(runtime.with_host_attention_layers(layers));
                    if reserved {
                        runtime = ok(runtime.reserve_host_rows(128));
                    }
                    assert_eq!(qwen4_attention_layer_count(runtime.plan()), 2);
                    conversations(&mut runtime, &turns, 6)
                };
                let device = run(0, false);
                for layers in [1, 2] {
                    for reserved in [false, true] {
                        assert_turns(&run(layers, reserved), &device);
                    }
                }
            }
        }
    }
}

/// A prompt of 3,000 tokens and 32 new ones past the indexer's budget of 2,048,
/// with 0, 1, 3 and all 10 attention layers in host memory; then the prefix
/// reused and the conversation parked and returned.
#[test]
#[ignore = "needs ROCm and ATLAS_QWEN4_Q4_ROOT; release, --nocapture"]
fn rocm_real_rows_in_host_memory_equal_rows_on_the_device() {
    const NEW_TOKENS: u64 = 32;
    let turns = [ids(3000, 0), ids(37, 11), ids(300, 7)];
    for arithmetic in [LinearArithmetic::Fast, LinearArithmetic::Precise] {
        let run = |layers| {
            let runtime =
                real_runtime(8192, 512, arithmetic).with_conversation_parking(Some(4 << 30));
            let runtime = ok(runtime.with_host_attention_layers(layers));
            let mut runtime = ok(runtime.reserve_host_rows(8192));
            conversations(&mut runtime, &turns, NEW_TOKENS)
        };
        let device = run(0);
        for layers in [1, 3, 10] {
            assert_turns(&run(layers), &device);
            println!("{arithmetic:?}, {layers} layers in host memory: equal");
        }
    }
}
