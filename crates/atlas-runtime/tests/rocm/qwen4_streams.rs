//! Qwen4 sequences decoded together on ROCm equal each sequence decoded
//! alone, with bf16 and packed experts and in both summations (ignored: needs ROCm).

use atlas_backend_rocm::RocmDeviceMemory;
use atlas_core::{LinearArithmetic, Summation, TokenId, TokenPosition};
use atlas_runtime::Runtime;
use atlas_testkit::ok;
use atlas_testkit::qwen4_fixture::{tiny_config_json, write_int8_qwen4_checkpoint};

use super::qwen4_reuse::{checkpoint, runtime, runtime_with_kv};
#[path = "../runtime/qwen4_streams_cases.rs"]
pub(super) mod cases;
use cases::{
    check_joined_prompts, check_joined_refusal, check_precise_after_prompt, check_prompt_rows,
    check_stream_refusal, check_stream_reset, check_streams, check_streams_greedy,
};

/// Batches of 1, 2, 3 and 8 sequences: prompts of different lengths, one
/// past the indexer budget, one of a single token; some stop early.
const CASES: [(&[usize], &[usize]); 4] = [
    (&[5], &[6]),
    (&[3, 40], &[7, 5]),
    (&[17, 1, 9], &[2, 8, 5]),
    (&[2, 33, 11, 6, 21, 4, 14, 38], &[6, 4, 9, 1, 6, 7, 3, 8]),
];

#[test]
#[ignore = "needs ROCm"]
fn rocm_batched_sequences_equal_each_alone() {
    for (packed, summations) in [
        (false, &[Summation::Sequential][..]),
        (true, &[Summation::Sequential, Summation::Parallel][..]),
    ] {
        let directory = checkpoint(packed);
        for summation in summations {
            let mut rt = runtime(directory.path(), *summation);
            for (lengths, steps) in CASES {
                check_streams(&mut rt, lengths, steps);
            }
        }
    }
}

#[test]
#[ignore = "needs ROCm"]
fn rocm_prompts_read_in_joined_chunks_equal_each_alone() {
    for (packed, summations) in [
        (false, &[Summation::Sequential][..]),
        (true, &[Summation::Sequential, Summation::Parallel][..]),
    ] {
        let directory = checkpoint(packed);
        for summation in summations {
            let mut rt = runtime(directory.path(), *summation);
            for (lengths, steps) in CASES {
                for piece in [1, 5, 64] {
                    check_joined_prompts(&mut rt, lengths, steps, piece);
                }
            }
            check_joined_refusal(&mut rt);
        }
    }
}

#[test]
#[ignore = "needs ROCm"]
fn rocm_batched_greedy_tokens_equal_the_tokens_of_each_alone() {
    for (packed, summations) in [
        (false, &[Summation::Sequential][..]),
        (true, &[Summation::Sequential, Summation::Parallel][..]),
    ] {
        let directory = checkpoint(packed);
        for summation in summations {
            let mut rt = runtime(directory.path(), *summation);
            for (lengths, steps) in CASES {
                check_streams_greedy(&mut rt, lengths, steps);
            }
        }
    }
}

#[test]
#[ignore = "needs ROCm"]
fn rocm_prompts_read_row_by_row_in_the_batch_equal_each_alone() {
    for (packed, summations) in [
        (false, &[Summation::Sequential][..]),
        (true, &[Summation::Sequential, Summation::Parallel][..]),
    ] {
        let directory = checkpoint(packed);
        for summation in summations {
            let mut rt = runtime(directory.path(), *summation);
            for (lengths, steps) in CASES {
                check_prompt_rows(&mut rt, lengths, steps);
            }
            let (silent, lone) = check_prompt_rows(&mut rt, &[2, 9, 20], &[3, 4, 2]);
            assert!(silent && lone, "silent {silent}, lone {lone}");
        }
    }
}

#[test]
#[ignore = "needs ROCm"]
fn rocm_more_sequences_than_the_kv_store_holds_are_refused_with_the_count_that_fits() {
    let directory = checkpoint(false);
    check_stream_refusal(&mut runtime(directory.path(), Summation::Sequential));
}

#[test]
#[ignore = "needs ROCm"]
fn rocm_a_reset_sequence_decodes_a_new_prompt_as_a_fresh_one() {
    for packed in [false, true] {
        let directory = checkpoint(packed);
        check_stream_reset(&mut runtime(directory.path(), Summation::Sequential));
    }
}

/// Int8 dense weights in shapes the fast kernel serves: columns a multiple of
/// 64 and rows of 16.
fn fast_checkpoint() -> tempfile::TempDir {
    let directory = ok(tempfile::tempdir());
    let mut json = tiny_config_json();
    json["text_config"]["hidden_size"] = serde_json::json!(64);
    json["text_config"]["moe_intermediate_size"] = serde_json::json!(16);
    json["text_config"]["shared_expert_intermediate_size"] = serde_json::json!(16);
    ok(write_int8_qwen4_checkpoint(directory.path(), &json, &[]));
    directory
}

/// The logits of the token that follows a 20-row prompt chunk.
fn after_chunk(rt: &mut Runtime<RocmDeviceMemory>) -> Vec<u32> {
    let tokens: Vec<TokenId> = (0..20).map(|n| TokenId::new(n % 15)).collect();
    let mut state = ok(rt.new_qwen4_state(cases::ROWS));
    ok(rt.run_qwen4_prompt_chunk(&tokens, TokenPosition::new(0), &mut state));
    let next = TokenPosition::new(state.position());
    let logits = ok(rt.run_qwen4_token(TokenId::new(1), next, &mut state));
    ok(rt.release_qwen4_state(state));
    logits.iter().map(|value| value.to_bits()).collect()
}

/// Fast arithmetic is for prompt reads only: a decode step of 17 or more
/// sequences gives the bits of each alone.
#[test]
#[ignore = "needs ROCm"]
fn rocm_fast_arithmetic_batches_of_17_or_more_decode_as_each_alone() {
    let directory = fast_checkpoint();
    let mut rt = runtime(directory.path(), Summation::Sequential);
    let precise = after_chunk(&mut rt);
    rt.set_linear_arithmetic(LinearArithmetic::Fast);
    assert_ne!(after_chunk(&mut rt), precise, "the fast kernel did not run");
    // 20 sequences, so that 17 or more still run after the first ones stop.
    let lengths: Vec<usize> = (0..20).map(|n| 1 + n * 7 % 23).collect();
    let steps: Vec<usize> = (0..20).map(|n| if n < 3 { 2 } else { 6 }).collect();
    check_streams(&mut rt, &lengths, &steps);
    check_streams_greedy(&mut rt, &lengths, &steps);
}

#[test]
#[ignore = "needs ROCm"]
fn rocm_fast_arithmetic_leaves_the_backend_precise_after_a_prompt() {
    let directory = fast_checkpoint();
    check_precise_after_prompt(&mut runtime(directory.path(), Summation::Sequential));
}

/// Prompt reads use the fast attention at every size, a single token and rows
/// past the indexer budget included; no decode step does, whatever its shape.
#[test]
#[ignore = "needs ROCm"]
fn rocm_fast_attention_reads_prompts_and_never_decodes() {
    let directory = ok(tempfile::tempdir());
    let mut json = tiny_config_json();
    // The head dimension the fast attention serves.
    json["text_config"]["head_dim"] = serde_json::json!(256);
    // Keeps the fixture's rotary width of 4, which its indexer heads of 8 hold.
    json["text_config"]["rope_parameters"]["partial_rotary_factor"] =
        serde_json::json!(4.0 / 256.0);
    ok(write_int8_qwen4_checkpoint(directory.path(), &json, &[]));
    // Two streams of these wide heads need more than the 1 MiB of `runtime`.
    let mut rt = runtime_with_kv(directory.path(), Summation::Sequential, 1 << 22);
    rt.set_linear_arithmetic(LinearArithmetic::Fast);
    let calls = |rt: &Runtime<RocmDeviceMemory>| rt.device_memory().fast_attention_engaged();

    let token = TokenId::new(1);
    let mut state = ok(rt.new_qwen4_state(cases::ROWS));
    for rows in [1, 2, 20, 1] {
        let before = calls(&rt);
        let start = TokenPosition::new(state.position());
        ok(rt.run_qwen4_prompt_chunk(&vec![token; rows], start, &mut state));
        assert!(calls(&rt) > before, "a prompt read of {rows} rows");
    }
    let mut streams = ok(rt.new_qwen4_streams(2, cases::ROWS));
    for (slot, rows) in [(0, 5), (1, 20)] {
        let before = calls(&rt);
        ok(rt.read_qwen4_stream_prompt(&mut streams, slot, &vec![token; rows]));
        assert!(calls(&rt) > before, "a stream prompt of {rows} rows");
    }

    let before = calls(&rt);
    let next = TokenPosition::new(state.position());
    ok(rt.run_qwen4_token(token, next, &mut state));
    ok(rt.run_qwen4_greedy_rows_kept(&[token; 3], &mut state));
    ok(rt.run_qwen4_streams_step(&mut streams, &[(1, token)]));
    ok(rt.run_qwen4_streams_step(&mut streams, &[(0, token), (1, token)]));
    ok(rt.run_qwen4_streams_greedy(&mut streams, &[(0, token), (1, token)]));
    ok(rt.run_qwen4_stream_greedy_rows(&mut streams, 1, &[token; 2]));
    assert_eq!(calls(&rt), before, "a decode step used the fast attention");
    ok(rt.release_qwen4_streams(streams));
    ok(rt.release_qwen4_state(state));
}
