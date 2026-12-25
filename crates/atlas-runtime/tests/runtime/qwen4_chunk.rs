//! Qwen4 prompts walked in chunks on the CPU backend equal the same prompts
//! token by token, alone and combined with sequence reuse.

use atlas_backend_cpu::ReferenceFaultPlan;
use atlas_core::Summation;
use atlas_runtime::{LARGE_PROMPT_CHUNK_ROWS, PROMPT_CHUNK_ROWS};
use atlas_testkit::ok;
use atlas_testkit::qwen4_fixture::tiny_config_json;

use super::qwen4_reuse_cases::{CAPACITY, Next, check, check_chunk_scratch, check_chunks};
use super::qwen4_synthetic::{BIG, Fixture, Rt, fixture, packed_fixture, runtime};

const CHUNKS: [u64; 5] = [1, 2, 3, 8, 64];

fn make(f: &Fixture, summation: Summation, chunk: u64) -> impl Fn() -> Rt + '_ {
    move || {
        ok(runtime(&f.root, BIG, ReferenceFaultPlan::new())
            .0
            .with_summation(summation))
        .with_prompt_chunk(chunk)
    }
}

#[test]
fn chunked_prompts_past_the_indexer_budget_equal_token_by_token() {
    let f = fixture(&tiny_config_json());
    check_chunks(&make(&f, Summation::Sequential, 1), 40, 4, &CHUNKS);
}

#[test]
fn packed_chunked_prompts_equal_token_by_token_in_both_summations() {
    let f = packed_fixture();
    for summation in [Summation::Sequential, Summation::Parallel] {
        check_chunks(&make(&f, summation, 1), 37, 3, &CHUNKS);
    }
}

#[test]
fn chunked_prompts_with_reuse_landing_mid_chunk_equal_token_by_token() {
    let f = fixture(&tiny_config_json());
    let turns = [Next::Live(3), Next::Diverge(5), Next::Unrelated(4)];
    for chunk in [3, 8] {
        let reused = check(&make(&f, Summation::Sequential, chunk), 30, 6, &turns);
        assert_eq!(reused, [0, 35, 39, 0]);
    }
}

#[test]
fn a_chunk_s_scratch_stays_within_the_reserved_state() {
    let f = fixture(&tiny_config_json());
    for chunk in [PROMPT_CHUNK_ROWS, LARGE_PROMPT_CHUNK_ROWS] {
        let mut rt = make(&f, Summation::Sequential, chunk)();
        let ids: Vec<u64> = (0..chunk).map(|i| 1 + i % 13).collect();
        check_chunk_scratch(&mut rt, &ids, CAPACITY.max(chunk));
    }
}

#[test]
fn chunked_attention_past_the_budget_feeds_the_later_layers_as_token_by_token() {
    // Attention before the recurrent layers, so a chunk row's result reaches the state.
    let mut json = tiny_config_json();
    json["text_config"]["layer_types"] = serde_json::json!([
        "full_attention",
        "linear_attention",
        "linear_attention",
        "full_attention"
    ]);
    let f = fixture(&json);
    check_chunks(&make(&f, Summation::Sequential, 1), 40, 4, &CHUNKS);
}
