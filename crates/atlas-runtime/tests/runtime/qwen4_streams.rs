//! Qwen4 sequences decoded together on the CPU backend equal each sequence
//! decoded alone, with bf16 and packed experts and in both summations.

use atlas_backend_cpu::ReferenceFaultPlan;
use atlas_core::Summation;
use atlas_testkit::ok;
use atlas_testkit::qwen4_fixture::tiny_config_json;

use super::qwen4_streams_cases::{
    check_joined_prompts, check_joined_refusal, check_non_finite_tokens,
    check_precise_after_prompt, check_prompt_rows, check_stream_refusal, check_stream_reset,
    check_streams, check_streams_greedy, check_wants, poison_head,
};
use super::qwen4_synthetic::{BIG, Fixture, Rt, fixture, packed_fixture, runtime};

/// Batches of 1, 2, 3 and 8 sequences: prompts of different lengths, one
/// past the indexer budget, one of a single token; some stop early.
const CASES: [(&[usize], &[usize]); 4] = [
    (&[5], &[6]),
    (&[3, 40], &[7, 5]),
    (&[17, 1, 9], &[2, 8, 5]),
    (&[2, 33, 11, 6, 21, 4, 14, 38], &[6, 4, 9, 1, 6, 7, 3, 8]),
];

fn make(f: &Fixture, summation: Summation) -> Rt {
    ok(runtime(&f.root, BIG, ReferenceFaultPlan::new())
        .0
        .with_summation(summation))
}

#[test]
fn fast_arithmetic_leaves_the_backend_precise_after_a_prompt() {
    let f = fixture(&tiny_config_json());
    check_precise_after_prompt(&mut make(&f, Summation::Sequential));
}

#[test]
fn batched_bf16_sequences_equal_each_alone() {
    let f = fixture(&tiny_config_json());
    let mut rt = make(&f, Summation::Sequential);
    for (lengths, steps) in CASES {
        check_streams(&mut rt, lengths, steps);
    }
}

#[test]
fn batched_greedy_tokens_equal_the_tokens_of_each_alone() {
    let f = fixture(&tiny_config_json());
    let mut rt = make(&f, Summation::Sequential);
    for (lengths, steps) in CASES {
        check_streams_greedy(&mut rt, lengths, steps);
    }
}

#[test]
fn a_step_returns_what_each_sequence_wants() {
    for f in [fixture(&tiny_config_json()), packed_fixture()] {
        let mut rt = make(&f, Summation::Sequential);
        for lengths in [&[5][..], &[3, 40], &[17, 1, 9, 2, 33, 5, 12, 20]] {
            check_wants(&mut rt, lengths, 7);
        }
    }
}

#[test]
fn a_non_finite_logit_is_the_error_of_the_host_pick() {
    let f = fixture(&tiny_config_json());
    poison_head(&f.root);
    check_non_finite_tokens(&mut make(&f, Summation::Sequential));
}

#[test]
fn batched_packed_sequences_equal_each_alone_in_both_summations() {
    let f = packed_fixture();
    for summation in [Summation::Sequential, Summation::Parallel] {
        let mut rt = make(&f, summation);
        for (lengths, steps) in CASES {
            check_streams(&mut rt, lengths, steps);
        }
    }
}

/// Rows of each prompt in one joined chunk: one, a few, and whole prompts.
const PIECES: [usize; 3] = [1, 5, 64];

#[test]
fn prompts_read_in_joined_chunks_equal_each_alone() {
    let f = fixture(&tiny_config_json());
    let mut rt = make(&f, Summation::Sequential);
    for (lengths, steps) in CASES {
        for piece in PIECES {
            check_joined_prompts(&mut rt, lengths, steps, piece);
        }
    }
}

#[test]
fn packed_prompts_read_in_joined_chunks_equal_each_alone_in_both_summations() {
    let f = packed_fixture();
    for summation in [Summation::Sequential, Summation::Parallel] {
        let mut rt = make(&f, summation);
        for (lengths, steps) in CASES {
            for piece in PIECES {
                check_joined_prompts(&mut rt, lengths, steps, piece);
            }
        }
    }
}

#[test]
fn joined_reads_no_chunk_can_hold_are_refused_without_moving_a_sequence() {
    let f = fixture(&tiny_config_json());
    check_joined_refusal(&mut make(&f, Summation::Sequential));
}

/// Prompts read one row per batched step, among sequences already decoding.
const PROMPT_CASES: [(&[usize], &[usize]); 4] = [
    (&[2, 9, 20], &[3, 4, 2]),
    (&[1, 5], &[4, 2]),
    (&[17, 1, 9], &[2, 8, 5]),
    (&[2, 33, 11, 6, 21, 4, 14, 38], &[6, 4, 9, 1, 6, 7, 3, 8]),
];

/// Runs every prompt case; the first must have a silent step and a lone wanting row.
fn check_prompt_cases(rt: &mut Rt) {
    for (index, (lengths, steps)) in PROMPT_CASES.into_iter().enumerate() {
        let (silent, lone) = check_prompt_rows(rt, lengths, steps);
        assert!(
            index > 0 || (silent && lone),
            "silent {silent}, lone {lone}"
        );
    }
}

#[test]
fn prompts_read_row_by_row_in_the_batch_equal_each_alone() {
    let f = fixture(&tiny_config_json());
    check_prompt_cases(&mut make(&f, Summation::Sequential));
}

#[test]
fn packed_prompts_read_row_by_row_equal_each_alone_in_both_summations() {
    let f = packed_fixture();
    for summation in [Summation::Sequential, Summation::Parallel] {
        check_prompt_cases(&mut make(&f, summation));
    }
}

#[test]
fn more_sequences_than_the_kv_store_holds_are_refused_with_the_count_that_fits() {
    let f = fixture(&tiny_config_json());
    check_stream_refusal(&mut make(&f, Summation::Sequential));
}

#[test]
fn a_reset_sequence_decodes_a_new_prompt_as_a_fresh_one() {
    let f = fixture(&tiny_config_json());
    check_stream_reset(&mut make(&f, Summation::Sequential));
}
