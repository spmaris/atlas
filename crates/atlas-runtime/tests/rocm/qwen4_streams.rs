//! Qwen4 sequences decoded together on ROCm equal each sequence decoded
//! alone, with bf16 and packed experts and in both summations (ignored: needs ROCm).

use atlas_core::Summation;

use super::qwen4_reuse::{checkpoint, runtime};
#[path = "../runtime/qwen4_streams_cases.rs"]
pub(super) mod cases;
use cases::{
    check_prompt_rows, check_stream_refusal, check_stream_reset, check_streams,
    check_streams_greedy,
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
