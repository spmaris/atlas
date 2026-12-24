//! The embedding rows of a Qwen4 prompt chunk are uploaded and converted a
//! batch at a time; the results equal those of single rows.

use atlas_backend_cpu::ReferenceFaultPlan;
use atlas_core::{Summation, TokenId, TokenPosition};
use atlas_runtime::{RuntimeError, logits_digest};
use atlas_testkit::ok;
use atlas_testkit::qwen4_fixture::tiny_config_json;

use super::qwen4_reuse_cases::check_chunks;
use super::qwen4_synthetic::{BIG, Fixture, Rt, fixture, runtime};

const ROWS: u64 = 96;

fn make(f: &Fixture, chunk: u64) -> impl Fn() -> Rt + '_ {
    move || {
        ok(runtime(&f.root, BIG, ReferenceFaultPlan::new())
            .0
            .with_summation(Summation::Sequential))
        .with_prompt_chunk(chunk)
    }
}

/// The digest of the logits after `prompt`, read in one chunk on a fresh
/// state and followed by one token.
fn after(rt: &mut Rt, prompt: &[u64]) -> u64 {
    let tokens: Vec<TokenId> = prompt.iter().map(|id| TokenId::new(*id)).collect();
    let mut state = ok(rt.new_qwen4_state(ROWS));
    ok(rt.run_qwen4_prompt_chunk(&tokens, TokenPosition::new(0), &mut state));
    let at = TokenPosition::new(tokens.len() as u64);
    let logits = ok(rt.run_qwen4_token(TokenId::new(2), at, &mut state));
    ok(rt.release_qwen4_state(state));
    logits_digest(&logits)
}

// 530 prompt rows: whole batches, a short last batch and a one-row chunk, over
// a vocabulary small enough that every batch repeats tokens.
#[test]
fn batched_embedding_rows_equal_single_rows_across_chunk_sizes() {
    let f = fixture(&tiny_config_json());
    check_chunks(&make(&f, 1), 530, 2, &[17, 64, 65, 512]);
}

#[test]
fn cached_uncached_and_repeated_rows_equal_a_fresh_runtime() {
    let f = fixture(&tiny_config_json());
    let mixed: Vec<u64> = (0..70).map(|i| [3, 3, 9, 4, 11][i % 5]).collect();
    let fresh = after(&mut make(&f, 1)(), &mixed);
    let mut rt = make(&f, 1)();
    after(&mut rt, &[3, 4]);
    assert_eq!(after(&mut rt, &mixed), fresh, "some rows cached");
    assert_eq!(after(&mut rt, &mixed), fresh, "every row cached");
}

#[test]
fn a_failed_read_in_a_later_batch_is_typed_and_advances_nothing() {
    let f = fixture(&tiny_config_json());
    // The first batch reads cached rows only; the last row's read fails.
    let mut prompt: Vec<u64> = (0..69).map(|i| 1 + i % 4).collect();
    prompt.push(9);
    let expected = after(&mut make(&f, 1)(), &prompt);
    let mut rt = make(&f, 1)();
    after(&mut rt, &[1, 2, 3, 4]);
    // Made first: a new state reads the n-gram hash tables from the checkpoint.
    let mut state = ok(rt.new_qwen4_state(ROWS));
    let shards: Vec<_> = ok(std::fs::read_dir(&f.root))
        .map(|entry| ok(entry).path())
        .filter(|path| path.extension().is_some_and(|e| e == "safetensors"))
        .map(|path| (ok(std::fs::read(&path)), path))
        .collect();
    for (_, path) in &shards {
        ok(ok(std::fs::OpenOptions::new().write(true).open(path)).set_len(0));
    }
    let tokens: Vec<TokenId> = prompt.iter().map(|id| TokenId::new(*id)).collect();
    let failed = rt.run_qwen4_prompt_chunk(&tokens, TokenPosition::new(0), &mut state);
    assert!(
        matches!(failed, Err(RuntimeError::Checkpoint { .. })),
        "{failed:?}"
    );
    assert_eq!(state.position(), 0);
    ok(rt.release_qwen4_state(state));
    for (bytes, path) in &shards {
        ok(std::fs::write(path, bytes));
    }
    assert_eq!(after(&mut rt, &prompt), expected);
}
