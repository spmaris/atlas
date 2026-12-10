//! `Summation::Parallel` through `Runtime` on the tiny synthetic checkpoints:
//! bit-equal to the oracle in the same order, and refused without the pack.

use atlas_backend_cpu::ReferenceFaultPlan;
use atlas_core::{Summation, TokenId, TokenPosition};
use atlas_oracle::qwen4::{Precision, Qwen4Model, Summation as OracleSummation};
use atlas_runtime::{ParallelSummationRequiresPack, RuntimeError, select_next_token};
use atlas_testkit::ok;
use atlas_testkit::qwen4_fixture::tiny_config_json;

use super::qwen4_synthetic::{BIG, Fixture, packed_fixture, runtime};

const PROMPT: [u64; 4] = [3, 7, 1, 12];
const ROWS: u64 = 8;

fn logits_of(f: &Fixture, summation: Summation) -> Vec<Vec<f32>> {
    let (rt, _) = runtime(&f.root, BIG, ReferenceFaultPlan::new());
    let mut rt = ok(rt.with_summation(summation));
    let mut state = ok(rt.new_qwen4_state(ROWS));
    let mut all = Vec::new();
    let mut input = TokenId::new(PROMPT[0]);
    for position in 0..ROWS - 1 {
        input = match PROMPT.get(position as usize) {
            Some(id) => TokenId::new(*id),
            None => input,
        };
        let logits = ok(rt.run_qwen4_token(input, TokenPosition::new(position), &mut state));
        input = ok(select_next_token(&logits));
        all.push((input.value(), logits));
    }
    ok(rt.release_qwen4_state(state));
    all.into_iter().map(|(_, l)| l).collect()
}

#[test]
fn packed_parallel_logits_equal_the_oracle_in_parallel_order() {
    let f = packed_fixture();
    let runtime_logits = logits_of(&f, Summation::Parallel);
    let oracle = ok(Qwen4Model::open_with(
        &f.root,
        Precision::Bf16,
        OracleSummation::Parallel,
    ));
    let mut state = oracle.new_state();
    let mut input = PROMPT[0] as u32;
    for (position, logits) in runtime_logits.iter().enumerate() {
        input = match PROMPT.get(position) {
            Some(id) => *id as u32,
            None => input,
        };
        let expected = ok(oracle.step(&mut state, input, false)).logits;
        let first = logits
            .iter()
            .zip(&expected)
            .position(|(a, b)| a.to_bits() != b.to_bits());
        assert_eq!(first, None, "position {position}: first logit bit mismatch");
        input = ok(select_next_token(logits)).value() as u32;
    }
}

#[test]
fn packed_sequential_logits_are_unchanged_by_the_option_being_off() {
    let f = packed_fixture();
    let explicit = logits_of(&f, Summation::Sequential);
    let (rt, _) = runtime(&f.root, BIG, ReferenceFaultPlan::new());
    assert_eq!(rt.summation(), Summation::Sequential);
    drop(rt);
    let oracle = ok(Qwen4Model::open(&f.root, Precision::Bf16));
    let mut state = oracle.new_state();
    let first = ok(oracle.step(&mut state, PROMPT[0] as u32, false)).logits;
    assert!(
        first
            .iter()
            .zip(&explicit[0])
            .all(|(a, b)| a.to_bits() == b.to_bits())
    );
}

#[test]
fn parallel_summation_is_refused_without_the_pack_and_sequential_is_accepted() {
    let directory = ok(tempfile::tempdir());
    ok(atlas_testkit::qwen4_fixture::write_qwen4_checkpoint(
        directory.path(),
        &tiny_config_json(),
    ));
    let (rt, _) = runtime(directory.path(), BIG, ReferenceFaultPlan::new());
    match rt.with_summation(Summation::Parallel) {
        Err(RuntimeError::ParallelSummationRequiresPack(ParallelSummationRequiresPack)) => {}
        Err(other) => panic!("unexpected error {other:?}"),
        Ok(_) => panic!("parallel summation must be refused for a non-pack plan"),
    }
    let (rt, _) = runtime(directory.path(), BIG, ReferenceFaultPlan::new());
    let rt = ok(rt.with_summation(Summation::Sequential));
    assert_eq!(rt.summation(), Summation::Sequential);
}
