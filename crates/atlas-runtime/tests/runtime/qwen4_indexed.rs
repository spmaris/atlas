//! Qwen4 past the indexer budget on the CPU backend equals the oracle bit for bit.

use std::collections::BTreeSet;

use atlas_backend_cpu::ReferenceFaultPlan;
use atlas_core::{Summation, TokenId, TokenPosition};
use atlas_oracle::qwen4::{Precision, Qwen4Model, StageData, Summation as OracleSummation};
use atlas_runtime::select_next_token;
use atlas_testkit::ok;
use atlas_testkit::qwen4_fixture::tiny_config_json;

use super::qwen4_synthetic::{BIG, Fixture, fixture, packed_fixture, runtime};

const PROMPT: [u64; 6] = [3, 7, 1, 12, 5, 9];
const ROWS: u64 = 40;

fn runtime_run(f: &Fixture, summation: Summation) -> (Vec<u32>, Vec<Vec<f32>>) {
    let (rt, _) = runtime(&f.root, BIG, ReferenceFaultPlan::new());
    let mut rt = ok(rt.with_summation(summation));
    let mut state = ok(rt.new_qwen4_state(ROWS));
    let (mut consumed, mut all) = (Vec::new(), Vec::new());
    let mut input = TokenId::new(PROMPT[0]);
    for position in 0..ROWS {
        input = match PROMPT.get(position as usize) {
            Some(id) => TokenId::new(*id),
            None => input,
        };
        consumed.push(input.value() as u32);
        let logits = ok(rt.run_qwen4_token(input, TokenPosition::new(position), &mut state));
        input = ok(select_next_token(&logits));
        all.push(logits);
    }
    ok(rt.release_qwen4_state(state));
    (consumed, all)
}

fn equals_the_oracle(f: &Fixture, summation: Summation, order: OracleSummation) {
    let (consumed, logits) = runtime_run(f, summation);
    let oracle = ok(Qwen4Model::open_with(&f.root, Precision::Bf16, order));
    let mut state = oracle.new_state();
    let mut selections = BTreeSet::new();
    for (position, token) in consumed.iter().enumerate() {
        let out = ok(oracle.step(&mut state, *token, true));
        for (name, data) in &out.stages {
            if let (true, StageData::I32(groups)) = (name.ends_with("index_groups"), data) {
                selections.insert(groups.clone());
            }
        }
        let first = logits[position]
            .iter()
            .zip(&out.logits)
            .position(|(a, b)| a.to_bits() != b.to_bits());
        assert_eq!(first, None, "position {position}: first logit bit mismatch");
    }
    assert!(selections.len() > 1, "selections {selections:?}");
}

#[test]
fn indexed_logits_equal_the_oracle_past_the_budget() {
    let f = fixture(&tiny_config_json());
    equals_the_oracle(&f, Summation::Sequential, OracleSummation::Sequential);
}

#[test]
fn packed_indexed_logits_equal_the_oracle_past_the_budget() {
    let f = packed_fixture();
    equals_the_oracle(&f, Summation::Sequential, OracleSummation::Sequential);
}

#[test]
fn packed_parallel_indexed_logits_equal_the_oracle_past_the_budget() {
    let f = packed_fixture();
    equals_the_oracle(&f, Summation::Parallel, OracleSummation::Parallel);
}
