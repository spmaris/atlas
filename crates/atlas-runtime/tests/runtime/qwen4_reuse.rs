//! Qwen4 sequence reuse on the CPU backend: continuing the live state,
//! restoring the mark and starting from zero all equal a fresh run.

use atlas_backend_cpu::ReferenceFaultPlan;
use atlas_core::Summation;
use atlas_testkit::ok;
use atlas_testkit::qwen4_fixture::tiny_config_json;

use super::qwen4_reuse_cases::{Next, check};
use super::qwen4_synthetic::{BIG, Fixture, Rt, fixture, packed_fixture, runtime};

fn make(f: &Fixture, summation: Summation) -> impl Fn() -> Rt + '_ {
    move || {
        ok(runtime(&f.root, BIG, ReferenceFaultPlan::new())
            .0
            .with_summation(summation))
    }
}

#[test]
fn every_reuse_case_equals_a_fresh_run() {
    let f = fixture(&tiny_config_json());
    let turns = [
        Next::Live(3),
        Next::Diverge(2),
        Next::Unrelated(4),
        Next::Live(2),
        Next::Dropped(1),
    ];
    let reused = check(&make(&f, Summation::Sequential), 6, 5, &turns);
    assert_eq!(reused, [0, 10, 14, 0, 9, 0]);
}

#[test]
fn a_mark_inside_an_indexer_group_equals_a_fresh_run_past_the_budget() {
    let f = fixture(&tiny_config_json());
    let turns = [Next::Diverge(5), Next::Live(3)];
    let reused = check(&make(&f, Summation::Sequential), 30, 6, &turns);
    assert_eq!(reused, [0, 30, 41]);
}

#[test]
fn a_mark_past_the_indexer_budget_equals_a_fresh_run() {
    let f = fixture(&tiny_config_json());
    let reused = check(&make(&f, Summation::Sequential), 37, 4, &[Next::Diverge(6)]);
    assert_eq!(reused, [0, 37]);
}

#[test]
fn packed_parallel_reuse_equals_a_fresh_run() {
    let f = packed_fixture();
    let turns = [Next::Live(2), Next::Diverge(3), Next::Unrelated(2)];
    let reused = check(&make(&f, Summation::Parallel), 33, 4, &turns);
    assert_eq!(reused, [0, 36, 39, 0]);
}

#[test]
fn a_reset_over_stale_rows_past_the_indexer_budget_equals_a_fresh_run() {
    let f = fixture(&tiny_config_json());
    let reused = check(&make(&f, Summation::Sequential), 40, 4, &[Next::Stale(36)]);
    assert_eq!(reused, [0, 0]);
}
