//! What a Qwen4 state holds is what is reserved for it, with cached rows of two
//! bytes an element.

use atlas_backend_cpu::ReferenceFaultPlan;
use atlas_runtime::{qwen4_draft_bytes, qwen4_streams_bytes_with};
use atlas_testkit::ok;
use atlas_testkit::qwen4_fixture::tiny_config_json;

use super::qwen4_draft_cases::draft_fixture;
use super::qwen4_synthetic::{BIG, Rt, fixture, runtime};

/// Bytes four more rows add to the one attention layer of the tiny model: keys
/// and values of 2 kv heads of 8 at two bytes, and one group of pooled keys 8
/// wide at two bytes with its F32 score.
const FOUR_ROWS: u64 = 4 * (2 * (2 * 8 * 2)) + 8 * 2 + 4;

/// The state's bytes for `rows`, which the reservation of one stream with no
/// prompt chunk must equal.
fn held_and_reserved(rt: &mut Rt, rows: u64) -> u64 {
    let state = ok(rt.new_qwen4_state(rows));
    let held = state.state_bytes();
    ok(rt.release_qwen4_state(state));
    held
}

#[test]
fn a_state_holds_the_reserved_bytes_and_grows_by_two_byte_rows() {
    let f = fixture(&tiny_config_json());
    let (mut rt, _) = runtime(&f.root, BIG, ReferenceFaultPlan::new());
    for rows in [4, 8, 64] {
        let held = held_and_reserved(&mut rt, rows);
        let reserved = ok(qwen4_streams_bytes_with(rt.plan(), 1, rows, 1));
        assert_eq!(held, reserved, "rows {rows}");
        let more = held_and_reserved(&mut rt, rows + 4);
        assert_eq!(more - held, FOUR_ROWS, "rows {rows}");
    }
    // Three streams of rows within the indexer budget.
    let three = |rows| ok(qwen4_streams_bytes_with(rt.plan(), 3, rows, 1));
    assert_eq!(three(8) - three(4), 3 * FOUR_ROWS);
}

#[test]
fn a_drafting_state_holds_what_the_draft_adds_to_the_reservation() {
    let f = draft_fixture(8);
    let (mut plain, _) = runtime(&f.root, BIG, ReferenceFaultPlan::new());
    let (mut drafting, _) = runtime(&f.root, BIG, ReferenceFaultPlan::new());
    ok(drafting.enable_qwen4_draft());
    let grown = |rt: &mut Rt| held_and_reserved(rt, 8) - held_and_reserved(rt, 4);
    let trunk = grown(&mut plain);
    assert_eq!(trunk, FOUR_ROWS);
    let head = grown(&mut drafting) - trunk;
    // The head has one attention layer of its own.
    assert_eq!(head, FOUR_ROWS);
    let reserved = |rows| ok(qwen4_draft_bytes(drafting.plan(), rows, 1));
    assert_eq!(reserved(8) - reserved(4), head);
}
