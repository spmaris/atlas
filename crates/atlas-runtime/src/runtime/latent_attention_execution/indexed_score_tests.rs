//! The indexer's score readback and selection of the indexed ratio-4 step
//! (layer 1 of the adapter tiny checkpoint) on the CPU reference, against the
//! sequence oracle's `layer_1_indexer_scores` and key selection. The attention
//! output alone cannot see a dropped query rounding or a perturbed head-weight
//! scale when the selection and the output happen to survive it; the scores
//! are compared bit for bit at every position with a visible compressed row.
use super::indexed_attention_tests::{POSITIONS, RATIO, oracle, setup, step};
use super::indexer_work::CAPTURED;
use atlas_backend_cpu::ReferenceFaultPlan;
use atlas_oracle::config::NumericsMode;

use crate::fixture::{self, ok};

fn assert_scores_and_selection_match(mode: NumericsMode) {
    let o = oracle(mode);
    let mut s = setup(mode, &o, ReferenceFaultPlan::new());
    CAPTURED.with(|captured| captured.borrow_mut().clear());
    for position in 0..POSITIONS {
        ok(step(&mut s, position));
    }
    let captured = CAPTURED.with(|captured| std::mem::take(&mut *captured.borrow_mut()));
    let mut compared = 0;
    for position in 0..POSITIONS {
        let visible = (position + 1) / RATIO as usize;
        let found: Vec<_> = captured
            .iter()
            .filter(|c| c.position == position as u64)
            .collect();
        if visible == 0 {
            assert!(found.is_empty(), "{mode:?} position {position}");
            assert!(
                o.scores[position].is_empty(),
                "{mode:?} position {position}"
            );
            continue;
        }
        assert_eq!(found.len(), 1, "{mode:?} position {position}");
        let got = found[0];
        assert_eq!(o.scores[position].len(), visible, "position {position}");
        fixture::same_bits(
            &got.scores,
            &o.scores[position],
            &format!("{mode:?} indexer scores at position {position}"),
        );
        let selected: Vec<usize> = got.selected.iter().map(|row| *row as usize).collect();
        assert_eq!(
            selected, o.indices[position],
            "{mode:?} selection at position {position}"
        );
        compared += 1;
    }
    assert_eq!(compared, POSITIONS - 3, "{mode:?}");
}

#[test]
fn the_indexer_scores_and_selection_are_bit_exact_with_the_oracle_in_f32() {
    assert_scores_and_selection_match(NumericsMode::F32);
}

#[test]
fn the_indexer_scores_and_selection_are_bit_exact_with_the_oracle_under_upstream_qat() {
    assert_scores_and_selection_match(NumericsMode::UpstreamQat);
}
