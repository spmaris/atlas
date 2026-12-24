//! The row selection and the candidate blocks. Equal scores resolve to the
//! lower index; that is this reference's choice, `torch.topk` leaves it open.
use atlas_oracle::deepseek_v41::indexer::{candidate_mask, select_rows};
use atlas_oracle::deepseek_v41::math::top_indices;

const NONE: f32 = f32::NEG_INFINITY;

#[test]
fn equal_scores_at_the_cut_keep_the_lower_index() {
    assert_eq!(select_rows(&[1.0, 3.0, 1.0, 1.0, 2.0], 5, 3), [0, 1, 4]);
    assert_eq!(select_rows(&[0.0; 6], 6, 2), [0, 1]);
    // The two zeros are equal.
    assert_eq!(select_rows(&[-0.0, 0.0, -1.0], 3, 1), [0]);
    assert_eq!(top_indices(&[2.0, 5.0, 5.0, 2.0], 3), [1, 2, 0]);
}

#[test]
fn rows_past_the_query_are_never_selected() {
    assert_eq!(select_rows(&[-5.0, -4.0, NONE, NONE], 2, 3), [0, 1]);
    assert!(select_rows(&[NONE, NONE], 0, 3).is_empty());
}

#[test]
fn candidates_are_the_best_blocks_and_the_newest_one() {
    // Blocks of 2 by maximum: 9, 1, 5, and the newest at -3.
    let scores = [0.0, 9.0, 1.0, 0.5, 5.0, -1.0, -3.0];
    let kept = |topk| candidate_mask(&scores, 7, topk, 2);
    assert_eq!(kept(1), [false, false, false, false, false, false, true]);
    assert_eq!(kept(2), [true, true, false, false, false, false, true]);
    assert_eq!(kept(3), [true, true, false, false, true, true, true]);
    assert_eq!(kept(9), [true; 7]);
}

#[test]
fn equal_blocks_keep_the_lower_index() {
    let scores = [1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0];
    let mask = candidate_mask(&scores, 8, 2, 2);
    assert_eq!(mask, [true, true, false, false, false, false, true, true]);
}

#[test]
fn blocks_out_of_reach_are_no_candidates() {
    // Two visible rows of eight: only the first block of 4 counts, whole.
    let scores = [1.0, 2.0, NONE, NONE, NONE, NONE, NONE, NONE];
    let mask = candidate_mask(&scores, 2, 2, 4);
    assert_eq!(mask, [true, true, true, true, false, false, false, false]);
    assert_eq!(candidate_mask(&[NONE; 3], 0, 2, 2), [false; 3]);
}
