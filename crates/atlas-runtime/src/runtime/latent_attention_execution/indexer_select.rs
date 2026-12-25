//! The host-side selection rule of an indexed layer: the rows with the highest
//! scores, highest first, ties broken by the lower row index, as the oracle's
//! `Indexer::select` does (`atlas-oracle/src/indexer.rs`).
//!
//! NaN policy: a NaN score has no order, so the selection refuses it (`None`)
//! instead of picking an arbitrary row. `+0.0` and `-0.0` are one tie, as in
//! torch; infinities order normally.

pub(super) fn select_top_k(scores: &[f32], k: usize) -> Option<Vec<u32>> {
    if scores.iter().any(|score| score.is_nan()) {
        return None;
    }
    let mut ranked: Vec<(u32, f32)> = Vec::with_capacity(scores.len());
    for (index, score) in scores.iter().enumerate() {
        match u32::try_from(index) {
            Ok(index) => ranked.push((index, *score)),
            Err(_) => return None,
        }
    }
    // No NaN is left, so `partial_cmp` is a total order and `Equal` is a real tie.
    ranked.sort_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.0.cmp(&b.0))
    });
    ranked.truncate(k.min(scores.len()));
    Some(ranked.into_iter().map(|(index, _)| index).collect())
}

/// The best `k` rows in ascending order. Outside `candidates` a row scores minus
/// infinity, so it is chosen only when fewer than `k` candidates exist; the
/// reference drops nothing but unreachable rows.
pub(super) fn select_rows(
    scores: &[f32],
    candidates: Option<&[bool]>,
    k: usize,
) -> Option<Vec<u32>> {
    let masked: Vec<f32> = match candidates {
        None => scores.to_vec(),
        Some(mask) if mask.len() == scores.len() => scores
            .iter()
            .zip(mask)
            .map(|(score, keep)| match (score.is_nan(), keep) {
                (false, false) => f32::NEG_INFINITY,
                _ => *score,
            })
            .collect(),
        Some(_) => return None,
    };
    select_top_k(&masked, k).map(|mut rows| {
        rows.sort_unstable();
        rows
    })
}

/// Which rows later layers may choose from: the best `blocks` runs of `block`
/// rows by their highest score, ties to the earlier run. The run with the
/// newest row always is among them.
pub(super) fn candidate_rows(scores: &[f32], blocks: u32, block: u32) -> Option<Vec<bool>> {
    let block = usize::try_from(block).ok().filter(|block| *block > 0)?;
    if scores.iter().any(|score| score.is_nan()) {
        return None;
    }
    let mut best: Vec<f32> = scores
        .chunks(block)
        .map(|run| run.iter().fold(f32::NEG_INFINITY, |top, x| top.max(*x)))
        .collect();
    if let Some(newest) = best.last_mut() {
        *newest = f32::INFINITY;
    }
    let kept = select_top_k(&best, usize::try_from(blocks).ok()?)?;
    let mut keep = vec![false; best.len()];
    for run in kept {
        keep[usize::try_from(run).ok()?] = true;
    }
    Some((0..scores.len()).map(|row| keep[row / block]).collect())
}

#[cfg(test)]
mod tests {
    use super::{candidate_rows, select_rows, select_top_k};

    #[test]
    fn candidates_are_whole_runs_with_the_newest_forced_in() {
        let scores = [1.0, 0.0, 5.0, 0.0, 3.0, 0.0, 0.0];
        let expected = vec![false, false, true, true, false, false, true];
        assert_eq!(candidate_rows(&scores, 2, 2), Some(expected));
        let mask = candidate_rows(&scores, 1, 2);
        assert_eq!(
            mask,
            Some(vec![false, false, false, false, false, false, true])
        );
        assert_eq!(candidate_rows(&scores, 9, 2), Some(vec![true; 7]));
        assert_eq!(
            candidate_rows(&[1.0, 1.0, 1.0], 2, 1),
            Some(vec![true, false, true])
        );
        assert_eq!(candidate_rows(&[f32::NAN], 1, 1), None);
    }

    #[test]
    fn rows_come_from_the_candidates_in_ascending_order() {
        let scores = [9.0, 1.0, 5.0, 4.0];
        assert_eq!(select_rows(&scores, None, 2), Some(vec![0, 2]));
        let mask = [false, true, true, true];
        assert_eq!(select_rows(&scores, Some(&mask), 2), Some(vec![2, 3]));
        // Too few candidates: the lowest other rows fill the selection.
        let mask = [false, false, false, true];
        assert_eq!(select_rows(&scores, Some(&mask), 3), Some(vec![0, 1, 3]));
        assert_eq!(select_rows(&scores, Some(&mask[..2]), 3), None);
        assert_eq!(select_rows(&[1.0, f32::NAN], Some(&[true, false]), 1), None);
    }

    #[test]
    fn orders_by_descending_score() {
        assert_eq!(select_top_k(&[1.0, 3.0, 2.0], 3), Some(vec![1, 2, 0]));
    }

    #[test]
    fn ties_take_the_lower_index_first() {
        assert_eq!(
            select_top_k(&[2.0, 5.0, 2.0, 5.0, 2.0], 5),
            Some(vec![1, 3, 0, 2, 4])
        );
        assert_eq!(
            select_top_k(&[2.0, 5.0, 2.0, 5.0, 2.0], 3),
            Some(vec![1, 3, 0])
        );
    }

    #[test]
    fn signed_zeros_are_one_tie() {
        assert_eq!(select_top_k(&[-0.0, 0.0, -0.0], 3), Some(vec![0, 1, 2]));
        assert_eq!(select_top_k(&[0.0, -0.0], 2), Some(vec![0, 1]));
    }

    #[test]
    fn truncates_to_k_and_to_the_row_count() {
        assert_eq!(select_top_k(&[1.0, 4.0, 3.0, 2.0], 2), Some(vec![1, 2]));
        assert_eq!(select_top_k(&[1.0, 2.0], 9), Some(vec![1, 0]));
        assert_eq!(select_top_k(&[], 4), Some(vec![]));
        assert_eq!(select_top_k(&[1.0], 0), Some(vec![]));
    }

    #[test]
    fn infinities_order_normally_and_nan_is_refused() {
        assert_eq!(
            select_top_k(&[f32::NEG_INFINITY, 1.0, f32::INFINITY], 3),
            Some(vec![2, 1, 0])
        );
        assert_eq!(select_top_k(&[1.0, f32::NAN, 2.0], 2), None);
    }

    #[test]
    fn matches_the_oracles_sort_on_crafted_scores() {
        let scores = [0.5_f32, 0.25, 0.5, -1.0, 0.25, 0.5, 2.0, 0.0, -0.0];
        let mut oracle: Vec<(usize, f32)> = scores.iter().copied().enumerate().collect();
        oracle.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.0.cmp(&b.0))
        });
        oracle.truncate(5);
        let expected: Vec<u32> = oracle.into_iter().map(|(row, _)| row as u32).collect();
        assert_eq!(select_top_k(&scores, 5), Some(expected));
    }
}
