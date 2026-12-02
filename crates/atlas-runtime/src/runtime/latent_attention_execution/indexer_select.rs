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

#[cfg(test)]
mod tests {
    use super::select_top_k;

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
