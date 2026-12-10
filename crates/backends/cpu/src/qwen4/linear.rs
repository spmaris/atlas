use atlas_core::Summation;

use super::{Rounding, Weights, ordered_sum};

/// `rows` outputs of a row-major `[_, cols]` matrix starting at `row0`; every
/// output adds its column products in the `summation` order, rounded once.
pub(crate) fn matvec(
    weights: Weights<'_>,
    row0: usize,
    rows: usize,
    cols: usize,
    x: &[f32],
    rounding: Rounding,
    summation: Summation,
) -> Vec<f32> {
    (0..rows)
        .map(|row| {
            let base = (row0 + row) * cols;
            let terms = x
                .iter()
                .enumerate()
                .take(cols)
                .map(|(c, xc)| weights.at(base + c) * xc);
            rounding.r(ordered_sum(summation, terms))
        })
        .collect()
}
