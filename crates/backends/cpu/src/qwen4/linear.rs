use atlas_core::Summation;

use super::summation::parallel_dot_fused;
use super::{Matrix, Rounding, ordered_sum};

/// `rows` outputs of a row-major `[_, cols]` matrix starting at `row0`; every
/// output adds its column products in the `summation` order, rounded once.
/// I8 codes ignore `summation`: each output is the row scale times the
/// parallel-order sum of the code-times-input products, rounded once. Every
/// lane adds each product with one fused multiply-add.
pub(crate) fn matvec<'a>(
    weights: impl Into<Matrix<'a>>,
    row0: usize,
    rows: usize,
    cols: usize,
    x: &[f32],
    rounding: Rounding,
    summation: Summation,
) -> Vec<f32> {
    match weights.into() {
        Matrix::Float(weights) => (0..rows)
            .map(|row| {
                let base = (row0 + row) * cols;
                let terms = x
                    .iter()
                    .enumerate()
                    .take(cols)
                    .map(|(c, xc)| weights.at(base + c) * xc);
                rounding.r(ordered_sum(summation, terms))
            })
            .collect(),
        Matrix::Int8 { codes, scales } => (0..rows)
            .map(|row| {
                let n = row0 + row;
                let base = n * cols;
                let terms = x
                    .iter()
                    .enumerate()
                    .take(cols)
                    .map(|(c, xc)| (f32::from(codes[base + c] as i8), *xc));
                let scale = f32::from_le_bytes([
                    scales[n * 4],
                    scales[n * 4 + 1],
                    scales[n * 4 + 2],
                    scales[n * 4 + 3],
                ]);
                rounding.r(parallel_dot_fused(terms) * scale)
            })
            .collect(),
    }
}
