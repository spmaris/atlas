use atlas_core::Summation;

use super::norm::rms_norm;
use super::{Matrix, Rounding, Weights, matvec, sigmoid, silu};

#[derive(Clone, Copy)]
pub(crate) struct HyperDims {
    pub streams: usize,
    pub hidden: usize,
    pub rank: usize,
    pub epsilon: f32,
}

/// Mixed hidden vector and, when an inject matrix is given, the per-stream
/// inject coefficients.
#[allow(
    clippy::too_many_arguments,
    reason = "one argument per operand of the operation"
)]
pub(crate) fn mix(
    dims: HyperDims,
    x: &[f32],
    norm: &[f32],
    down: Matrix<'_>,
    up: Matrix<'_>,
    inject: Option<Weights<'_>>,
    rounding: Rounding,
    summation: Summation,
) -> (Vec<f32>, Vec<f32>) {
    let width = dims.streams * dims.hidden;
    let hc = dims.streams as f32;
    let hn = rms_norm(x, norm, dims.hidden, dims.epsilon, rounding, summation);
    let mut bottleneck = matvec(down, 0, dims.rank, width, &hn, rounding, summation);
    for v in &mut bottleneck {
        *v = rounding.r(silu(rounding.r(*v / hc)));
    }
    let mut gate = matvec(up, 0, width, dims.rank, &bottleneck, rounding, summation);
    for v in &mut gate {
        *v = rounding.r(sigmoid(*v));
    }
    let mixed = (0..dims.hidden)
        .map(|j| {
            let mut acc = 0.0_f32;
            for s in 0..dims.streams {
                let i = s * dims.hidden + j;
                acc += rounding.r(gate[i] * hn[i]);
            }
            rounding.r(acc / hc)
        })
        .collect();
    let inject = match inject {
        Some(weights) => matvec(weights, 0, dims.streams, width, &hn, rounding, summation)
            .into_iter()
            .map(|v| rounding.r(2.0 * rounding.r(sigmoid(rounding.r(v / hc)))))
            .collect(),
        None => Vec::new(),
    };
    (mixed, inject)
}

/// `out[s][j] = r(x[s][j] + r(block[j] * inject[s]))`.
pub(crate) fn combine(
    dims: HyperDims,
    x: &[f32],
    block: &[f32],
    inject: &[f32],
    rounding: Rounding,
) -> Vec<f32> {
    let mut out = Vec::with_capacity(x.len());
    for (stream, coefficient) in x.chunks(dims.hidden).zip(inject) {
        for (value, b) in stream.iter().zip(block) {
            out.push(rounding.r(value + rounding.r(b * coefficient)));
        }
    }
    out
}
