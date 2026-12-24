//! Scalar building blocks: rounding, sums, normalisation and rotary
//! positions.
use crate::config::NumericsMode;
use crate::formats::bf16_round;

/// Stores `x` the way the reference stores a BF16 tensor element.
pub fn stored(mode: NumericsMode, x: f32) -> f32 {
    match mode {
        NumericsMode::F32 => x,
        NumericsMode::UpstreamQat => bf16_round(x),
    }
}

pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut total = 0.0_f32;
    for (x, y) in a.iter().zip(b) {
        total += x * y;
    }
    total
}

/// `torch.rsqrt(x.square().mean(-1) + eps)`.
pub fn inverse_rms(x: &[f32], eps: f32) -> f32 {
    1.0 / (dot(x, x) / x.len() as f32 + eps).sqrt()
}

/// `RMSNorm.forward` (model.py:281-293): the result is stored in the input's
/// type.
pub fn rms_norm(x: &[f32], weight: &[f32], eps: f32, mode: NumericsMode) -> Vec<f32> {
    let scale = inverse_rms(x, eps);
    x.iter()
        .zip(weight)
        .map(|(value, weight)| stored(mode, weight * (value * scale)))
        .collect()
}

pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

pub fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

/// `F.softplus` with its defaults: linear above the threshold of 20.
pub fn softplus(x: f32) -> f32 {
    if x > 20.0 { x } else { x.exp().ln_1p() }
}

/// Indices of the `count` largest scores in descending order. Equal scores
/// resolve to the lower index: our choice, `torch.topk` leaves it open.
pub fn top_indices(scores: &[f32], count: usize) -> Vec<usize> {
    let mut order: Vec<usize> = (0..scores.len()).collect();
    order.sort_by(|a, b| {
        // `+ 0.0` makes the two zeros compare equal, as they do in torch.
        (scores[*b] + 0.0)
            .total_cmp(&(scores[*a] + 0.0))
            .then_with(|| a.cmp(b))
    });
    order.truncate(count);
    order
}

#[derive(Debug, Clone, Copy)]
pub struct YarnParams {
    pub original_seq_len: usize,
    pub factor: f64,
    pub beta_fast: f64,
    pub beta_slow: f64,
}

/// Rotation of the trailing `2 * frequencies.len()` values of a head.
#[derive(Debug, Clone)]
pub struct Rotary {
    frequencies: Vec<f32>,
}

impl Rotary {
    /// `precompute_freqs_cis` (model.py:368-389) without the outer product
    /// over positions. `yarn` is `None` for window-only layers.
    pub fn new(width: usize, base: f64, yarn: Option<YarnParams>) -> Self {
        let mut frequencies: Vec<f32> = (0..width / 2)
            .map(|pair| 1.0 / (base as f32).powf((2 * pair) as f32 / width as f32))
            .collect();
        if let Some(yarn) = yarn {
            let corrected = |rotations: f64| {
                let turns = yarn.original_seq_len as f64 / (rotations * 2.0 * std::f64::consts::PI);
                width as f64 * turns.ln() / (2.0 * base.ln())
            };
            let low = corrected(yarn.beta_fast).floor().max(0.0);
            let high = corrected(yarn.beta_slow).ceil().min((width - 1) as f64);
            let span = (high - low).max(1e-3) as f32;
            for (pair, frequency) in frequencies.iter_mut().enumerate() {
                let ramp = ((pair as f32 - low as f32) / span).clamp(0.0, 1.0);
                let smooth = 1.0 - ramp;
                *frequency = *frequency / yarn.factor as f32 * (1.0 - smooth) + *frequency * smooth;
            }
        }
        Self { frequencies }
    }

    pub fn frequencies(&self) -> &[f32] {
        &self.frequencies
    }

    /// `apply_rotary_emb` (model.py:392-406) on the tail of `head`, stored
    /// back in the head's own type.
    pub fn rotate(&self, head: &mut [f32], position: usize, inverse: bool, mode: NumericsMode) {
        let start = head.len() - 2 * self.frequencies.len();
        let (pairs, _) = head[start..].as_chunks_mut::<2>();
        for ([real, imaginary], frequency) in pairs.iter_mut().zip(&self.frequencies) {
            let angle = position as f32 * frequency;
            let cos = angle.cos();
            let sin = if inverse { -angle.sin() } else { angle.sin() };
            let (a, b) = (*real, *imaginary);
            *real = stored(mode, a * cos - b * sin);
            *imaginary = stored(mode, a * sin + b * cos);
        }
    }
}
