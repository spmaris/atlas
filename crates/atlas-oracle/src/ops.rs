//! Accumulation order (f32 everywhere, never f64): every dot product sums
//! sequentially inside blocks of `DOT_BLOCK` = 128 elements and then adds the
//! block partials sequentially. This mirrors the `fp8_gemm` kernel (a 128-wide
//! K block accumulated by the matrix unit, then scaled into a second f32
//! accumulator) and is used for all other dot products so the order is one
//! documented thing. `fp4_gemm` blocks K by 32 instead (kernel.py fp4 kernel
//! `block_K = 32`).
use std::ops::Range;
use std::sync::OnceLock;

use super::config::NumericsMode;
use super::error::OracleError;
use super::formats::{self, bf16_round};

mod hc;
mod routing;

pub use hc::{HcCoeffs, HcParams, hc_head, hc_post, hc_pre, hc_split_sinkhorn};
pub use routing::{GateParams, Routed, route};

const DOT_BLOCK: usize = 128;
const ACT_BLOCK: usize = 128;
const FP4_BLOCK: usize = 32;
const FP8_BLOCK: usize = 128;

/// `.to(bf16)` under UpstreamQat, the identity under F32.
pub fn bf(mode: NumericsMode, x: f32) -> f32 {
    match mode {
        NumericsMode::F32 => x,
        NumericsMode::UpstreamQat => bf16_round(x),
    }
}

/// `torch.rsqrt` on f32. Emulation limit: CUDA `rsqrtf` may differ from
/// `1/sqrt` by an ulp or two.
pub fn rsqrt(x: f32) -> f32 {
    1.0 / x.sqrt()
}

pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

pub fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

pub fn dot_blocked(a: &[f32], b: &[f32]) -> f32 {
    let mut total = 0.0_f32;
    for (chunk_a, chunk_b) in a.chunks(DOT_BLOCK).zip(b.chunks(DOT_BLOCK)) {
        let mut partial = 0.0_f32;
        for (x, y) in chunk_a.iter().zip(chunk_b.iter()) {
            partial += x * y;
        }
        total += partial;
    }
    total
}

pub fn matvec_dense(
    x: &[f32],
    matrix: &[f32],
    rows: usize,
    cols: usize,
) -> Result<Vec<f32>, OracleError> {
    if x.len() != cols || matrix.len() != rows * cols {
        return Err(OracleError::InvalidShape {
            what: "dense matvec operands",
        });
    }
    Ok((0..rows)
        .map(|row| dot_blocked(&matrix[row * cols..(row + 1) * cols], x))
        .collect())
}

fn ue8m0_lut() -> &'static [f32; 256] {
    static LUT: OnceLock<[f32; 256]> = OnceLock::new();
    LUT.get_or_init(|| {
        let mut table = [0.0_f32; 256];
        for (code, slot) in table.iter_mut().enumerate() {
            *slot = formats::ue8m0_decode(code as u8);
        }
        table
    })
}

#[derive(Debug, Clone)]
pub enum Weight {
    /// E4M3 `[out, inp]` with UE8M0 scales `[ceil(out/128), ceil(inp/128)]`.
    Fp8 {
        out: usize,
        inp: usize,
        codes: Vec<u8>,
        scales: Vec<u8>,
    },
    /// E2M1 packed two per byte along K (`[out, inp/2]`, low nibble first) with
    /// UE8M0 scales `[out, inp/32]`.
    Fp4 {
        out: usize,
        inp: usize,
        packed: Vec<u8>,
        scales: Vec<u8>,
    },
}

impl Weight {
    pub fn out(&self) -> usize {
        match self {
            Self::Fp8 { out, .. } | Self::Fp4 { out, .. } => *out,
        }
    }

    pub fn inp(&self) -> usize {
        match self {
            Self::Fp8 { inp, .. } | Self::Fp4 { inp, .. } => *inp,
        }
    }
}

/// GEMM on already-prepared operands for the output rows in `rows`:
/// `fp8_gemm` / `fp4_gemm` accumulation. `x` holds E4M3-decoded (or raw f32)
/// activations; `x_scales` the per-128 activation block scales (`None` means
/// unquantised activations, scale 1). Returns one f32 per requested row.
pub fn gemm_rows(
    x: &[f32],
    x_scales: Option<&[f32]>,
    weight: &Weight,
    rows: Range<usize>,
) -> Result<Vec<f32>, OracleError> {
    let inp = weight.inp();
    if x.len() != inp || rows.end > weight.out() {
        return Err(OracleError::InvalidShape {
            what: "gemm activation width or row range",
        });
    }
    if let Some(scales) = x_scales
        && scales.len() != inp.div_ceil(ACT_BLOCK)
    {
        return Err(OracleError::InvalidShape {
            what: "activation scale count",
        });
    }
    let scale_lut = ue8m0_lut();
    let mut result = Vec::with_capacity(rows.len());
    match weight {
        Weight::Fp8 { codes, scales, .. } => {
            let lut = formats::e4m3_lut();
            let k_blocks = inp.div_ceil(FP8_BLOCK);
            for row in rows {
                let weights = &codes[row * inp..(row + 1) * inp];
                let mut acc = 0.0_f32;
                for kb in 0..k_blocks {
                    let low = kb * FP8_BLOCK;
                    let high = (low + FP8_BLOCK).min(inp);
                    let mut partial = 0.0_f32;
                    for k in low..high {
                        partial += x[k] * lut[usize::from(weights[k])];
                    }
                    let scale_a = x_scales.map_or(1.0, |s| s[kb]);
                    let scale_b = scale_lut[usize::from(scales[(row / FP8_BLOCK) * k_blocks + kb])];
                    // Scale_C = scale_a * scale_b, then C_accum += C_local * Scale_C.
                    acc += partial * (scale_a * scale_b);
                }
                result.push(acc);
            }
        }
        Weight::Fp4 { packed, scales, .. } => {
            let k_chunks = inp / FP4_BLOCK;
            let row_bytes = inp / 2;
            for row in rows {
                let weights = &packed[row * row_bytes..(row + 1) * row_bytes];
                let mut acc = 0.0_f32;
                for kc in 0..k_chunks {
                    let mut partial = 0.0_f32;
                    for pair in 0..FP4_BLOCK / 2 {
                        let [low, high] = formats::fp4_unpack(weights[kc * (FP4_BLOCK / 2) + pair]);
                        let k = kc * FP4_BLOCK + 2 * pair;
                        partial += x[k] * low;
                        partial += x[k + 1] * high;
                    }
                    let scale_a = x_scales.map_or(1.0, |s| s[kc * FP4_BLOCK / ACT_BLOCK]);
                    let scale_b = scale_lut[usize::from(scales[row * k_chunks + kc])];
                    // C_accum += C_local * scale_a * scale_b (left to right).
                    acc += partial * scale_a * scale_b;
                }
                result.push(acc);
            }
        }
    }
    Ok(result)
}

/// `model.py:linear` for FP8/FP4 weights. UpstreamQat first `act_quant`s the
/// input per 1x128 block and rounds the GEMM output to BF16 (the kernels
/// allocate `torch.get_default_dtype()` = bf16 outputs). F32 skips both.
pub fn linear(x: &[f32], weight: &Weight, mode: NumericsMode) -> Result<Vec<f32>, OracleError> {
    match mode {
        NumericsMode::F32 => gemm_rows(x, None, weight, 0..weight.out()),
        NumericsMode::UpstreamQat => {
            let quantised = formats::act_quant(x, ACT_BLOCK);
            let mut out = gemm_rows(
                &quantised.values,
                Some(&quantised.scales),
                weight,
                0..weight.out(),
            )?;
            for value in out.iter_mut() {
                *value = bf16_round(*value);
            }
            Ok(out)
        }
    }
}

/// `wo_a`: `einsum("bsgd,grd->bsgr", o, wo_a)` (model.py:537-541). `o` is
/// `[groups * d]`, the weight `[groups * rank, d]` (FP8 on disk, dequantised
/// to BF16 by convert.py:137-141, which is exact: FP8 value times a power of
/// two). There is NO `act_quant` on `o` in either mode. UpstreamQat rounds the
/// BF16 einsum output; the f32 accumulation order of cuBLAS BF16 bmm is not
/// reproducible (documented emulation limit).
pub fn grouped_wo_a(
    o: &[f32],
    weight: &Weight,
    groups: usize,
    rank: usize,
    mode: NumericsMode,
) -> Result<Vec<f32>, OracleError> {
    if groups == 0 || !o.len().is_multiple_of(groups) || weight.out() != groups * rank {
        return Err(OracleError::InvalidShape {
            what: "grouped wo_a operands",
        });
    }
    let group_width = o.len() / groups;
    let mut out = Vec::with_capacity(groups * rank);
    for group in 0..groups {
        let slice = &o[group * group_width..(group + 1) * group_width];
        let rows = gemm_rows(slice, None, weight, group * rank..(group + 1) * rank)?;
        out.extend(rows);
    }
    for value in out.iter_mut() {
        *value = bf(mode, *value);
    }
    Ok(out)
}

pub fn rms_norm(x: &[f32], weight: &[f32], eps: f32, mode: NumericsMode) -> Vec<f32> {
    let variance = dot_blocked(x, x) / x.len() as f32;
    let scale = rsqrt(variance + eps);
    x.iter()
        .zip(weight.iter())
        .map(|(value, w)| bf(mode, w * (value * scale)))
        .collect()
}

/// `q *= torch.rsqrt(q.square().mean(-1, keepdim=True) + eps)` on one head
/// (model.py:498). Under UpstreamQat `q` is BF16, so each torch op rounds its
/// output to BF16: square, mean (f32 accumulation, BF16 result), `+ eps`,
/// rsqrt, multiply.
pub fn head_rms_inplace(q: &mut [f32], eps: f32, mode: NumericsMode) {
    let n = q.len() as f32;
    match mode {
        NumericsMode::F32 => {
            let mean = dot_blocked(q, q) / n;
            let scale = rsqrt(mean + eps);
            for value in q.iter_mut() {
                *value *= scale;
            }
        }
        NumericsMode::UpstreamQat => {
            let squares: Vec<f32> = q.iter().map(|v| bf16_round(v * v)).collect();
            let ones = vec![1.0_f32; squares.len()];
            let mean = bf16_round(dot_blocked(&squares, &ones) / n);
            let shifted = bf16_round(mean + eps);
            let scale = bf16_round(rsqrt(shifted));
            for value in q.iter_mut() {
                *value = bf16_round(*value * scale);
            }
        }
    }
}

/// `precompute_freqs_cis` frequencies (model.py:199-229) without the
/// position outer product: one inverse frequency per rotated pair, with YaRN
/// interpolation when `original_seq_len > 0`. Computed in f32 like torch.
pub fn rope_inv_freqs(
    dim: usize,
    original_seq_len: usize,
    base: f64,
    factor: f64,
    beta_fast: f64,
    beta_slow: f64,
) -> Vec<f32> {
    let pairs = dim / 2;
    let base_f32 = base as f32;
    let mut freqs: Vec<f32> = (0..pairs)
        .map(|i| 1.0 / base_f32.powf((2 * i) as f32 / dim as f32))
        .collect();
    if original_seq_len > 0 {
        let correction_dim = |rotations: f64| {
            dim as f64 * (original_seq_len as f64 / (rotations * 2.0 * std::f64::consts::PI)).ln()
                / (2.0 * base.ln())
        };
        let low = (correction_dim(beta_fast).floor()).max(0.0);
        let high = (correction_dim(beta_slow).ceil()).min((dim - 1) as f64);
        let ramp_max = if low == high { high + 0.001 } else { high };
        for (i, freq) in freqs.iter_mut().enumerate() {
            let ramp = ((i as f32 - low as f32) / (ramp_max as f32 - low as f32)).clamp(0.0, 1.0);
            let smooth = 1.0 - ramp;
            *freq = *freq / factor as f32 * (1.0 - smooth) + *freq * smooth;
        }
    }
    freqs
}

/// `apply_rotary_emb` (model.py:232-244) on one vector of rotated dims: pairs
/// `(x[2i], x[2i+1])` form complex numbers multiplied by `cos + i sin` of
/// `position * inv_freq[i]`; `inverse` conjugates. Output is rounded to BF16
/// under UpstreamQat (`y.copy_` into a BF16 tensor).
pub fn apply_rope(
    x: &mut [f32],
    inv_freqs: &[f32],
    position: usize,
    inverse: bool,
    mode: NumericsMode,
) {
    for (pair, inv_freq) in inv_freqs.iter().enumerate() {
        let theta = position as f32 * inv_freq;
        let cos = theta.cos();
        let sin = if inverse { -theta.sin() } else { theta.sin() };
        let (a, b) = (x[2 * pair], x[2 * pair + 1]);
        x[2 * pair] = bf(mode, a * cos - b * sin);
        x[2 * pair + 1] = bf(mode, a * sin + b * cos);
    }
}

/// `sparse_attn_kernel` for one head over the gathered `keys` (K = V)
/// (kernel.py:~268-330): `s_j = (q . k_j) * scale`, softmax over the keys
/// with an extra `exp(sink - max)` term in the denominator (the sink is NOT
/// scaled), `o = sum_j p_j k_j / denominator`. With one key this is
/// `o = kv / (1 + exp(sink - s))`. The probabilities fed to the second GEMM
/// are BF16 under UpstreamQat (`acc_s_cast`); the output is BF16. Multi-key
/// summation order differs from the kernel's online blocked softmax
/// (documented; irrelevant at position 0 where there is exactly one key).
pub fn sink_attention_head(
    q: &[f32],
    keys: &[&[f32]],
    sink: f32,
    scale: f32,
    mode: NumericsMode,
) -> Vec<f32> {
    let scores: Vec<f32> = keys.iter().map(|key| dot_blocked(q, key) * scale).collect();
    let max = scores.iter().fold(f32::NEG_INFINITY, |acc, s| acc.max(*s));
    let probabilities: Vec<f32> = scores.iter().map(|s| (s - max).exp()).collect();
    let mut denominator = 0.0_f32;
    for p in &probabilities {
        denominator += p;
    }
    let dim = keys.first().map_or(0, |key| key.len());
    let mut accumulator = vec![0.0_f32; dim];
    for (p, key) in probabilities.iter().zip(keys.iter()) {
        let p = bf(mode, *p);
        for (slot, value) in accumulator.iter_mut().zip(key.iter()) {
            *slot += p * value;
        }
    }
    denominator += (sink - max).exp();
    accumulator
        .into_iter()
        .map(|value| bf(mode, value / denominator))
        .collect()
}

/// `F.softplus` with torch defaults (`beta = 1`, `threshold = 20`): inputs
/// strictly above the threshold are returned unchanged.
pub fn softplus(x: f32) -> f32 {
    if x > 20.0 { x } else { x.exp().ln_1p() }
}

pub fn sqrt_softplus(x: f32) -> f32 {
    softplus(x).sqrt()
}

/// `Expert.forward` activation core (model.py:598-603), all f32: clamp (when
/// `limit > 0`: up symmetric, gate upper-only), then `silu(gate) * up`.
pub fn swiglu(gate: f32, up: f32, limit: f32) -> f32 {
    let (gate, up) = if limit > 0.0 {
        (gate.min(limit), up.clamp(-limit, limit))
    } else {
        (gate, up)
    };
    silu(gate) * up
}

pub fn compressor_should_compress(seqlen: usize, ratio: usize) -> bool {
    seqlen >= ratio
}

/// Attention key counts at `start_pos == 0` for a sequence of `seqlen`
/// tokens (model.py:507-514, 262-276, 427).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KeyPlan {
    pub window_keys: usize,
    pub compressed_keys: usize,
}

pub fn key_plan(window: usize, ratio: usize, seqlen: usize, index_topk: usize) -> KeyPlan {
    // get_window_topk_idxs: min(seqlen, window) columns (model.py:263).
    let window_keys = seqlen.min(window);
    let compressed_keys = if ratio == 0 || !compressor_should_compress(seqlen, ratio) {
        0
    } else if ratio == 4 {
        // Indexer: topk(min(index_topk, end_pos // ratio)) (model.py:427).
        index_topk.min(seqlen / ratio)
    } else {
        // get_compress_topk_idxs: seqlen // ratio columns (model.py:273).
        seqlen / ratio
    };
    KeyPlan {
        window_keys,
        compressed_keys,
    }
}
