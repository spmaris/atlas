//! Shared scalar numerics: precision mode, activation functions and the
//! bf16-weight matrix with its fixed-order mat-vec product.
use crate::formats::{bf16_round, bf16_to_f32};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Precision {
    /// Round to bf16 wherever PyTorch yields a bf16 tensor.
    Bf16,
    /// No rounding of activations.
    F32,
}

impl Precision {
    /// The `.to(bf16)` point: RNE to bf16 under `Bf16`, identity under `F32`.
    pub fn r(self, x: f32) -> f32 {
        match self {
            Self::Bf16 => bf16_round(x),
            Self::F32 => x,
        }
    }

    pub fn round_all(self, xs: &mut [f32]) {
        for x in xs {
            *x = self.r(*x);
        }
    }
}

/// `exp`, `cos`, `sin`, `ln_1p` and `powf` evaluated in f64 and rounded to f32, as the ROCm kernels do.
pub fn exp(x: f32) -> f32 {
    f64::from(x).exp() as f32
}

pub fn cos(x: f32) -> f32 {
    f64::from(x).cos() as f32
}

pub fn sin(x: f32) -> f32 {
    f64::from(x).sin() as f32
}

pub fn ln_1p(x: f32) -> f32 {
    f64::from(x).ln_1p() as f32
}

pub fn powf(base: f32, exponent: f32) -> f32 {
    f64::from(base).powf(f64::from(exponent)) as f32
}

pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + exp(-x))
}

pub fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

/// `F.softplus` (beta 1, threshold 20: linear above the threshold).
pub fn softplus(x: f32) -> f32 {
    if x > 20.0 { x } else { ln_1p(exp(x)) }
}

/// Plain left-to-right f32 sum starting from 0.
pub fn sum(xs: &[f32]) -> f32 {
    let mut acc = 0.0_f32;
    for x in xs {
        acc += *x;
    }
    acc
}

/// Number of accumulator lanes of the parallel summation order (a power of two).
pub const SUMMATION_LANES: usize = 64;

/// Consecutive terms one lane adds before the next lane takes over.
pub const SUMMATION_GROUP: usize = 8;

/// Order in which a long reduction adds its terms.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum Summation {
    /// One left-to-right f32 chain starting from `0.0`.
    #[default]
    Sequential,
    /// `parallel_sum`.
    Parallel,
}

/// Parallel summation: every lane starts at `0.0`; term `k` is added to lane
/// `(k / GROUP) % LANES` in increasing `k`; the lanes are then combined by the
/// adjacent pairwise tree `((a0 + a1) + (a2 + a3)) + ...`; the result is lane 0.
pub fn parallel_sum(terms: &[f32]) -> f32 {
    let mut lanes = [0.0_f32; SUMMATION_LANES];
    for (k, t) in terms.iter().enumerate() {
        let lane = (k / SUMMATION_GROUP) % SUMMATION_LANES;
        lanes[lane] += *t;
    }
    combine_lanes(lanes)
}

/// `parallel_sum` of the products `code * x` where every lane takes each
/// product with one fused multiply-add, `lane = code.mul_add(x, lane)`: the
/// arithmetic of the int8 dense kernels, which do not round the product alone.
pub fn parallel_dot_fused(codes: &[i8], x: &[f32]) -> f32 {
    let mut lanes = [0.0_f32; SUMMATION_LANES];
    for (k, (code, xv)) in codes.iter().zip(x).enumerate() {
        let lane = &mut lanes[(k / SUMMATION_GROUP) % SUMMATION_LANES];
        *lane = f32::from(*code).mul_add(*xv, *lane);
    }
    combine_lanes(lanes)
}

fn combine_lanes(mut lanes: [f32; SUMMATION_LANES]) -> f32 {
    let mut s = 1;
    while s < SUMMATION_LANES {
        for j in (0..SUMMATION_LANES).step_by(2 * s) {
            lanes[j] += lanes[j + s];
        }
        s *= 2;
    }
    lanes[0]
}

/// Adds `terms` in the given order.
pub fn ordered_sum(terms: &[f32], order: Summation) -> f32 {
    match order {
        Summation::Sequential => sum(terms),
        Summation::Parallel => parallel_sum(terms),
    }
}

/// Left-to-right f32 dot product of two f32 slices.
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = 0.0_f32;
    for (x, y) in a.iter().zip(b) {
        acc += x * y;
    }
    acc
}

/// int8 form of a matrix: row-major codes and one f32 scale per row.
#[derive(Debug, Clone)]
struct Int8Rows {
    codes: Vec<i8>,
    scales: Vec<f32>,
}

/// Row-major `rows x cols` matrix of bf16 weights kept as raw bits, or (when
/// built by `new_int8`) of int8 codes with per-row scales and an empty `data`.
#[derive(Debug, Clone)]
pub struct Mat {
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<u16>,
    int8: Option<Int8Rows>,
}

const ROW_BLOCK: usize = 8;

impl Mat {
    pub fn new(rows: usize, cols: usize, data: Vec<u16>) -> Self {
        assert_eq!(data.len(), rows * cols, "matrix data length");
        Self {
            rows,
            cols,
            data,
            int8: None,
        }
    }

    /// int8 matrix: `codes` is `rows * cols` row-major, `scales` has one entry per row.
    pub fn new_int8(rows: usize, cols: usize, codes: Vec<i8>, scales: Vec<f32>) -> Self {
        assert_eq!(codes.len(), rows * cols, "matrix code length");
        assert_eq!(scales.len(), rows, "matrix scale length");
        Self {
            rows,
            cols,
            data: Vec::new(),
            int8: Some(Int8Rows { codes, scales }),
        }
    }

    pub fn is_int8(&self) -> bool {
        self.int8.is_some()
    }

    /// Builds a matrix from f32 values by rounding each to bf16 (RNE).
    pub fn from_f32(rows: usize, cols: usize, values: &[f32]) -> Self {
        let data = values
            .iter()
            .map(|v| crate::formats::f32_to_bf16_bits(*v))
            .collect();
        Self::new(rows, cols, data)
    }

    /// bf16 bits of row `i`; panics on an int8 matrix.
    pub fn row(&self, i: usize) -> &[u16] {
        assert!(self.int8.is_none(), "bf16 row of an int8 matrix");
        &self.data[i * self.cols..(i + 1) * self.cols]
    }

    /// Unrounded products `W[row0..row0+rows] @ x`, every output a plain
    /// left-to-right f32 chain over the columns (`Sequential`) or the
    /// `parallel_sum` of the column products (`Parallel`). An int8 matrix is
    /// always `scale * parallel_dot_fused(code, x)`, whatever `order` says.
    pub fn matvec_raw(&self, row0: usize, rows: usize, x: &[f32], order: Summation) -> Vec<f32> {
        assert_eq!(x.len(), self.cols, "mat-vec input length");
        assert!(row0 + rows <= self.rows, "mat-vec row range");
        if let Some(q) = &self.int8 {
            return (0..rows)
                .map(|r| {
                    let n = row0 + r;
                    q.scales[n]
                        * parallel_dot_fused(&q.codes[n * self.cols..(n + 1) * self.cols], x)
                })
                .collect();
        }
        if order == Summation::Parallel {
            return (0..rows)
                .map(|r| {
                    let products: Vec<f32> = self
                        .row(row0 + r)
                        .iter()
                        .zip(x)
                        .map(|(w, xv)| bf16_to_f32(*w) * xv)
                        .collect();
                    parallel_sum(&products)
                })
                .collect();
        }
        let mut out = vec![0.0_f32; rows];
        let mut r = 0;
        while r + ROW_BLOCK <= rows {
            let block: [&[u16]; ROW_BLOCK] = std::array::from_fn(|j| self.row(row0 + r + j));
            let mut acc = [0.0_f32; ROW_BLOCK];
            for (k, xv) in x.iter().enumerate() {
                for j in 0..ROW_BLOCK {
                    acc[j] += bf16_to_f32(block[j][k]) * xv;
                }
            }
            out[r..r + ROW_BLOCK].copy_from_slice(&acc);
            r += ROW_BLOCK;
        }
        while r < rows {
            let mut acc = 0.0_f32;
            for (w, xv) in self.row(row0 + r).iter().zip(x) {
                acc += bf16_to_f32(*w) * xv;
            }
            out[r] = acc;
            r += 1;
        }
        out
    }

    /// `rb(W @ x)`: the bf16 linear layer.
    pub fn linear(&self, x: &[f32], mode: Precision, order: Summation) -> Vec<f32> {
        self.linear_rows(0, self.rows, x, mode, order)
    }

    pub fn linear_rows(
        &self,
        row0: usize,
        rows: usize,
        x: &[f32],
        mode: Precision,
        order: Summation,
    ) -> Vec<f32> {
        let mut out = self.matvec_raw(row0, rows, x, order);
        mode.round_all(&mut out);
        out
    }
}
