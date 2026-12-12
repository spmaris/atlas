//! Scalar numerics of the Qwen4 kernels. Every sum adds its terms plainly left
//! to right from zero with each product rounded to F32 first (or, where a
//! `Summation::Parallel` order is selected, in the fixed lane order), and
//! nothing is fused, so results match the independent oracle bit for bit.
mod attention;
mod e2m1;
mod elementwise;
mod gated_delta_net;
mod hyper;
mod indexer;
mod linear;
mod ngram;
mod norm;
mod summation;

pub(crate) use attention::{AttentionDims, attend_token};
pub(crate) use e2m1::e2m1_matvec;
pub(crate) use elementwise::{gated_add, glu, weighted_accumulate};
pub(crate) use gated_delta_net::{GdnDims, GdnParams, GdnState, gated_delta_net_token};
pub(crate) use hyper::{HyperDims, combine, mix};
pub(crate) use indexer::{IndexerDims, indexer_append, indexer_scores};
pub(crate) use linear::matvec;
pub(crate) use ngram::{NgramDims, NgramParams, ngram_embedding_token};
pub(crate) use summation::ordered_sum;

use atlas_backend::BackendError;
use atlas_core::StoredDType;

use crate::quantization::bf16_round;

/// Rounds activations to BF16 at every PyTorch bf16 tensor boundary, or not.
#[derive(Clone, Copy)]
pub(crate) struct Rounding(bool);

impl Rounding {
    pub(crate) const fn new(bf16: bool) -> Self {
        Self(bf16)
    }

    pub(crate) fn r(self, x: f32) -> f32 {
        if self.0 { bf16_round(x) } else { x }
    }
}

/// `exp`, `cos`, `sin`, `ln_1p` and `powf` evaluated in f64 and rounded to f32, as the ROCm kernels do.
pub(crate) fn exp(x: f32) -> f32 {
    f64::from(x).exp() as f32
}

pub(crate) fn cos(x: f32) -> f32 {
    f64::from(x).cos() as f32
}

pub(crate) fn sin(x: f32) -> f32 {
    f64::from(x).sin() as f32
}

pub(crate) fn ln_1p(x: f32) -> f32 {
    f64::from(x).ln_1p() as f32
}

pub(crate) fn powf(base: f32, exponent: f32) -> f32 {
    f64::from(base).powf(f64::from(exponent)) as f32
}

pub(crate) fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + exp(-x))
}

pub(crate) fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

pub(crate) fn sum(values: &[f32]) -> f32 {
    let mut acc = 0.0_f32;
    for value in values {
        acc += *value;
    }
    acc
}

/// Weight bytes of a stored F32 or BF16 tensor, decoded element by element.
#[derive(Clone, Copy)]
pub(crate) struct Weights<'a> {
    bytes: &'a [u8],
    bf16: bool,
}

impl<'a> Weights<'a> {
    pub(crate) fn new(bytes: &'a [u8], dtype: StoredDType) -> Result<Self, BackendError> {
        match dtype {
            StoredDType::F32 => Ok(Self { bytes, bf16: false }),
            StoredDType::Bf16 => Ok(Self { bytes, bf16: true }),
            _ => Err(BackendError::UnsupportedLinearDType {
                stored_dtype: dtype,
            }),
        }
    }

    pub(crate) fn at(&self, index: usize) -> f32 {
        if self.bf16 {
            let i = index * 2;
            f32::from_bits(u32::from(u16::from_le_bytes([self.bytes[i], self.bytes[i + 1]])) << 16)
        } else {
            let i = index * 4;
            f32::from_le_bytes([
                self.bytes[i],
                self.bytes[i + 1],
                self.bytes[i + 2],
                self.bytes[i + 3],
            ])
        }
    }

    pub(crate) fn len(&self) -> usize {
        self.bytes.len() / if self.bf16 { 2 } else { 4 }
    }

    pub(crate) fn to_vec(self) -> Vec<f32> {
        (0..self.len()).map(|i| self.at(i)).collect()
    }
}

/// A dense `[rows, cols]` matrix: stored floats, or I8 codes (row-major) with
/// one little-endian F32 scale per row, `w[n][k] = scales[n] * codes[n][k]`.
#[derive(Clone, Copy)]
pub(crate) enum Matrix<'a> {
    Float(Weights<'a>),
    Int8 { codes: &'a [u8], scales: &'a [u8] },
}

impl<'a> From<Weights<'a>> for Matrix<'a> {
    fn from(weights: Weights<'a>) -> Self {
        Self::Float(weights)
    }
}

impl<'a> Matrix<'a> {
    pub(crate) const fn int8(codes: &'a [u8], scales: &'a [u8]) -> Self {
        Self::Int8 { codes, scales }
    }
}

#[cfg(test)]
mod tests {
    use super::Weights;
    use atlas_backend::BackendError;
    use atlas_core::StoredDType;

    #[test]
    fn weights_accept_only_float_dtypes() {
        assert!(Weights::new(&[0; 4], StoredDType::F32).is_ok());
        assert!(Weights::new(&[0; 4], StoredDType::Bf16).is_ok());
        for dtype in [StoredDType::I8, StoredDType::U8] {
            assert!(matches!(
                Weights::new(&[0; 4], dtype),
                Err(BackendError::UnsupportedLinearDType { stored_dtype }) if stored_dtype == dtype
            ));
        }
    }
}
