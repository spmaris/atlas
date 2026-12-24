//! Weight matrices in their stored formats and their products with one
//! activation vector.
use crate::config::NumericsMode;
use crate::formats::{e4m3_lut, fp4_unpack, ue8m0_decode};

use super::config::QUANT_BLOCK;
use super::math::{dot, stored};
use super::quantisers::{fp8_code_value, fp8_scale};

/// BF16 or F32 weights, row-major `[out, inp]`.
#[derive(Debug, Clone)]
pub struct DenseMatrix {
    pub inp: usize,
    pub values: Vec<f32>,
}

impl DenseMatrix {
    /// The unrounded product; the caller stores it in the type it needs.
    pub fn product(&self, x: &[f32]) -> Vec<f32> {
        self.values
            .chunks(self.inp)
            .map(|row| dot(row, x))
            .collect()
    }

    pub fn row(&self, row: usize) -> &[f32] {
        &self.values[row * self.inp..(row + 1) * self.inp]
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuantFormat {
    /// E4M3 bytes; one E8M0 scale per 32 x 32 weights.
    Fp8,
    /// Two E2M1 values per byte, low half first; one E8M0 scale per row and
    /// 32 columns.
    Fp4,
}

/// FP8 or FP4 weights with their scales, row-major `[out, inp]`.
#[derive(Debug, Clone)]
pub struct QuantMatrix {
    pub format: QuantFormat,
    pub out: usize,
    pub inp: usize,
    pub codes: Vec<u8>,
    pub scales: Vec<u8>,
}

impl QuantMatrix {
    /// Shape of the stored codes.
    pub fn code_shape(format: QuantFormat, out: usize, inp: usize) -> [usize; 2] {
        match format {
            QuantFormat::Fp8 => [out, inp],
            QuantFormat::Fp4 => [out, inp / 2],
        }
    }

    pub fn scale_shape(format: QuantFormat, out: usize, inp: usize) -> [usize; 2] {
        match format {
            QuantFormat::Fp8 => [out.div_ceil(QUANT_BLOCK), inp.div_ceil(QUANT_BLOCK)],
            QuantFormat::Fp4 => [out, inp.div_ceil(QUANT_BLOCK)],
        }
    }

    /// One row in units of its scales.
    fn row_codes(&self, row: usize) -> Vec<f32> {
        match self.format {
            QuantFormat::Fp8 => self.codes[row * self.inp..(row + 1) * self.inp]
                .iter()
                .map(|code| e4m3_lut()[usize::from(*code)])
                .collect(),
            QuantFormat::Fp4 => self.codes[row * self.inp / 2..(row + 1) * self.inp / 2]
                .iter()
                .flat_map(|byte| fp4_unpack(*byte))
                .collect(),
        }
    }

    /// The scales of one row, one per 32 columns.
    fn row_scales(&self, row: usize) -> Vec<f32> {
        let columns = self.inp.div_ceil(QUANT_BLOCK);
        let line = match self.format {
            QuantFormat::Fp8 => row / QUANT_BLOCK,
            QuantFormat::Fp4 => row,
        };
        self.scales[line * columns..(line + 1) * columns]
            .iter()
            .map(|scale| ue8m0_decode(*scale))
            .collect()
    }

    /// One row as plain numbers. Exact: a code times a power of two.
    pub fn row_values(&self, row: usize) -> Vec<f32> {
        self.row_codes(row)
            .chunks(QUANT_BLOCK)
            .zip(self.row_scales(row))
            .flat_map(|(codes, scale)| codes.iter().map(move |code| code * scale))
            .collect()
    }

    /// `linear` for quantised weights (model.py:181-207): the activation is
    /// quantised to FP8 in groups of 32, each block product is scaled by both
    /// scales, and the sum is stored in BF16. Without activation quantisation
    /// the activation scale is 1.
    pub fn product(&self, x: &[f32], mode: NumericsMode) -> Vec<f32> {
        let (values, scales): (Vec<f32>, Vec<f32>) = match mode {
            NumericsMode::F32 => (x.to_vec(), vec![1.0; x.len().div_ceil(QUANT_BLOCK)]),
            NumericsMode::UpstreamQat => {
                let scales: Vec<f32> = x.chunks(QUANT_BLOCK).map(fp8_scale).collect();
                let values = x
                    .chunks(QUANT_BLOCK)
                    .zip(&scales)
                    .flat_map(|(group, scale)| group.iter().map(|x| fp8_code_value(*x, *scale)))
                    .collect();
                (values, scales)
            }
        };
        (0..self.out)
            .map(|row| {
                let codes = self.row_codes(row);
                let mut total = 0.0_f32;
                for (((a, b), scale_a), scale_b) in values
                    .chunks(QUANT_BLOCK)
                    .zip(codes.chunks(QUANT_BLOCK))
                    .zip(&scales)
                    .zip(self.row_scales(row))
                {
                    total += dot(a, b) * scale_a * scale_b;
                }
                stored(mode, total)
            })
            .collect()
    }
}
