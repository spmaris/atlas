//! Drivers for the operations that run one expert over many prompt rows. The
//! CPU and the ROCm tests share them.

use super::quantization::{bytes, read, release, upload, view, view_of};
use crate::ok;
use atlas_backend::*;

pub trait ExpertRowsBackend:
    super::quantization::QuantizationBackend
    + GatedProductExecutionBackend
    + RowAccumulationExecutionBackend
{
}
impl<
    B: super::quantization::QuantizationBackend
        + GatedProductExecutionBackend
        + RowAccumulationExecutionBackend,
> ExpertRowsBackend for B
{
}

/// Pseudorandom numbers, the same in every run.
pub struct Numbers(pub u64);
impl Numbers {
    pub fn below(&mut self, limit: u32) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((self.0 >> 33) as u32) % limit
    }
    /// Between -1 and 1, with many different mantissas.
    pub fn unit(&mut self) -> f32 {
        (self.below(200_001) as f32 - 100_000.) / 100_000.
    }
}

/// `rows` input rows of different kinds: ordinary values, a wide spread inside
/// one block, only -0.0, very large, very small, and few values among -0.0.
#[must_use]
pub fn input_rows(columns: usize, rows: usize, seed: u64) -> Vec<f32> {
    let mut numbers = Numbers(seed);
    let mut values = Vec::with_capacity(columns * rows);
    for row in 0..rows {
        for _ in 0..columns {
            let v = numbers.unit();
            values.push(match row % 6 {
                1 => v * 2_f32.powi(numbers.below(40) as i32 - 20),
                2 => -0.0,
                3 => v * 1e20,
                4 => v * 1e-30,
                5 if numbers.below(10) != 0 => -0.0,
                _ => v,
            });
        }
    }
    values
}

/// A packed matrix with every code. Its scales are ordinary ones, but one output
/// row of eight has only the two smallest, whose sums stay small enough to show
/// them, another some of the largest, and a few rows the NaN code.
#[must_use]
pub fn packed_matrix(columns: usize, rows: usize, seed: u64) -> (Vec<u8>, Vec<u8>) {
    let mut numbers = Numbers(seed);
    let codes = (0..columns * rows / 2)
        .map(|_| numbers.below(256) as u8)
        .collect();
    let blocks = columns.div_ceil(32);
    let mut scales = Vec::with_capacity(rows * blocks);
    for row in 0..rows {
        for _ in 0..blocks {
            scales.push(match (row % 8, numbers.below(16)) {
                (3, small) => (small % 2) as u8,
                (5, 0) => 254,
                (7, 0) if row % 64 == 7 => 255,
                _ => 119 + numbers.below(4) as u8,
            });
        }
    }
    (codes, scales)
}

/// The operands of a product over rows on the host.
pub struct RowProduct {
    pub columns: usize,
    pub rows: usize,
    pub input_rows: usize,
    pub values: Vec<f32>,
    /// The activation block and one scale per row and block.
    pub activation: Option<(usize, Vec<f32>)>,
    pub codes: Vec<u8>,
    pub scales: Vec<u8>,
}

impl RowProduct {
    /// Quantizes `input` on `backend` in blocks of `block`, all rows at once.
    pub fn quantized<B: ExpertRowsBackend>(
        backend: &mut B,
        columns: usize,
        rows: usize,
        input_rows: usize,
        block: usize,
    ) -> Self {
        let input = self::input_rows(columns, input_rows, 11);
        let mut values = super::quantization::run_act_quant(backend, &input, block as u64);
        let scales = values.split_off(columns * input_rows);
        let (codes, weight_scales) = packed_matrix(columns, rows, 23);
        Self {
            columns,
            rows,
            input_rows,
            values,
            activation: Some((block, scales)),
            codes,
            scales: weight_scales,
        }
    }

    /// All rows of `numbers` in one call when `together`, else one call per row.
    /// Operands start `offset` bytes into their allocations.
    pub fn run<B: ExpertRowsBackend>(
        &self,
        b: &mut B,
        numbers: &[u32],
        offset: u64,
        together: bool,
    ) -> Vec<f32> {
        let shifted = |raw: Vec<u8>| [vec![0xaa; offset as usize], raw].concat();
        let (block, activation) = match &self.activation {
            Some((block, scales)) => (*block as u64, bytes(scales)),
            None => (0, vec![0; 4]),
        };
        let lengths = [
            self.values.len() * 4,
            activation.len(),
            self.codes.len(),
            self.scales.len(),
        ];
        let x = upload(b, &shifted(bytes(&self.values)));
        let a = upload(b, &shifted(activation));
        let w = upload(b, &shifted(self.codes.clone()));
        let s = upload(b, &shifted(self.scales.clone()));
        let output_bytes = numbers.len() * self.rows * 4;
        let mut y = upload(b, &vec![0xaa; offset as usize + output_bytes]);
        let product = ok(PackedF4Geometry::new(self.columns as u64, self.rows as u64));
        let geometry = ok(PackedF4RowsGeometry::new(product, self.input_rows as u64));
        let calls: Vec<&[u32]> = if together {
            vec![numbers]
        } else {
            numbers.chunks(1).collect()
        };
        let mut start = offset;
        for rows in calls {
            let length = (rows.len() * self.rows * 4) as u64;
            let input = PackedF4RowInput {
                values: view_of(&x, offset, lengths[0] as u64),
                activation: self.activation.as_ref().map(|_| ActivationScaleRows {
                    scales: view_of(&a, offset, lengths[1] as u64),
                    block,
                }),
                rows,
            };
            let weights = view_of(&w, offset, lengths[2] as u64);
            let scales = view_of(&s, offset, lengths[3] as u64);
            let output = ok(DeviceAllocationViewMut::new(&mut y, start, length));
            if together {
                ok(b.execute_packed_f4_rows_to_f32(input, weights, scales, geometry, output));
            } else {
                ok(execute_packed_f4_rows_individually(
                    b, &input, &weights, &scales, geometry, output,
                ));
            }
            start += length;
        }
        ok(b.wait());
        let result = read(b, &y).split_off(offset as usize / 4);
        release(b, vec![x, a, w, s, y]);
        result
    }
}

/// The bits, with every NaN as one value: which NaN an operation returns is not
/// the same on a CPU and a GPU.
#[must_use]
pub fn bits(values: &[f32]) -> Vec<u32> {
    let one = |v: &f32| if v.is_nan() { 0x7fc0_0000 } else { v.to_bits() };
    values.iter().map(one).collect()
}

/// `scales.len()` rows in one call, or with `together` false one call per row.
pub fn run_gated_product<B: ExpertRowsBackend>(
    b: &mut B,
    gate: &[f32],
    up: &[f32],
    limit: f32,
    scales: &[f32],
    together: bool,
) -> Vec<f32> {
    let features = (gate.len() / scales.len()) as u64;
    let g = upload(b, &bytes(gate));
    let u = upload(b, &bytes(up));
    let mut y = upload(b, &vec![0xaa; gate.len() * 4]);
    let length = y.byte_len();
    let output = ok(DeviceAllocationViewMut::new(&mut y, 0, length));
    let (gate, up) = (view(&g), view(&u));
    if together {
        ok(b.execute_gated_product_rows(gate, up, features, limit, scales, output));
    } else {
        ok(execute_gated_product_rows_individually(
            b, &gate, &up, features, limit, scales, output,
        ));
    }
    ok(b.wait());
    let result = read(b, &y);
    release(b, vec![g, u, y]);
    result
}

/// `sums` after one accumulation.
pub fn run_accumulation<B: ExpertRowsBackend>(
    b: &mut B,
    features: usize,
    contributions: &[f32],
    rows: &[RowContribution],
    sums: &[f32],
) -> Vec<f32> {
    let c = upload(b, &bytes(contributions));
    let mut y = upload(b, &bytes(sums));
    let length = y.byte_len();
    let sum_rows = (sums.len() / features) as u64;
    let geometry = ok(RowAccumulationGeometry::new(features as u64, sum_rows));
    ok(b.execute_row_accumulation(
        view(&c),
        rows,
        geometry,
        ok(DeviceAllocationViewMut::new(&mut y, 0, length)),
    ));
    ok(b.wait());
    let result = read(b, &y);
    release(b, vec![c, y]);
    result
}
