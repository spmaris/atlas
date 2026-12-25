//! The number formats of DeepSeek-V4.1 on any backend against its reference:
//! FP8 weights scaled in 32x32 blocks, activations quantised in groups of 32,
//! and FP4 rows with either scale kind. Every step rounds exactly, so results
//! must be equal bit for bit.

use atlas_backend::{BlockScaledFp8Geometry, Fp4Scale};
use atlas_core::Fp8BlockEdge;
use atlas_oracle::config::NumericsMode;
use atlas_oracle::deepseek_v41::matrix::{QuantFormat, QuantMatrix};
use atlas_oracle::deepseek_v41::quantisers::{
    Fp4Scale as ReferenceScale, fake_quantise_fp4, fake_quantise_fp8,
};
use atlas_oracle::formats::e4m3_encode;

use super::quantization::*;

const GROUP: u64 = 32;

fn matrix(format: QuantFormat, out: usize, inp: usize, seed: u64) -> QuantMatrix {
    let [rows, row_bytes] = QuantMatrix::code_shape(format, out, inp);
    let codes = values(seed, rows * row_bytes, 8.0)
        .into_iter()
        .map(|value| match format {
            QuantFormat::Fp8 => e4m3_encode(value),
            QuantFormat::Fp4 => value.to_bits().to_le_bytes()[1],
        })
        .collect();
    let [scale_rows, scale_columns] = QuantMatrix::scale_shape(format, out, inp);
    let scales = values(seed + 1, scale_rows * scale_columns, 4.0)
        .into_iter()
        .map(|value| (125.0 + value) as u8)
        .collect();
    QuantMatrix {
        format,
        out,
        inp,
        codes,
        scales,
    }
}

/// `m x` as the engine computes it: with quantisers, the activation is
/// quantised first and the result rounded.
fn product<B: QuantizationBackend>(b: &mut B, m: &QuantMatrix, x: &[f32], qat: bool) -> Vec<f32> {
    let (columns, rows) = (m.inp as u64, m.out as u64);
    let quantized = qat.then(|| run_act_quant(b, x, GROUP));
    let (x, scales) = match &quantized {
        Some(row) => (&row[..m.inp], Some(&row[m.inp..])),
        None => (x, None),
    };
    let y = match m.format {
        QuantFormat::Fp8 => {
            let edge = Fp8BlockEdge::Edge32;
            let g = ok(BlockScaledFp8Geometry::with_block_edge(columns, rows, edge));
            run_fp8_blocks(b, x, scales, &m.codes, &m.scales, g)
        }
        QuantFormat::Fp4 => {
            let scales = scales.map(|scales| (scales, GROUP));
            run_f4(b, x, scales, &m.codes, &m.scales, columns, rows)
        }
    };
    if qat { run_round(b, &y) } else { y }
}

/// Shapes with partial blocks, one and several rows per launch group, exactly
/// 256 blocks per row, and more than that.
pub fn products_equal_the_reference<B: QuantizationBackend>(b: &mut B) {
    let shapes = [
        (32, 32),
        (33, 40),
        (70, 160),
        (96, 1280),
        (40, 5120),
        (3, 8192),
        (2, 8256),
    ];
    for (index, (out, inp)) in shapes.into_iter().enumerate() {
        let x = values(900 + index as u64, inp, 3.0);
        for format in [QuantFormat::Fp8, QuantFormat::Fp4] {
            let m = matrix(format, out, inp, 40 + index as u64);
            let name = format!("{format:?} {out}x{inp}");
            let plain = product(b, &m, &x, false);
            same_bits(&plain, &m.product(&x, NumericsMode::F32), &name);
            if inp.is_multiple_of(32) {
                let quantized = product(b, &m, &x, true);
                let expected = m.product(&x, NumericsMode::UpstreamQat);
                same_bits(&quantized, &expected, &format!("{name} quantized"));
                assert!(plain.iter().zip(&quantized).any(|(a, b)| a != b));
            }
        }
    }
}

/// Rows that reach the scale floors, saturation, ties and signed zeros next to
/// ordinary ones.
fn rows() -> Vec<Vec<f32>> {
    let mut rows = vec![
        vec![0.0; 64],
        vec![-0.0; 64],
        vec![1e-40; 64],
        vec![1e-9; 64],
        (0..64).map(|i| (i as f32 - 32.0) * 0.25).collect(),
        (0..64)
            .map(|i| if i % 9 == 0 { 9000.0 } else { i as f32 })
            .collect(),
        // Half of each group underflows next to the other half.
        (0..64)
            .map(|i| if i % 32 < 16 { 3000.0 } else { 0.01 })
            .collect(),
    ];
    for (seed, amplitude) in [(1, 1.0), (2, 0.01), (3, 37.0), (4, 3000.0), (5, 5e-3)] {
        rows.push(values(seed, 512, amplitude));
    }
    rows
}

pub fn fake_quantisation_equals_the_reference<B: QuantizationBackend>(b: &mut B) {
    let mut scales_differ = false;
    let mut groups_differ = false;
    for (index, row) in rows().iter().enumerate() {
        let mut expected = row.clone();
        fake_quantise_fp8(&mut expected, NumericsMode::UpstreamQat);
        let actual = run_fake_quant(b, row, GROUP);
        same_bits(&actual, &expected, &format!("fp8 row {index}"));
        groups_differ |= run_fake_quant(b, row, GROUP / 2) != actual;
        for group in [16, 32] {
            let mut results = Vec::new();
            for (scale, reference) in [
                (Fp4Scale::PowerOfTwo, ReferenceScale::PowerOfTwo),
                (Fp4Scale::E4m3, ReferenceScale::E4m3),
            ] {
                let mut expected = row.clone();
                let mode = NumericsMode::UpstreamQat;
                fake_quantise_fp4(&mut expected, group, reference, mode);
                let actual = run_fp4_fake_quant(b, row, group as u64, scale);
                let name = format!("fp4 {scale:?} row {index} in groups of {group}");
                same_bits(&actual, &expected, &name);
                results.push(actual);
            }
            scales_differ |= results[0] != results[1];
        }
    }
    assert!(groups_differ, "the FP8 group width changes nothing");
    assert!(scales_differ, "both scale kinds give the same rows");
}
