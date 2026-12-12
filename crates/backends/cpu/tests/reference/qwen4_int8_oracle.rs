//! I8 dense linear on the CPU reference device bit-equal to the oracle's
//! `Mat::new_int8` linear, for full matrices and sliced row ranges.
use crate::support::{allocation, assert_bits, bytes, data, floats};
use atlas_backend::*;
use atlas_backend_cpu::*;
use atlas_core::{ActivationPrecision, StoredDType, Summation};
use atlas_oracle::qwen4::math::{self, Mat, Precision};
use atlas_testkit::ok;

const MODES: [(Precision, ActivationPrecision); 2] = [
    (Precision::Bf16, ActivationPrecision::Bf16),
    (Precision::F32, ActivationPrecision::F32),
];
const ORDERS: [Summation; 2] = [Summation::Sequential, Summation::Parallel];
const SHAPES: [(usize, usize); 9] = [
    (2, 7),
    (3, 8),
    (4, 13),
    (5, 512),
    (3, 513),
    (2, 1031),
    (4, 2048),
    (6, 33),
    (1, 1031),
];

fn device(order: Summation) -> ReferenceDeviceMemory {
    let mut b = ReferenceDeviceMemory::new();
    b.set_summation(order);
    b
}

fn span(
    a: &ReferenceAllocation,
    offset: u64,
    len: u64,
) -> DeviceAllocationView<'_, ReferenceAllocation> {
    ok(DeviceAllocationView::new(a, offset, len))
}

/// Pseudo-random codes over `[-127, 127]`, extremes included.
fn codes(rows: usize, cols: usize, seed: u32) -> Vec<i8> {
    let mut out: Vec<i8> = data(seed, rows * cols)
        .iter()
        .map(|x| (x * 41.3).round().clamp(-127.0, 127.0) as i8)
        .collect();
    out[0] = 127;
    let last = out.len() - 1;
    out[last] = -127;
    out
}

/// Non-power-of-two scales of varied magnitude; the last row is all zero with
/// scale 0 when there is more than one row.
fn quantized(rows: usize, cols: usize, seed: u32) -> (Vec<i8>, Vec<f32>) {
    let mut c = codes(rows, cols, seed);
    let mut s: Vec<f32> = data(seed + 1, rows)
        .iter()
        .enumerate()
        .map(|(i, x)| (0.0017 + (x + 4.0) / 613.0) * 10.0_f32.powi(i as i32 % 4 - 2) * 1.37)
        .collect();
    if rows > 1 {
        c[(rows - 1) * cols..].fill(0);
        s[rows - 1] = 0.0;
    }
    (c, s)
}

fn run(
    b: &mut ReferenceDeviceMemory,
    x: &[f32],
    c: &[i8],
    s: &[f32],
    (row0, rows): (usize, usize),
    cols: usize,
    p: ActivationPrecision,
) -> Vec<f32> {
    let code_bytes: Vec<u8> = c.iter().map(|q| *q as u8).collect();
    let (xa, wa, sa) = (
        allocation(b, &bytes(x)),
        allocation(b, &code_bytes),
        allocation(b, &bytes(s)),
    );
    let mut out = allocation(b, &vec![0; rows * 4]);
    let n = out.byte_len();
    ok(b.execute_sequential_linear(
        span(&xa, 0, xa.byte_len()),
        span(&wa, (row0 * cols) as u64, (rows * cols) as u64),
        Some(span(&sa, row0 as u64 * 4, rows as u64 * 4)),
        cols as u64,
        rows as u64,
        StoredDType::I8,
        p,
        ok(DeviceAllocationViewMut::new(&mut out, 0, n)),
    ));
    ok(b.wait());
    floats(&ok(b.read_allocation_bytes(&out, 0, rows as u64 * 4)))
}

#[test]
fn int8_linear_matches_oracle_full_matrix() {
    for (mode, p) in MODES {
        for (rows, cols) in SHAPES {
            let (c, s) = quantized(rows, cols, 11 + cols as u32);
            let x: Vec<f32> = data(7 + cols as u32, cols)
                .iter()
                .map(|x| mode.r(*x * 1.7))
                .collect();
            let want = Mat::new_int8(rows, cols, c.clone(), s.clone()).linear(
                &x,
                mode,
                math::Summation::Parallel,
            );
            for order in ORDERS {
                let got = run(&mut device(order), &x, &c, &s, (0, rows), cols, p);
                assert_bits(&got, &want, &format!("{mode:?} {order:?} {rows}x{cols}"));
            }
        }
    }
}

#[test]
fn int8_linear_matches_oracle_row_range() {
    for (mode, p) in MODES {
        for (total, cols) in [(7, 7), (6, 13), (5, 513), (8, 1031), (4, 2048), (9, 8)] {
            let (c, s) = quantized(total, cols, 23 + cols as u32);
            let x: Vec<f32> = data(3 + cols as u32, cols)
                .iter()
                .map(|x| mode.r(*x * 0.9))
                .collect();
            let mat = Mat::new_int8(total, cols, c.clone(), s.clone());
            for (row0, rows) in [(1, 2), (2, total - 2), (total - 1, 1)] {
                let want = mat.linear_rows(row0, rows, &x, mode, math::Summation::Parallel);
                for order in ORDERS {
                    let got = run(&mut device(order), &x, &c, &s, (row0, rows), cols, p);
                    assert_bits(
                        &got,
                        &want,
                        &format!("{mode:?} {order:?} {total}x{cols} rows {row0}+{rows}"),
                    );
                }
            }
        }
    }
}

#[test]
fn int8_linear_zero_row_with_zero_scale_is_exactly_zero() {
    let (rows, cols) = (3, 513);
    let (c, s) = quantized(rows, cols, 5);
    let x = data(6, cols);
    let got = run(
        &mut device(Summation::Parallel),
        &x,
        &c,
        &s,
        (0, rows),
        cols,
        ActivationPrecision::F32,
    );
    assert_eq!(got[rows - 1].to_bits(), 0.0_f32.to_bits());
    assert!(got[..rows - 1].iter().any(|v| *v != 0.0));
}
