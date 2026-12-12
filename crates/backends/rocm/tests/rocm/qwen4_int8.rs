//! Int8 dense matrices (I8 codes, one F32 scale per row) on the HIP kernels against the CPU reference, bit for bit,
//! under both summation settings.
use super::qwen4_support::*;
use atlas_backend::*;
use atlas_core::{ActivationPrecision, StoredDType, Summation};
use atlas_testkit::ok;

pub struct Int8 {
    pub codes: Vec<u8>,
    pub scales: Vec<u8>,
}

pub fn int8(seed: u64, rows: u64, columns: u64) -> Int8 {
    let codes = lcg(seed, (rows * columns) as usize, 127.0)
        .iter()
        .map(|v| (v.round() as i8) as u8)
        .collect();
    let scales = lcg(seed + 1, rows as usize, 0.01)
        .iter()
        .map(|v| v.abs() + 1e-4)
        .collect::<Vec<_>>();
    Int8 {
        codes,
        scales: f32_bytes(&scales),
    }
}

pub const PRECISIONS: [ActivationPrecision; 2] =
    [ActivationPrecision::Bf16, ActivationPrecision::F32];
pub const SUMMATIONS: [Summation; 2] = [Summation::Sequential, Summation::Parallel];

pub fn devices(
    summation: Summation,
) -> (
    atlas_backend_rocm::RocmDeviceMemory,
    atlas_backend_cpu::ReferenceDeviceMemory,
) {
    let mut gpu = open_gpu();
    let mut cpu = open_cpu();
    gpu.set_summation(summation);
    cpu.set_summation(summation);
    (gpu, cpu)
}

pub fn exact(name: &str, gpu: &[f32], cpu: &[f32]) {
    let d = diff(name, gpu, cpu);
    assert_eq!(d.exact, d.total, "{name}");
}

/// Rows `first..first + rows` of a larger matrix, read through views that start inside the codes and the scales.
fn linear<B: Dev + SequentialLinearExecutionBackend>(
    b: &mut B,
    columns: u64,
    (first, rows): (u64, u64),
    precision: ActivationPrecision,
) -> Vec<f32> {
    let m = int8(rows + columns, first + rows, columns);
    let x = upload(b, &f32_bytes(&lcg(columns, columns as usize, 3.0)));
    let w = upload(b, &m.codes);
    let s = upload(b, &m.scales);
    let mut o = zeros(b, rows * 4);
    ok(b.execute_sequential_linear(
        view(&x, columns * 4),
        view_at(&w, first * columns, rows * columns),
        Some(view_at(&s, first * 4, rows * 4)),
        columns,
        rows,
        StoredDType::I8,
        precision,
        view_mut(&mut o, rows * 4),
    ));
    read_f32(b, &o, rows as usize)
}

#[test]
#[ignore = "requires an accessible ROCm device and /dev/kfd"]
fn rocm_int8_linear_is_bit_identical_to_the_cpu_reference() {
    for summation in SUMMATIONS {
        let (mut gpu, mut cpu) = devices(summation);
        // Columns that are not a multiple of 8 or 16, a single partial group, more groups than lanes, and row ranges.
        for (columns, rows) in [
            (1_u64, (0_u64, 1_u64)),
            (5, (0, 3)),
            (13, (2, 9)),
            (33, (0, 129)),
            (130, (5, 70)),
            (2048, (0, 300)),
            (2048, (40, 17)),
            (2056, (1, 130)),
            (4100, (0, 21)),
            (8192, (3, 40)),
            (512, (0, 2048)),
        ] {
            for precision in PRECISIONS {
                let g = linear(&mut gpu, columns, rows, precision);
                let c = linear(&mut cpu, columns, rows, precision);
                exact(
                    &format!("int8_linear {columns}x{rows:?} {precision:?} {summation:?}"),
                    &g,
                    &c,
                );
            }
        }
    }
}

fn group<B: Dev + SequentialLinearGroupBackend>(
    b: &mut B,
    columns: u64,
    rows: &[u64],
    precision: ActivationPrecision,
) -> Vec<Vec<f32>> {
    let x = upload(b, &f32_bytes(&lcg(3, columns as usize, 3.0)));
    let matrices: Vec<_> = rows
        .iter()
        .map(|r| {
            let m = int8(r + 7, *r, columns);
            (upload(b, &m.codes), upload(b, &m.scales))
        })
        .collect();
    let mut outs: Vec<_> = rows.iter().map(|r| zeros(b, r * 4)).collect();
    let mut segments: Vec<_> = matrices
        .iter()
        .zip(rows)
        .zip(outs.iter_mut())
        .map(|(((w, s), r), out)| SequentialLinearSegment {
            weights: view(w, r * columns),
            row_scales: Some(view(s, r * 4)),
            output_features: *r,
            output: view_mut(out, r * 4),
        })
        .collect();
    ok(b.execute_sequential_linear_group(
        view(&x, columns * 4),
        &mut segments,
        columns,
        StoredDType::I8,
        precision,
    ));
    drop(segments);
    outs.iter()
        .zip(rows)
        .map(|(o, r)| read_f32(b, o, *r as usize))
        .collect()
}

#[test]
#[ignore = "requires an accessible ROCm device and /dev/kfd"]
fn rocm_int8_linear_group_is_bit_identical_to_the_cpu_reference() {
    let shapes: [(u64, &[u64]); 4] = [
        (2048, &[8192, 4096, 32, 32]),
        (2048, &[512, 512, 1]),
        (70, &[33, 5, 1]),
        (13, &[3, 9]),
    ];
    for summation in SUMMATIONS {
        let (mut gpu, mut cpu) = devices(summation);
        for (columns, rows) in shapes {
            for precision in PRECISIONS {
                let g = group(&mut gpu, columns, rows, precision);
                let c = group(&mut cpu, columns, rows, precision);
                for (i, (g, c)) in g.iter().zip(&c).enumerate() {
                    exact(
                        &format!("int8_group {columns} {rows:?}[{i}] {precision:?} {summation:?}"),
                        g,
                        c,
                    );
                }
            }
        }
    }
}

fn tail<B: Dev + GluLinearGatedAddBackend>(
    b: &mut B,
    inter: u64,
    hidden: u64,
    precision: ActivationPrecision,
) -> Vec<f32> {
    let gate = upload(b, &f32_bytes(&lcg(1, inter as usize, 4.0)));
    let up = upload(b, &f32_bytes(&lcg(2, inter as usize, 4.0)));
    let m = int8(4, hidden, inter);
    let w = upload(b, &m.codes);
    let s = upload(b, &m.scales);
    let base = upload(b, &f32_bytes(&lcg(5, hidden as usize, 2.0)));
    let logit = upload(b, &f32_bytes(&[0.75]));
    let mut out = zeros(b, hidden * 4);
    ok(b.execute_glu_linear_gated_add(
        view(&gate, inter * 4),
        view(&up, inter * 4),
        view(&w, inter * hidden),
        Some(view(&s, hidden * 4)),
        inter,
        hidden,
        StoredDType::I8,
        precision,
        view(&base, hidden * 4),
        view(&logit, 4),
        view_mut(&mut out, hidden * 4),
    ));
    read_f32(b, &out, hidden as usize)
}

#[test]
#[ignore = "requires an accessible ROCm device and /dev/kfd"]
fn rocm_int8_glu_linear_gated_add_is_bit_identical_to_the_cpu_reference() {
    for summation in SUMMATIONS {
        let (mut gpu, mut cpu) = devices(summation);
        for (inter, hidden) in [(512_u64, 2048_u64), (70, 33), (512, 1), (4100, 64), (13, 9)] {
            for precision in PRECISIONS {
                let g = tail(&mut gpu, inter, hidden, precision);
                let c = tail(&mut cpu, inter, hidden, precision);
                exact(
                    &format!("int8_tail {inter}x{hidden} {precision:?} {summation:?}"),
                    &g,
                    &c,
                );
            }
        }
    }
}

/// Without a kernel for a mixed pair the backend refuses with a typed error instead of computing anything.
#[test]
#[ignore = "requires an accessible ROCm device and /dev/kfd"]
fn rocm_int8_refuses_a_missing_row_scale() {
    let mut gpu = open_gpu();
    let m = int8(1, 4, 16);
    let x = upload(&mut gpu, &f32_bytes(&lcg(1, 16, 1.0)));
    let w = upload(&mut gpu, &m.codes);
    let mut o = zeros(&mut gpu, 16);
    let result = gpu.execute_sequential_linear(
        view(&x, 64),
        view(&w, 64),
        None,
        16,
        4,
        StoredDType::I8,
        ActivationPrecision::F32,
        view_mut(&mut o, 16),
    );
    assert!(result.is_err());
}
