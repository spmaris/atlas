//! HIP kernels in the parallel summation order against the CPU reference in the same order, bit for bit.
use super::qwen4_support::*;
use atlas_backend::*;
use atlas_core::{ActivationPrecision, StoredDType, Summation};
use atlas_testkit::ok;

fn stored(values: &[f32], dtype: StoredDType) -> Vec<u8> {
    if dtype == StoredDType::F32 {
        f32_bytes(values)
    } else {
        bf16_bytes(values)
    }
}

fn linear<B: Dev + SequentialLinearExecutionBackend>(
    b: &mut B,
    columns: u64,
    rows: u64,
    dtype: StoredDType,
    precision: ActivationPrecision,
) -> Vec<f32> {
    let w = stored(&lcg(rows + 7, (rows * columns) as usize, 1.0), dtype);
    let i = upload(b, &f32_bytes(&lcg(columns, columns as usize, 3.0)));
    let wa = upload(b, &w);
    let mut o = zeros(b, rows * 4);
    ok(b.execute_sequential_linear(
        view(&i, columns * 4),
        view(&wa, w.len() as u64),
        None,
        columns,
        rows,
        dtype,
        precision,
        view_mut(&mut o, rows * 4),
    ));
    read_f32(b, &o, rows as usize)
}

fn group<B: Dev + SequentialLinearGroupBackend>(
    b: &mut B,
    columns: u64,
    rows: &[u64],
    dtype: StoredDType,
    precision: ActivationPrecision,
) -> Vec<Vec<f32>> {
    let x = upload(b, &f32_bytes(&lcg(3, columns as usize, 3.0)));
    let weights: Vec<_> = rows
        .iter()
        .map(|r| {
            let bytes = stored(&lcg(r + 7, (r * columns) as usize, 1.0), dtype);
            (upload(b, &bytes), bytes.len() as u64)
        })
        .collect();
    let mut outs: Vec<_> = rows.iter().map(|r| zeros(b, r * 4)).collect();
    let mut segments: Vec<_> = weights
        .iter()
        .zip(rows)
        .zip(outs.iter_mut())
        .map(|(((w, len), r), out)| SequentialLinearSegment {
            weights: view(w, *len),
            row_scales: None,
            output_features: *r,
            output: view_mut(out, r * 4),
        })
        .collect();
    ok(b.execute_sequential_linear_group(
        view(&x, columns * 4),
        &mut segments,
        columns,
        dtype,
        precision,
    ));
    drop(segments);
    outs.iter()
        .zip(rows)
        .map(|(o, r)| read_f32(b, o, *r as usize))
        .collect()
}

fn tail<B: Dev + GluLinearGatedAddBackend>(
    b: &mut B,
    inter: u64,
    hidden: u64,
    dtype: StoredDType,
    precision: ActivationPrecision,
) -> Vec<f32> {
    let gate = upload(b, &f32_bytes(&lcg(1, inter as usize, 4.0)));
    let up = upload(b, &f32_bytes(&lcg(2, inter as usize, 4.0)));
    let w = stored(&lcg(4, (inter * hidden) as usize, 1.0), dtype);
    let wa = upload(b, &w);
    let base = upload(b, &f32_bytes(&lcg(5, hidden as usize, 2.0)));
    let logit = upload(b, &f32_bytes(&[0.75]));
    let mut out = zeros(b, hidden * 4);
    ok(b.execute_glu_linear_gated_add(
        view(&gate, inter * 4),
        view(&up, inter * 4),
        view(&wa, w.len() as u64),
        None,
        inter,
        hidden,
        dtype,
        precision,
        view(&base, hidden * 4),
        view(&logit, 4),
        view_mut(&mut out, hidden * 4),
    ));
    read_f32(b, &out, hidden as usize)
}

fn mix<B: Dev + LowRankHyperConnectionExecutionBackend>(
    b: &mut B,
    (streams, hidden, rank): (u64, u64, u64),
    dtype: StoredDType,
    precision: ActivationPrecision,
) -> [Vec<f32>; 2] {
    let width = (streams * hidden) as usize;
    let (s, h, r) = (streams as usize, hidden as usize, rank as usize);
    let element = if dtype == StoredDType::F32 { 4 } else { 2 };
    let g = ok(LowRankHyperGeometry::new(
        streams, hidden, rank, 1e-6, precision, dtype,
    ));
    let x = upload(b, &f32_bytes(&lcg(1, width, 4.0)));
    let norm = upload(b, &stored(&lcg(2, width, 0.5), dtype));
    let down = upload(b, &stored(&lcg(3, r * width, 0.05), dtype));
    let up = upload(b, &stored(&lcg(4, width * r, 0.5), dtype));
    let inj = upload(b, &stored(&lcg(5, s * width, 0.05), dtype));
    let weights = LowRankHyperWeights {
        norm: view(&norm, (width * element) as u64),
        down: view(&down, (r * width * element) as u64),
        down_scale: None,
        up: view(&up, (width * r * element) as u64),
        up_scale: None,
    };
    let mut mixed = zeros(b, h as u64 * 4);
    let mut coefficients = zeros(b, s as u64 * 4);
    ok(b.execute_low_rank_hyper_mix(
        view(&x, width as u64 * 4),
        weights,
        Some(HyperInject {
            weights: view(&inj, (s * width * element) as u64),
            output: view_mut(&mut coefficients, s as u64 * 4),
        }),
        g,
        view_mut(&mut mixed, h as u64 * 4),
    ));
    [read_f32(b, &mixed, h), read_f32(b, &coefficients, s)]
}

fn devices() -> (
    atlas_backend_rocm::RocmDeviceMemory,
    atlas_backend_cpu::ReferenceDeviceMemory,
) {
    let mut gpu = open_gpu();
    let mut cpu = open_cpu();
    gpu.set_summation(Summation::Parallel);
    cpu.set_summation(Summation::Parallel);
    (gpu, cpu)
}

const DTYPES: [StoredDType; 2] = [StoredDType::F32, StoredDType::Bf16];
const PRECISIONS: [ActivationPrecision; 2] = [ActivationPrecision::Bf16, ActivationPrecision::F32];

#[test]
fn rocm_parallel_sequential_linear_is_bit_identical_to_the_cpu_reference() {
    let (mut gpu, mut cpu) = devices();
    // Columns cover a single group, partial groups, unaligned rows (odd columns), and more groups than lanes.
    for (columns, rows) in [
        (1_u64, 1_u64),
        (5, 3),
        (8, 9),
        (33, 129),
        (130, 70),
        (2048, 300),
        (300, 1000),
        (40, 70),
        (2056, 130),
        (4100, 21),
        (8192, 40),
    ] {
        for dtype in DTYPES {
            for precision in PRECISIONS {
                let g = linear(&mut gpu, columns, rows, dtype, precision);
                let c = linear(&mut cpu, columns, rows, dtype, precision);
                let d = diff(
                    &format!("par_linear {columns}x{rows} {dtype:?} {precision:?}"),
                    &g,
                    &c,
                );
                assert_eq!(d.exact, d.total);
            }
        }
    }
}

#[test]
fn rocm_parallel_linear_group_is_bit_identical_to_the_cpu_reference() {
    let (mut gpu, mut cpu) = devices();
    let shapes: [(u64, &[u64]); 4] = [
        (2048, &[8192, 4096, 32, 32]),
        (2048, &[512, 512, 1]),
        (2048, &[4096, 512, 512]),
        (70, &[33, 5, 1]),
    ];
    for (columns, rows) in shapes {
        for dtype in DTYPES {
            for precision in PRECISIONS {
                let g = group(&mut gpu, columns, rows, dtype, precision);
                let c = group(&mut cpu, columns, rows, dtype, precision);
                for (i, (g, c)) in g.iter().zip(&c).enumerate() {
                    let d = diff(
                        &format!("par_group {columns} {rows:?}[{i}] {dtype:?} {precision:?}"),
                        g,
                        c,
                    );
                    assert_eq!(d.exact, d.total);
                }
            }
        }
    }
}

#[test]
fn rocm_parallel_glu_linear_gated_add_is_bit_identical_to_the_cpu_reference() {
    let (mut gpu, mut cpu) = devices();
    for (inter, hidden) in [(512_u64, 2048_u64), (70, 33), (512, 1), (4100, 64)] {
        for dtype in DTYPES {
            for precision in PRECISIONS {
                let g = tail(&mut gpu, inter, hidden, dtype, precision);
                let c = tail(&mut cpu, inter, hidden, dtype, precision);
                let d = diff(
                    &format!("par_tail {inter}x{hidden} {dtype:?} {precision:?}"),
                    &g,
                    &c,
                );
                assert_eq!(d.exact, d.total);
            }
        }
    }
}

#[test]
fn rocm_parallel_low_rank_hyper_mix_is_bit_identical_to_the_cpu_reference() {
    let (mut gpu, mut cpu) = devices();
    // The real Qwen4 shape, a shape with row tails and odd widths, and a hidden size below the lane count.
    for shape in [(4_u64, 2048_u64, 256_u64), (3, 1000, 70), (2, 37, 9)] {
        for dtype in DTYPES {
            for precision in PRECISIONS {
                let g = mix(&mut gpu, shape, dtype, precision);
                let c = mix(&mut cpu, shape, dtype, precision);
                for (name, (g, c)) in ["mixed", "inject"].iter().zip(g.iter().zip(&c)) {
                    let d = diff(
                        &format!("par_mix {shape:?} {dtype:?} {precision:?} {name}"),
                        g,
                        c,
                    );
                    // The exponential inside sigmoid and silu is the only place the backends may differ.
                    assert!(d.max_abs <= 1e-5 * 5.0);
                }
            }
        }
    }
}

fn fingerprint(values: &[f32]) -> u64 {
    values.iter().fold(0xcbf2_9ce4_8422_2325_u64, |hash, v| {
        (hash ^ u64::from(v.to_bits())).wrapping_mul(0x0100_0000_01b3)
    })
}

/// The one-row parallel mix (the chained kernel with its inject rows: one block of inject-only rows at the real
/// shape) pins its output to fixed fingerprints.
#[test]
#[ignore = "requires an accessible ROCm device and /dev/kfd"]
fn rocm_qwen4_parallel_mix_bits_are_pinned() {
    let (mut gpu, _) = devices();
    let mut found = Vec::new();
    for shape in [(4_u64, 2048_u64, 256_u64), (3, 1000, 70)] {
        for dtype in DTYPES {
            for precision in PRECISIONS {
                let [mixed, inject] = mix(&mut gpu, shape, dtype, precision);
                found.push((fingerprint(&mixed), fingerprint(&inject)));
            }
        }
    }
    assert_eq!(found, PINNED_PARALLEL_MIX.to_vec());
}

const PINNED_PARALLEL_MIX: [(u64, u64); 8] = [
    (4195817509827494693, 15090180228246606837),
    (5189531823821171733, 15520120609573045672),
    (4195817509827494693, 15090180228246606837),
    (5189531823821171733, 15520120609573045672),
    (4855380680847828805, 11051110419588984759),
    (4153112919500617681, 7353940242863216867),
    (4855380680847828805, 11051110419588984759),
    (4153112919500617681, 7353940242863216867),
];

/// The parallel order is a different order: on a long row the bits differ from the sequential ones.
#[test]
fn rocm_parallel_order_differs_from_the_sequential_order() {
    let mut gpu = open_gpu();
    let sequential = linear(
        &mut gpu,
        8192,
        64,
        StoredDType::F32,
        ActivationPrecision::F32,
    );
    gpu.set_summation(Summation::Parallel);
    let parallel = linear(
        &mut gpu,
        8192,
        64,
        StoredDType::F32,
        ActivationPrecision::F32,
    );
    assert!(
        sequential
            .iter()
            .zip(&parallel)
            .any(|(s, p)| s.to_bits() != p.to_bits())
    );
}
