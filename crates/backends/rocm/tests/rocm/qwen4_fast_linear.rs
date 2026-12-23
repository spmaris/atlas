//! The fast int8 grouped linear against the same quantised formula computed on the host, and the switch back to the
//! exact kernels.

use super::qwen4_int8::{Int8, int8};
use super::qwen4_support::*;
use atlas_backend::*;
use atlas_backend_rocm::RocmDeviceMemory;
use atlas_core::{ActivationPrecision, LinearArithmetic, StoredDType};
use atlas_testkit::ok;

const INPUTS: [usize; 5] = [17, 64, 100, 512, 513];
const GUARD: u64 = 16;
const FILL: u8 = 0xab;

struct Matrix {
    rows: u64,
    host: Int8,
    codes: <RocmDeviceMemory as DeviceMemoryBackend>::Allocation,
    scales: <RocmDeviceMemory as DeviceMemoryBackend>::Allocation,
}

fn matrix(gpu: &mut RocmDeviceMemory, rows: u64, columns: u64) -> Matrix {
    let host = int8(rows + 7, rows, columns);
    let codes = upload(gpu, &host.codes);
    let scales = upload(gpu, &host.scales);
    Matrix {
        rows,
        host,
        codes,
        scales,
    }
}

/// Finite inputs with one all-zero block in every third input, and input 2 all zero.
fn inputs(columns: usize, count: usize) -> Vec<Vec<f32>> {
    (0..count)
        .map(|n| {
            let mut x = lcg(3 + n as u64, columns, 3.0);
            if n % 3 == 0 {
                x[96..128].fill(0.0);
            }
            if n == 2 {
                x.fill(0.0);
            }
            x
        })
        .collect()
}

/// Per row the result and the sum of the absolute block terms.
fn formula(matrix: &Matrix, x: &[f32]) -> Vec<(f32, f32)> {
    let mut q = vec![0_i8; x.len()];
    let mut d = vec![0.0_f32; x.len() / 32];
    for ((block, q), d) in x.chunks(32).zip(q.chunks_mut(32)).zip(&mut d) {
        let a = block.iter().fold(0.0_f32, |a, v| a.max(v.abs()));
        let id = if a > 0.0 { 127.0 / a } else { 0.0 };
        for (v, q) in block.iter().zip(q) {
            *q = (v * id).round_ties_even().clamp(-127.0, 127.0) as i8;
        }
        *d = a / 127.0;
    }
    let scales = matrix.host.scales.as_chunks::<4>().0;
    matrix
        .host
        .codes
        .chunks(x.len())
        .zip(scales)
        .map(|(row, scale)| {
            let (mut sum, mut size) = (0.0_f32, 0.0_f32);
            for ((w, q), d) in row.chunks(32).zip(q.chunks(32)).zip(&d) {
                let dot: i32 = w
                    .iter()
                    .zip(q)
                    .map(|(w, q)| i32::from(*w as i8) * i32::from(*q))
                    .sum();
                sum = (dot as f32).mul_add(*d, sum);
                size += (dot as f32 * d).abs();
            }
            let scale = f32::from_le_bytes(*scale);
            (scale * sum, scale * size)
        })
        .collect()
}

/// One grouped call over all inputs, every output between guard bytes; returns output `n * segments + i`.
fn run(
    gpu: &mut RocmDeviceMemory,
    matrices: &[&Matrix],
    xs: &[Vec<f32>],
    precision: ActivationPrecision,
    together: bool,
) -> Vec<Vec<f32>> {
    let columns = xs[0].len() as u64;
    let uploads: Vec<_> = xs.iter().map(|x| upload(gpu, &f32_bytes(x))).collect();
    let mut outs: Vec<_> = (0..xs.len())
        .flat_map(|_| matrices.iter())
        .map(|m| upload(gpu, &vec![FILL; (m.rows * 4 + 2 * GUARD) as usize]))
        .collect();
    let mut segments: Vec<_> = outs
        .iter_mut()
        .enumerate()
        .map(|(k, out)| {
            let m = matrices[k % matrices.len()];
            SequentialLinearSegment {
                weights: view(&m.codes, m.rows * columns),
                row_scales: Some(view(&m.scales, m.rows * 4)),
                output_features: m.rows,
                output: ok(DeviceAllocationViewMut::new(out, GUARD, m.rows * 4)),
            }
        })
        .collect();
    let views: Vec<_> = uploads.iter().map(|x| view(x, columns * 4)).collect();
    if together {
        ok(gpu.execute_sequential_linear_group_rows(
            &views,
            &mut segments,
            columns,
            StoredDType::I8,
            precision,
        ));
    } else {
        for (x, group) in views.iter().zip(segments.chunks_mut(matrices.len())) {
            ok(gpu.execute_sequential_linear_group(
                x.reborrow(),
                group,
                columns,
                StoredDType::I8,
                precision,
            ));
        }
    }
    drop(segments);
    ok(gpu.wait());
    outs.iter()
        .enumerate()
        .map(|(k, out)| {
            let rows = matrices[k % matrices.len()].rows;
            let bytes = gpu.read(out, rows * 4 + 2 * GUARD);
            let (head, rest) = bytes.split_at(GUARD as usize);
            let (body, tail) = rest.split_at((rows * 4) as usize);
            assert!(
                head.iter().chain(tail).all(|b| *b == FILL),
                "guard bytes of output {k} changed"
            );
            body.as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect()
        })
        .collect()
}

fn check(rows: u64, columns: u64) {
    let mut gpu = open_gpu();
    gpu.set_linear_arithmetic(LinearArithmetic::Fast);
    let all = inputs(columns as usize, INPUTS[INPUTS.len() - 1]);
    let owned = [rows, 32, 1024].map(|r| matrix(&mut gpu, r, columns));
    let expected: Vec<Vec<_>> = owned
        .iter()
        .map(|m| all.iter().map(|x| formula(m, x)).collect())
        .collect();
    for segments in [1, 3] {
        let matrices: Vec<_> = owned[..segments].iter().collect();
        for count in INPUTS {
            for precision in [ActivationPrecision::F32, ActivationPrecision::Bf16] {
                // BF16 rounding moves a value by at most 2^-8 of itself.
                let rounding = match precision {
                    ActivationPrecision::F32 => 0.0,
                    ActivationPrecision::Bf16 => 1.0 / 256.0,
                };
                let got = run(&mut gpu, &matrices, &all[..count], precision, true);
                for (k, out) in got.iter().enumerate() {
                    let (n, i) = (k / segments, k % segments);
                    for (r, (g, (want, size))) in out.iter().zip(&expected[i][n]).enumerate() {
                        assert!(
                            (g - want).abs() <= 1e-5 * size + rounding * want.abs(),
                            "{rows}x{columns} x{count} segments {segments} input {n} segment {i} row {r} \
                             {precision:?}: {g} instead of {want}"
                        );
                    }
                }
            }
        }
    }
}

macro_rules! shape {
    ($name:ident, $rows:expr, $columns:expr) => {
        #[test]
        #[ignore = "requires an accessible ROCm device and /dev/kfd"]
        fn $name() {
            check($rows, $columns);
        }
    };
}

shape!(rocm_fast_linear_matches_the_formula_8192x2048, 8192, 2048);
shape!(rocm_fast_linear_matches_the_formula_512x2048, 512, 2048);
shape!(rocm_fast_linear_matches_the_formula_2048x4096, 2048, 4096);
shape!(rocm_fast_linear_matches_the_formula_640x2048, 640, 2048);

#[test]
#[ignore = "requires an accessible ROCm device and /dev/kfd"]
fn rocm_fast_linear_makes_only_the_rows_of_a_non_finite_input_nan() {
    let mut gpu = open_gpu();
    gpu.set_linear_arithmetic(LinearArithmetic::Fast);
    let owned = [512, 32].map(|r| matrix(&mut gpu, r, 2048));
    let matrices: Vec<_> = owned.iter().collect();
    let mut xs = inputs(2048, 100);
    xs[5][1000] = f32::NAN;
    xs[70][31] = f32::INFINITY;
    xs[99][2047] = f32::NEG_INFINITY;
    let got = run(&mut gpu, &matrices, &xs, ActivationPrecision::Bf16, true);
    for (k, out) in got.iter().enumerate() {
        let poisoned = [5, 70, 99].contains(&(k / 2));
        assert!(
            out.iter().all(|v| v.is_nan() == poisoned),
            "output {k} of input {}",
            k / 2
        );
    }
}

fn bits(outputs: &[Vec<f32>]) -> Vec<u32> {
    outputs.iter().flatten().map(|v| v.to_bits()).collect()
}

#[test]
#[ignore = "requires an accessible ROCm device and /dev/kfd"]
fn rocm_precise_arithmetic_gives_the_exact_bits_after_fast_was_used() {
    let mut gpu = open_gpu();
    assert_eq!(gpu.linear_arithmetic(), LinearArithmetic::Precise);
    let owned = [512, 32].map(|r| matrix(&mut gpu, r, 2048));
    let matrices: Vec<_> = owned.iter().collect();
    let xs = inputs(2048, 64);
    let precision = ActivationPrecision::Bf16;
    // One call per input never takes the fast kernel.
    let exact = bits(&run(&mut gpu, &matrices, &xs, precision, false));
    gpu.set_linear_arithmetic(LinearArithmetic::Fast);
    let fast = bits(&run(&mut gpu, &matrices, &xs, precision, true));
    assert_ne!(fast, exact, "the fast kernel did not run");
    // Too few inputs for the fast kernel.
    let few = bits(&run(&mut gpu, &matrices, &xs[..16], precision, true));
    assert_eq!(few[..], exact[..few.len()]);
    gpu.set_linear_arithmetic(LinearArithmetic::Precise);
    let again = bits(&run(&mut gpu, &matrices, &xs, precision, true));
    assert_eq!(again, exact);
}

#[test]
#[ignore = "requires an accessible ROCm device and /dev/kfd"]
fn rocm_fast_arithmetic_leaves_unserved_groups_exact() {
    let mut gpu = open_gpu();
    // 40 rows is not a multiple of 16.
    let owned = [matrix(&mut gpu, 40, 2048)];
    let matrices: Vec<_> = owned.iter().collect();
    let xs = inputs(2048, 64);
    let exact = bits(&run(
        &mut gpu,
        &matrices,
        &xs,
        ActivationPrecision::Bf16,
        false,
    ));
    gpu.set_linear_arithmetic(LinearArithmetic::Fast);
    let fast = bits(&run(
        &mut gpu,
        &matrices,
        &xs,
        ActivationPrecision::Bf16,
        true,
    ));
    assert_eq!(fast, exact);
}
