//! The fast shared-expert tail (GLU, int8 down product, gated add) of a prompt chunk: against the same formula in f64
//! on the host, identical bits whatever else the chunk holds, NaN and infinity kept to their token, and the exact
//! kernels wherever it does not run.

use super::qwen4_int8::{Int8, int8};
use super::qwen4_support::*;
use atlas_backend::*;
use atlas_backend_rocm::{RocmAllocation, RocmDeviceMemory};
use atlas_core::{ActivationPrecision, LinearArithmetic, StoredDType, Summation};
use atlas_testkit::ok;

const GUARD: u64 = 16;
const FILL: u8 = 0xab;
const BF16: ActivationPrecision = ActivationPrecision::Bf16;

/// One token's gate, up, base and logit; every value is a BF16 value.
type Token = [Vec<f32>; 4];

struct Down {
    columns: usize,
    rows: usize,
    host: Int8,
    codes: RocmAllocation,
    scales: RocmAllocation,
}

fn down(gpu: &mut RocmDeviceMemory, columns: usize, rows: usize) -> Down {
    let host = int8(rows as u64 + 7, rows as u64, columns as u64);
    let codes = upload(gpu, &host.codes);
    let scales = upload(gpu, &host.scales);
    Down {
        columns,
        rows,
        host,
        codes,
        scales,
    }
}

fn tokens(down: &Down, count: usize) -> Vec<Token> {
    (0..count as u64)
        .map(|n| {
            [
                lcg(4 * n + 1, down.columns, 3.0),
                lcg(4 * n + 2, down.columns, 3.0),
                lcg(4 * n + 3, down.rows, 1.0),
                lcg(4 * n + 4, 1, 2.0),
            ]
        })
        .collect()
}

/// One call over `tokens`, every operand and output between guard bytes; the outputs of each token.
fn run(
    gpu: &mut RocmDeviceMemory,
    down: &Down,
    tokens: &[&Token],
    precision: ActivationPrecision,
) -> Vec<Vec<f32>> {
    let guard = [FILL; GUARD as usize];
    let operands: Vec<[RocmAllocation; 4]> = tokens
        .iter()
        .map(|token| {
            token
                .each_ref()
                .map(|values| upload(gpu, &[&guard, &f32_bytes(values)[..], &guard].concat()))
        })
        .collect();
    let bytes = down.rows as u64 * 4;
    let mut outs: Vec<_> = tokens
        .iter()
        .map(|_| upload(gpu, &vec![FILL; (bytes + 2 * GUARD) as usize]))
        .collect();
    let [gates, ups, bases, logits] = [0, 1, 2, 3].map(|k| {
        operands
            .iter()
            .zip(tokens)
            .map(|(held, token)| view_at(&held[k], GUARD, token[k].len() as u64 * 4))
            .collect::<Vec<_>>()
    });
    let mut views: Vec<_> = outs
        .iter_mut()
        .map(|out| ok(DeviceAllocationViewMut::new(out, GUARD, bytes)))
        .collect();
    ok(gpu.execute_glu_linear_gated_add_rows(
        &gates,
        &ups,
        view(&down.codes, (down.rows * down.columns) as u64),
        Some(view(&down.scales, bytes)),
        down.columns as u64,
        down.rows as u64,
        StoredDType::I8,
        precision,
        &bases,
        &logits,
        &mut views,
    ));
    drop(views);
    ok(gpu.wait());
    outs.iter()
        .enumerate()
        .map(|(n, out)| {
            let got = gpu.read(out, bytes + 2 * GUARD);
            let (head, rest) = got.split_at(GUARD as usize);
            let (body, tail) = rest.split_at(bytes as usize);
            assert!(
                head.iter().chain(tail).all(|b| *b == FILL),
                "guard bytes of token {n} changed"
            );
            body.as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect()
        })
        .collect()
}

fn bits(outputs: &[Vec<f32>]) -> Vec<Vec<u32>> {
    outputs
        .iter()
        .map(|o| o.iter().map(|v| v.to_bits()).collect())
        .collect()
}

fn bf16(value: f64) -> f64 {
    let bits = (value as f32).to_bits();
    f64::from(f32::from_bits(
        (bits + 0x7fff + ((bits >> 16) & 1)) & 0xffff_0000,
    ))
}

fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

/// Per output row the result in f64, with the GLU and the gate rounded to BF16 as the model does, and the error the
/// fast kernel may make: its last three roundings to BF16 and a small part of the sum's absolute terms.
fn formula(down: &Down, [gate, up, base, logit]: &Token) -> Vec<(f64, f64)> {
    let x: Vec<f64> = gate
        .iter()
        .zip(up)
        .map(|(g, u)| {
            let g = f64::from(*g);
            bf16(bf16(g * sigmoid(g)) * f64::from(*u))
        })
        .collect();
    let open = bf16(sigmoid(f64::from(logit[0])));
    let scales = down.host.scales.as_chunks::<4>().0;
    down.host
        .codes
        .chunks(down.columns)
        .zip(scales)
        .zip(base)
        .map(|((codes, scale), base)| {
            let scale = f64::from(f32::from_le_bytes(*scale));
            let (mut sum, mut size) = (0.0, 0.0);
            for (code, x) in codes.iter().zip(&x) {
                let term = f64::from(*code as i8) * x;
                sum += term;
                size += term.abs();
            }
            let gated = open * scale * sum;
            let want = f64::from(*base) + gated;
            let rounding = (2.0 * gated.abs() + want.abs()) / 256.0;
            (want, rounding + 1e-6 * open * scale.abs() * size)
        })
        .collect()
}

#[test]
#[ignore = "requires an accessible ROCm device and /dev/kfd"]
fn rocm_fast_glu_matches_the_formula() {
    let _count = fast_glu_count();
    let mut gpu = open_gpu();
    gpu.set_summation(Summation::Parallel);
    gpu.set_linear_arithmetic(LinearArithmetic::Fast);
    // The second shape leaves the last wave without rows.
    for (columns, rows) in [(512, 2048), (192, 48)] {
        let down = down(&mut gpu, columns, rows);
        let all = tokens(&down, 513);
        let expected: Vec<_> = all.iter().map(|t| formula(&down, t)).collect();
        for count in [17, 64, 100, 193, 512, 513] {
            let chunk: Vec<_> = all[..count].iter().collect();
            let before = gpu.fast_glu_engaged();
            let got = run(&mut gpu, &down, &chunk, BF16);
            assert_eq!(gpu.fast_glu_engaged() - before, 1, "{count} tokens");
            for (n, (got, want)) in got.iter().zip(&expected).enumerate() {
                for (r, (got, (want, slack))) in got.iter().zip(want).enumerate() {
                    assert!(
                        (f64::from(*got) - want).abs() <= *slack,
                        "{columns}x{rows} x{count} token {n} row {r}: {got} instead of {want} +- {slack}"
                    );
                }
            }
        }
    }
}

/// Each token's bits in a full chunk are those it has at another position among other tokens.
#[test]
#[ignore = "requires an accessible ROCm device and /dev/kfd"]
fn rocm_fast_glu_bits_do_not_depend_on_the_chunk() {
    let _count = fast_glu_count();
    let mut gpu = open_gpu();
    gpu.set_summation(Summation::Parallel);
    gpu.set_linear_arithmetic(LinearArithmetic::Fast);
    let down = down(&mut gpu, 512, 2048);
    let all = tokens(&down, 512);
    let whole = bits(&run(&mut gpu, &down, &all.iter().collect::<Vec<_>>(), BF16));
    let before = gpu.fast_glu_engaged();
    // (tokens of the chunk, step through the 512): the steps are odd, so no token repeats.
    let cases = [(17, 1), (17, 31), (65, 5), (201, 77), (512, 3), (512, 1)];
    for (count, step) in cases {
        let picks: Vec<usize> = (0..count).map(|k| (k * step + 9) % 512).collect();
        let chunk: Vec<_> = picks.iter().map(|n| &all[*n]).collect();
        let got = bits(&run(&mut gpu, &down, &chunk, BF16));
        for (position, (got, n)) in got.iter().zip(&picks).enumerate() {
            assert!(
                *got == whole[*n],
                "token {n} at position {position} of {count} has other bits"
            );
        }
    }
    assert_eq!(gpu.fast_glu_engaged() - before, cases.len() as u64);
}

#[test]
#[ignore = "requires an accessible ROCm device and /dev/kfd"]
fn rocm_fast_glu_keeps_non_finite_values_to_their_token() {
    let _count = fast_glu_count();
    let mut gpu = open_gpu();
    gpu.set_summation(Summation::Parallel);
    gpu.set_linear_arithmetic(LinearArithmetic::Fast);
    let down = down(&mut gpu, 512, 2048);
    let clean = tokens(&down, 100);
    let mut spoiled = clean.clone();
    spoiled[5][0][300] = f32::NAN;
    spoiled[37][1][31] = f32::INFINITY;
    spoiled[70][3][0] = f32::NAN;
    spoiled[99][2][2047] = f32::NEG_INFINITY;
    let want = bits(&run(
        &mut gpu,
        &down,
        &clean.iter().collect::<Vec<_>>(),
        BF16,
    ));
    let before = gpu.fast_glu_engaged();
    let got = run(&mut gpu, &down, &spoiled.iter().collect::<Vec<_>>(), BF16);
    assert_eq!(gpu.fast_glu_engaged() - before, 1);
    for (n, out) in got.iter().enumerate() {
        match n {
            5 | 70 => assert!(out.iter().all(|v| v.is_nan()), "token {n}"),
            // Infinity times a code is infinite, or NaN for a zero code.
            37 => assert!(out.iter().all(|v| !v.is_finite()), "token {n}"),
            // A base value reaches its own row only.
            99 => {
                assert_eq!(out[2047], f32::NEG_INFINITY);
                assert!(out[..2047].iter().all(|v| v.is_finite()));
            }
            _ => assert!(
                out.iter().map(|v| v.to_bits()).eq(want[n].iter().copied()),
                "token {n}"
            ),
        }
    }
}

/// Precise arithmetic, few tokens, F32 activations and widths without a fast form keep the exact bits, before and
/// after the fast kernel ran.
#[test]
#[ignore = "requires an accessible ROCm device and /dev/kfd"]
fn rocm_fast_glu_leaves_other_calls_exact() {
    let _count = fast_glu_count();
    let mut gpu = open_gpu();
    gpu.set_summation(Summation::Parallel);
    let wide = down(&mut gpu, 512, 2048);
    let narrow = down(&mut gpu, 96, 64);
    let cases = [
        (&wide, 64, BF16, true),
        (&wide, 16, BF16, false),
        (&wide, 64, ActivationPrecision::F32, false),
        (&narrow, 64, BF16, false),
        (&wide, 64, BF16, true),
    ];
    for (index, (down, count, precision, fast)) in cases.into_iter().enumerate() {
        let owned = tokens(down, count);
        let chunk: Vec<_> = owned.iter().collect();
        // One token per call never takes the fast kernel.
        gpu.set_linear_arithmetic(LinearArithmetic::Fast);
        let before = gpu.fast_glu_engaged();
        let alone: Vec<_> = chunk
            .iter()
            .flat_map(|token| bits(&run(&mut gpu, down, &[token], precision)))
            .collect();
        assert_eq!(gpu.fast_glu_engaged(), before, "case {index}");
        let got = bits(&run(&mut gpu, down, &chunk, precision));
        let took = gpu.fast_glu_engaged() - before;
        assert_eq!(took, u64::from(fast), "case {index}");
        assert_eq!(got == alone, !fast, "case {index}: fast bits");
        gpu.set_linear_arithmetic(LinearArithmetic::Precise);
        let precise = bits(&run(&mut gpu, down, &chunk, precision));
        assert_eq!(gpu.fast_glu_engaged() - before, took, "case {index}");
        assert!(precise == alone, "case {index}: precise bits");
    }
}
