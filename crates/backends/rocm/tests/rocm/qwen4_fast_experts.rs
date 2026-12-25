//! The routed experts of a large call in `LinearArithmetic::Fast`: as close to
//! the unrounded host formula as the exact kernels, identical bits whatever else
//! the chunk holds, NaN and infinity confined to their token, guard bytes, and
//! the exact bits under `Precise`.

use super::qwen4_moe_rows::{Allocation, Stored, packed, packed_views, store};
use super::qwen4_support::*;
use atlas_backend::*;
use atlas_backend_rocm::RocmDeviceMemory;
use atlas_core::{ActivationPrecision, LinearArithmetic};
use atlas_testkit::ok;

const CANDIDATES: usize = 256;
const HIDDEN: u64 = 1024;
const INTER: u64 = 512;
const TOP_K: usize = 8;
const GUARD: u64 = 256;
const FILL: u8 = 0xab;

/// One token: its input and router logits. It takes expert 0 and seven of the
/// experts 1 to `spread`, so the slots of an expert depend on the rest of the chunk.
#[derive(Clone)]
struct Token {
    x: Vec<f32>,
    logits: Vec<f32>,
}

fn token(seed: usize) -> Token {
    token_among(40, seed)
}

fn token_among(spread: usize, seed: usize) -> Token {
    let mut logits: Vec<f32> = lcg(900 + seed as u64, CANDIDATES, 0.125);
    logits[0] = 6.0;
    for e in 1..TOP_K {
        logits[1 + (seed * 7 + e * 29) % spread] = 5.0 + e as f32 / 16.0;
    }
    Token {
        x: lcg(500 + seed as u64, HIDDEN as usize, 1.0),
        logits,
    }
}

struct Model {
    experts: Vec<[[Stored; 3]; 2]>,
    table: PackedExpertTable<Allocation>,
}

fn model(gpu: &mut RocmDeviceMemory) -> Model {
    let experts = (0..CANDIDATES as u64)
        .map(|e| {
            [
                packed(gpu, 1000 + 10 * e, 2 * INTER, HIDDEN),
                packed(gpu, 1005 + 10 * e, HIDDEN, INTER),
            ]
        })
        .collect();
    with_table(gpu, experts)
}

fn with_table(gpu: &mut RocmDeviceMemory, experts: Vec<[[Stored; 3]; 2]>) -> Model {
    let views: Vec<_> = experts
        .iter()
        .map(|[gate_up, down]| PackedExpertViews {
            gate_up: packed_views(gate_up),
            down: packed_views(down),
        })
        .collect();
    let table =
        ok(ok(gpu.packed_expert_table(&views, HIDDEN, INTER, TOP_K)).ok_or("no expert table"));
    Model { experts, table }
}

struct Run {
    ids: Vec<u32>,
    weights: Vec<f32>,
    outputs: Vec<Vec<f32>>,
}

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|v| v.to_bits()).collect()
}

/// The values between the guard bytes of `a`, which must be untouched.
fn guarded(gpu: &mut RocmDeviceMemory, a: &Allocation, count: u64) -> Vec<f32> {
    ok(gpu.wait());
    let bytes = gpu.read(a, count * 4 + 2 * GUARD);
    let (head, rest) = bytes.split_at(GUARD as usize);
    let (body, tail) = rest.split_at((count * 4) as usize);
    assert!(
        head.iter().chain(tail).all(|b| *b == FILL),
        "guard bytes changed"
    );
    body.as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect()
}

/// One large call over `tokens`; `fast` is whether the fast kernels must run.
fn run(
    gpu: &mut RocmDeviceMemory,
    model: &Model,
    tokens: &[Token],
    precision: ActivationPrecision,
    fast: bool,
) -> Run {
    let rows = tokens.len();
    let logits: Vec<f32> = tokens.iter().flat_map(|t| t.logits.clone()).collect();
    let scores = upload(gpu, &f32_bytes(&logits));
    let mut selection = zeros(gpu, (rows * TOP_K * 8) as u64);
    let activation_bytes = TOP_K as u64 * INTER * 4;
    let xs: Vec<_> = tokens
        .iter()
        .map(|t| upload(gpu, &f32_bytes(&t.x)))
        .collect();
    let mut activations: Vec<_> = (0..rows)
        .map(|_| upload(gpu, &vec![FILL; (activation_bytes + 2 * GUARD) as usize]))
        .collect();
    let mut outputs: Vec<_> = (0..rows)
        .map(|_| upload(gpu, &vec![FILL; (HIDDEN * 4 + 2 * GUARD) as usize]))
        .collect();
    let bytes = ok(large_routed_scratch_bytes(TOP_K, HIDDEN, rows).ok_or("scratch size"));
    let mut scratch = upload(gpu, &vec![0xA5; bytes as usize]);
    let _count = expert_launch_count();
    let before = (gpu.large_experts_engaged(), gpu.fast_experts_engaged());
    {
        let inputs: Vec<_> = xs.iter().map(|x| view(x, HIDDEN * 4)).collect();
        let mut av: Vec<_> = activations
            .iter_mut()
            .map(|a| ok(DeviceAllocationViewMut::new(a, GUARD, activation_bytes)))
            .collect();
        let mut ov: Vec<_> = outputs
            .iter_mut()
            .map(|y| ok(DeviceAllocationViewMut::new(y, GUARD, HIDDEN * 4)))
            .collect();
        ok(gpu.execute_routed_experts_rows(
            view(&scores, logits.len() as u64 * 4),
            &model.table,
            TOP_K,
            &inputs,
            HIDDEN,
            INTER,
            precision,
            view_mut(&mut selection, (rows * TOP_K * 8) as u64),
            &mut av,
            &mut ov,
            Some(view_mut(&mut scratch, bytes)),
        ));
    }
    ok(gpu.wait());
    assert_eq!(
        (
            gpu.large_experts_engaged() - before.0,
            gpu.fast_experts_engaged() - before.1
        ),
        (1, u64::from(fast)),
        "which kernels ran"
    );
    let chosen = read_f32(gpu, &selection, rows * TOP_K * 2);
    let (ids, weights) = chosen.split_at(rows * TOP_K);
    // The fast kernels leave the activation buffers alone; the exact ones fill them.
    for a in &activations {
        guarded(gpu, a, TOP_K as u64 * INTER);
    }
    let result = Run {
        ids: bits(ids),
        weights: weights.to_vec(),
        outputs: outputs.iter().map(|y| guarded(gpu, y, HIDDEN)).collect(),
    };
    for mut a in [scores, selection, scratch]
        .into_iter()
        .chain(xs)
        .chain(activations)
        .chain(outputs)
    {
        ok(gpu.release_device_allocation(&mut a));
    }
    result
}

/// `[codes, block scales, tensor scale]` read back from the device.
fn matrix(gpu: &mut RocmDeviceMemory, m: &[Stored; 3]) -> (Vec<u8>, Vec<u8>, f32) {
    let codes = gpu.read(&m[0].0, m[0].1);
    let scales = gpu.read(&m[1].0, m[1].1);
    let scale = read_f32(gpu, &m[2].0, 1)[0];
    (codes, scales, scale)
}

fn e4m3(byte: u8) -> f64 {
    let (exponent, mantissa) = (i32::from((byte >> 3) & 0xF), f64::from(byte & 7));
    let magnitude = if exponent == 0 {
        mantissa / 8.0 * 2.0_f64.powi(-6)
    } else {
        (1.0 + mantissa / 8.0) * 2.0_f64.powi(exponent - 7)
    };
    if byte & 0x80 != 0 {
        -magnitude
    } else {
        magnitude
    }
}

/// Row `row` of the matrix times `x`.
fn dot(m: &(Vec<u8>, Vec<u8>, f32), row: usize, x: &[f64]) -> f64 {
    const E2M1: [f64; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    let cols = x.len();
    let codes = &m.0[row * cols / 2..(row + 1) * cols / 2];
    let mut sum = 0.0;
    for (b, block) in codes.as_chunks::<8>().0.iter().enumerate() {
        let scale = e4m3(m.1[row * cols / 16 + b]) * f64::from(m.2);
        for k in 0..16 {
            let nibble = (block[k / 2] >> (4 * (k % 2))) & 0xF;
            let sign = if nibble & 8 != 0 { -1.0 } else { 1.0 };
            sum += scale * sign * E2M1[usize::from(nibble & 7)] * x[b * 16 + k];
        }
    }
    sum
}

/// The routed sum of token `t` in double precision, without any rounding, for
/// the experts and weights the device chose.
fn formula(
    gpu: &mut RocmDeviceMemory,
    model: &Model,
    token: &Token,
    got: &Run,
    t: usize,
) -> Vec<f64> {
    let x: Vec<f64> = token.x.iter().map(|v| f64::from(*v)).collect();
    let mut want = vec![0.0_f64; HIDDEN as usize];
    for at in t * TOP_K..(t + 1) * TOP_K {
        let [gate_up, down] = &model.experts[got.ids[at] as usize];
        let (gate_up, down) = (matrix(gpu, gate_up), matrix(gpu, down));
        let activations: Vec<f64> = (0..INTER as usize)
            .map(|r| {
                let g = dot(&gate_up, r, &x);
                g / (1.0 + (-g).exp()) * dot(&gate_up, r + INTER as usize, &x)
            })
            .collect();
        for (r, sum) in want.iter_mut().enumerate() {
            *sum += f64::from(got.weights[at]) * dot(&down, r, &activations);
        }
    }
    want
}

#[test]
#[ignore = "requires accessible ROCm ordinal and /dev/kfd"]
fn qwen4_fast_experts_are_as_close_to_the_formula_as_the_exact_ones() {
    let mut gpu = open_gpu();
    let model = model(&mut gpu);
    let tokens: Vec<_> = (0..80).map(token).collect();
    let precision = ActivationPrecision::Bf16;
    let exact = run(&mut gpu, &model, &tokens, precision, false);
    gpu.set_linear_arithmetic(LinearArithmetic::Fast);
    let fast = run(&mut gpu, &model, &tokens, precision, true);
    assert_eq!(fast.ids, exact.ids);
    for t in [0, 13, 41, tokens.len() - 1] {
        let want = formula(&mut gpu, &model, &tokens[t], &fast, t);
        let error = |got: &[f32]| {
            let off: f64 = got
                .iter()
                .zip(&want)
                .map(|(g, w)| (f64::from(*g) - w).powi(2))
                .sum();
            (off / want.iter().map(|w| w * w).sum::<f64>()).sqrt()
        };
        let (fast, exact) = (error(&fast.outputs[t]), error(&exact.outputs[t]));
        println!("token {t}: relative error fast {fast:.5}, exact {exact:.5}");
        // BF16 rounding of the activations and of every partial sum is nearly all of it.
        assert!(exact < 0.02, "token {t}: the formula does not fit, {exact}");
        assert!(fast <= 1.1 * exact, "token {t}: {fast} against {exact}");
    }
}

/// The fast kernels keep contributions as BF16, so F32 activations stay exact.
#[test]
#[ignore = "requires accessible ROCm ordinal and /dev/kfd"]
fn qwen4_experts_with_f32_activations_stay_exact() {
    let mut gpu = open_gpu();
    let model = model(&mut gpu);
    let tokens: Vec<_> = (0..MIN_ROWS).map(token).collect();
    let exact = run(&mut gpu, &model, &tokens, ActivationPrecision::F32, false);
    gpu.set_linear_arithmetic(LinearArithmetic::Fast);
    let fast = run(&mut gpu, &model, &tokens, ActivationPrecision::F32, false);
    for n in 0..tokens.len() {
        assert!(row(&fast, n) == row(&exact, n), "token {n} changed");
    }
}

/// A NaN block scale (0x7F) must reach the same outputs as with the exact kernels.
#[test]
#[ignore = "requires accessible ROCm ordinal and /dev/kfd"]
fn qwen4_fast_experts_carry_a_nan_scale_like_the_exact_ones() {
    let mut gpu = open_gpu();
    let mut experts = model(&mut gpu).experts;
    // Expert 9, row 5 of `down`: one output of every token that chose it.
    let mut scales = matrix(&mut gpu, &experts[9][1]).1;
    scales[5 * INTER as usize / 16 + 3] = 0x7F;
    experts[9][1][1] = store(&mut gpu, &scales);
    let model = with_table(&mut gpu, experts);
    let tokens: Vec<_> = (0..MIN_ROWS).map(token).collect();
    let precision = ActivationPrecision::Bf16;
    let exact = run(&mut gpu, &model, &tokens, precision, false);
    gpu.set_linear_arithmetic(LinearArithmetic::Fast);
    let fast = run(&mut gpu, &model, &tokens, precision, true);
    let mut hit = 0;
    for n in 0..tokens.len() {
        let chose = exact.ids[n * TOP_K..][..TOP_K].contains(&9);
        hit += usize::from(chose);
        for (r, (f, e)) in fast.outputs[n].iter().zip(&exact.outputs[n]).enumerate() {
            assert_eq!(
                e.is_nan(),
                chose && r == 5,
                "exact token {n} output {r}: {e}"
            );
            assert_eq!(f.is_nan(), e.is_nan(), "fast token {n} output {r}: {f}");
        }
    }
    assert!(hit > 0 && hit < tokens.len(), "expert 9 chosen {hit} times");
}

/// The output of token `n` of `run`.
fn row(run: &Run, n: usize) -> Vec<u32> {
    bits(&run.outputs[n])
}

#[test]
#[ignore = "requires accessible ROCm ordinal and /dev/kfd"]
fn qwen4_fast_experts_bits_do_not_depend_on_the_chunk() {
    let mut gpu = open_gpu();
    let model = model(&mut gpu);
    gpu.set_linear_arithmetic(LinearArithmetic::Fast);
    let precision = ActivationPrecision::Bf16;
    // Three routings, like three layers: few busy experts, more, and nearly all.
    for spread in [40, 120, 255] {
        let token = |seed| token_among(spread, seed);
        let base: Vec<_> = (0..MIN_ROWS).map(token).collect();
        let alone = run(&mut gpu, &model, &base, precision, true);
        // Odd sizes, and the most rows: every expert gets another number of
        // slots, and the base tokens other positions, among other tokens. No
        // size is a multiple of 11, so `place` never names a row twice.
        for rows in [
            MIN_ROWS,
            MIN_ROWS + 1,
            63,
            64,
            129,
            201,
            MAX_LARGE_ROUTED_ROWS,
            MAX_LARGE_ROUTED_ROWS + 1,
            MAX_FAST_LARGE_ROUTED_ROWS,
        ] {
            let mut tokens: Vec<_> = (0..rows).map(|n| token(1000 + n)).collect();
            let place = |n: usize| (n * 11 + 3) % rows;
            for (n, t) in base.iter().enumerate() {
                tokens[place(n)] = t.clone();
            }
            let mixed = run(&mut gpu, &model, &tokens, precision, true);
            for n in 0..base.len() {
                assert!(
                    row(&mixed, place(n)) == row(&alone, n),
                    "token {n} changed among {rows} rows, spread {spread}"
                );
            }
        }
    }
}

const MIN_ROWS: usize = FAST_LARGE_ROUTED_ROWS;

#[test]
#[ignore = "requires accessible ROCm ordinal and /dev/kfd"]
fn qwen4_fast_experts_keep_non_finite_values_in_their_token() {
    let mut gpu = open_gpu();
    let model = model(&mut gpu);
    gpu.set_linear_arithmetic(LinearArithmetic::Fast);
    let precision = ActivationPrecision::Bf16;
    let mut tokens: Vec<_> = (0..96).map(token).collect();
    let clean = run(&mut gpu, &model, &tokens, precision, true);
    let poisoned = [(5, f32::NAN), (40, f32::INFINITY), (95, f32::NEG_INFINITY)];
    for (n, value) in poisoned {
        tokens[n].x[31] = value;
    }
    let got = run(&mut gpu, &model, &tokens, precision, true);
    for n in 0..tokens.len() {
        if poisoned.iter().any(|(p, _)| *p == n) {
            assert!(
                got.outputs[n].iter().all(|v| !v.is_finite()),
                "token {n} stayed finite"
            );
        } else {
            assert!(row(&got, n) == row(&clean, n), "token {n} changed");
        }
    }
}

#[test]
#[ignore = "requires accessible ROCm ordinal and /dev/kfd"]
fn qwen4_precise_experts_give_the_exact_bits_after_fast_was_used() {
    let mut gpu = open_gpu();
    let model = model(&mut gpu);
    let precision = ActivationPrecision::Bf16;
    let tokens: Vec<_> = (0..96).map(token).collect();
    assert_eq!(gpu.linear_arithmetic(), LinearArithmetic::Precise);
    let exact = run(&mut gpu, &model, &tokens, precision, false);
    gpu.set_linear_arithmetic(LinearArithmetic::Fast);
    let fast = run(&mut gpu, &model, &tokens, precision, true);
    gpu.set_linear_arithmetic(LinearArithmetic::Precise);
    let again = run(&mut gpu, &model, &tokens, precision, false);
    for n in 0..tokens.len() {
        assert!(row(&again, n) == row(&exact, n), "token {n} is not exact");
    }
    assert!(
        (0..tokens.len()).any(|n| row(&fast, n) != row(&exact, n)),
        "the fast kernels did not run"
    );
}
