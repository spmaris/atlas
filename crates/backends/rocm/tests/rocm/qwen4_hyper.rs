use super::qwen4_support::*;
use atlas_backend::*;
use atlas_core::{ActivationPrecision, StoredDType};
use atlas_testkit::ok;

struct Case {
    streams: u64,
    hidden: u64,
    rank: u64,
    dtype: StoredDType,
    precision: ActivationPrecision,
}

fn pack(values: &[f32], dtype: StoredDType) -> Vec<u8> {
    if dtype == StoredDType::F32 {
        f32_bytes(values)
    } else {
        bf16_bytes(values)
    }
}

/// Mix with inject, collapse, and combine; every output returned for comparison.
fn run<B: Dev + LowRankHyperConnectionExecutionBackend>(b: &mut B, c: &Case) -> [Vec<f32>; 4] {
    let width = (c.streams * c.hidden) as usize;
    let (s, h, r) = (c.streams as usize, c.hidden as usize, c.rank as usize);
    let element = if c.dtype == StoredDType::F32 { 4 } else { 2 };
    let g = ok(LowRankHyperGeometry::new(
        c.streams,
        c.hidden,
        c.rank,
        1e-6,
        c.precision,
        c.dtype,
    ));
    let x = upload(b, &f32_bytes(&lcg(1, width, 4.0)));
    let norm = upload(b, &pack(&lcg(2, width, 0.5), c.dtype));
    let down = upload(b, &pack(&lcg(3, r * width, 0.05), c.dtype));
    let up = upload(b, &pack(&lcg(4, width * r, 0.5), c.dtype));
    let inj = upload(b, &pack(&lcg(5, s * width, 0.05), c.dtype));
    let wb = (width * element) as u64;
    let weights = || LowRankHyperWeights {
        norm: view(&norm, wb),
        down: view(&down, (r * width * element) as u64),
        down_scale: None,
        up: view(&up, (width * r * element) as u64),
        up_scale: None,
    };
    let mut mixed = zeros(b, h as u64 * 4);
    let mut coefficients = zeros(b, s as u64 * 4);
    ok(b.execute_low_rank_hyper_mix(
        view(&x, width as u64 * 4),
        weights(),
        Some(HyperInject {
            weights: view(&inj, (s * width * element) as u64),
            output: view_mut(&mut coefficients, s as u64 * 4),
        }),
        g,
        view_mut(&mut mixed, h as u64 * 4),
    ));
    let mut collapsed = zeros(b, h as u64 * 4);
    ok(b.execute_low_rank_hyper_collapse(
        view(&x, width as u64 * 4),
        weights(),
        g,
        view_mut(&mut collapsed, h as u64 * 4),
    ));
    let mut combined = zeros(b, width as u64 * 4);
    ok(b.execute_low_rank_hyper_combine(
        view(&x, width as u64 * 4),
        view(&mixed, h as u64 * 4),
        view(&coefficients, s as u64 * 4),
        g,
        view_mut(&mut combined, width as u64 * 4),
    ));
    [
        read_f32(b, &mixed, h),
        read_f32(b, &coefficients, s),
        read_f32(b, &collapsed, h),
        read_f32(b, &combined, width),
    ]
}

#[test]
#[ignore = "requires an accessible ROCm device and /dev/kfd"]
fn rocm_low_rank_hyper_connection_matches_the_cpu_reference() {
    let mut gpu = open_gpu();
    let mut cpu = open_cpu();
    for (streams, hidden, rank) in [(4_u64, 37_u64, 5_u64), (2, 130, 16), (4, 2048, 256)] {
        for dtype in [StoredDType::F32, StoredDType::Bf16] {
            for precision in [ActivationPrecision::Bf16, ActivationPrecision::F32] {
                let case = Case {
                    streams,
                    hidden,
                    rank,
                    dtype,
                    precision,
                };
                let g = run(&mut gpu, &case);
                let c = run(&mut cpu, &case);
                for (index, name) in ["mixed", "inject", "collapse", "combine"]
                    .iter()
                    .enumerate()
                {
                    let tag =
                        format!("hyper {streams}x{hidden}x{rank} {dtype:?} {precision:?} {name}");
                    let d = diff(&tag, &g[index], &c[index]);
                    // Only the exponential inside sigmoid and silu may differ.
                    assert!(d.max_abs <= 1e-5 * (1.0 + 4.0), "{tag}");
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

/// The ROCm mix and inject outputs at the real Qwen4 shape (and one shape with a row tail) are pinned to the
/// bits the original one-thread-per-row kernels produced, so kernel restructuring cannot change a result.
#[test]
#[ignore = "requires an accessible ROCm device and /dev/kfd"]
fn rocm_low_rank_hyper_mix_bits_are_pinned() {
    let mut gpu = open_gpu();
    let mut found = Vec::new();
    for (streams, hidden, rank) in [(4_u64, 2048_u64, 256_u64), (3, 1000, 70)] {
        for dtype in [StoredDType::F32, StoredDType::Bf16] {
            for precision in [ActivationPrecision::Bf16, ActivationPrecision::F32] {
                let case = Case {
                    streams,
                    hidden,
                    rank,
                    dtype,
                    precision,
                };
                let out = run(&mut gpu, &case);
                found.push((fingerprint(&out[0]), fingerprint(&out[1])));
            }
        }
    }
    println!("mix fingerprints: {found:?}");
    assert_eq!(found, PINNED_MIX_FINGERPRINTS.to_vec());
}

const PINNED_MIX_FINGERPRINTS: [(u64, u64); 8] = [
    (9571686388899169061, 15090180228246606837),
    (16847078310217809320, 3876892462749803443),
    (9571686388899169061, 15090180228246606837),
    (16847078310217809320, 3876892462749803443),
    (5044078463121073989, 11051110419588984759),
    (2501131871939761955, 6805496146157988665),
    (5044078463121073989, 11051110419588984759),
    (2501131871939761955, 6805496146157988665),
];
