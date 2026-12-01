#![cfg(feature = "rocm")]
#[path = "../../atlas-backend-cpu/tests/support/block_scaled_fp8.rs"]
mod fp8_support;
#[path = "../../atlas-backend-cpu/tests/support/quantization.rs"]
mod support;

use atlas_backend::*;
use atlas_backend_cpu::*;
use atlas_backend_rocm::*;
use support::*;

fn rocm() -> RocmDeviceMemory {
    let ordinal = std::env::var("ATLAS_ROCM_TEST_ORDINAL")
        .map(|s| ok(s.parse()))
        .unwrap_or(0);
    let device = ok(select_device(
        &ok(RocmBackend::new().enumerate_devices()),
        DeviceSelection::Exact(DeviceId::new(BackendKind::Rocm, ordinal)),
    ));
    println!(
        "Atlas DeviceId={:?} ROCm ordinal={ordinal} device={} architecture={}",
        device.id(),
        device.name(),
        device.architecture().unwrap_or("unknown")
    );
    ok(RocmDeviceMemory::open(device))
}

fn cpu() -> ReferenceDeviceMemory {
    ReferenceDeviceMemory::new()
}

fn compare(label: &str, actual: &[f32], expected: &[f32]) -> usize {
    assert_eq!(actual.len(), expected.len(), "{label}");
    let mut mismatches = 0;
    for (index, (a, e)) in actual.iter().zip(expected).enumerate() {
        if a.to_bits() != e.to_bits() && !(a.is_nan() && e.is_nan()) {
            mismatches += 1;
            if mismatches <= 8 {
                println!(
                    "MISMATCH {label}[{index}]: rocm {a:e} ({:#x}) cpu {e:e} ({:#x})",
                    a.to_bits(),
                    e.to_bits()
                );
            }
        }
    }
    println!("{label}: {} values, {mismatches} mismatches", actual.len());
    mismatches
}

#[test]
#[ignore = "requires ROCm ordinal 0 and /dev/kfd"]
fn rocm_bf16_rounding_is_bit_identical_to_the_cpu_reference() {
    let mut gpu = rocm();
    let input = bf16_probe_values();
    let expected = run_round(&mut cpu(), &input);
    let actual = run_round(&mut gpu, &input);
    assert_eq!(compare("bf16", &actual, &expected), 0);
    let oracle: Vec<f32> = input.iter().map(|v| oracle_bf16(*v)).collect();
    assert_eq!(compare("bf16 vs oracle", &actual, &oracle), 0);
}

#[test]
#[ignore = "requires ROCm ordinal 0 and /dev/kfd"]
fn rocm_activation_quantization_is_bit_identical_to_the_cpu_reference() {
    let mut gpu = rocm();
    let mut mismatches = 0;
    for chunk in encode_probe_values().chunks(127) {
        let block = unit_scale_block(chunk);
        let expected = run_act_quant(&mut cpu(), &block, 128);
        mismatches += compare(
            "encode probes",
            &run_act_quant(&mut gpu, &block, 128),
            &expected,
        );
    }
    let mut special = vec![];
    let mut zeros = vec![0.0_f32; 128];
    special.push(zeros.clone());
    zeros.iter_mut().for_each(|v| *v = 1e-9);
    special.push(zeros);
    let mut nan = vec![1.0_f32; 128];
    nan[3] = f32::NAN;
    special.push(nan);
    special.push(vec![f32::NAN; 128]);
    let mut inf = vec![1.0_f32; 128];
    inf[0] = f32::INFINITY;
    special.push(inf);
    let mut neg_inf = vec![-2.0_f32; 128];
    neg_inf[9] = f32::NEG_INFINITY;
    special.push(neg_inf);
    for amax in [
        448.0_f32,
        449.0,
        896.0,
        f32::from_bits(448.0_f32.to_bits() + 1),
        f32::MAX,
        3.0,
        -3.0,
        1.0,
    ] {
        let mut block = vec![0.0_f32; 128];
        block[0] = amax;
        special.push(block);
    }
    for block in &special {
        let expected = run_act_quant(&mut cpu(), block, 128);
        mismatches += compare(
            "special blocks",
            &run_act_quant(&mut gpu, block, 128),
            &expected,
        );
    }
    for (seed, amplitude) in [
        (1_u64, 1e-6_f32),
        (2, 1e-3),
        (3, 0.5),
        (4, 3.0),
        (5, 700.0),
        (6, 3e5),
    ] {
        for block in [32_u64, 64, 128] {
            let x = values(seed * 31 + block, 4096, amplitude);
            let expected = run_act_quant(&mut cpu(), &x, block);
            mismatches += compare(
                &format!("random seed {seed} block {block}"),
                &run_act_quant(&mut gpu, &x, block),
                &expected,
            );
        }
    }
    assert_eq!(
        mismatches, 0,
        "ROCm must be bit-identical to the CPU reference"
    );
}

#[test]
#[ignore = "requires ROCm ordinal 0 and /dev/kfd"]
fn rocm_kv_fake_quantization_is_bit_identical_to_the_cpu_reference() {
    let mut gpu = rocm();
    let mut mismatches = 0;
    for (seed, amplitude) in [(11_u64, 1e-3_f32), (12, 1.0), (13, 40.0), (14, 5e4)] {
        let x = values(seed, 448 * 4, amplitude);
        mismatches += compare(
            &format!("fake seed {seed}"),
            &run_fake_quant(&mut gpu, &x, 64),
            &run_fake_quant(&mut cpu(), &x, 64),
        );
    }
    let mut x = values(15, 128, 2.0);
    x[5] = f32::NAN;
    x[70] = f32::INFINITY;
    mismatches += compare(
        "fake non-finite",
        &run_fake_quant(&mut gpu, &x, 64),
        &run_fake_quant(&mut cpu(), &x, 64),
    );
    assert_eq!(
        mismatches, 0,
        "ROCm must be bit-identical to the CPU reference"
    );
}

#[test]
#[ignore = "requires ROCm ordinal 0 and /dev/kfd"]
fn rocm_activation_scaled_fp8_is_bit_identical_to_the_cpu_reference() {
    let mut gpu = rocm();
    let mut mismatches = 0;
    let two_100 = 2.0_f32.powi(100);
    for (x, scales, codes, ws, cols, rows) in [
        (
            vec![two_100],
            vec![two_100],
            vec![0x38_u8],
            vec![127 - 100],
            1_u64,
            1_u64,
        ),
        (
            vec![1.0; 256],
            vec![1.0, 2.0],
            vec![0x38; 256],
            vec![127, 127],
            256,
            1,
        ),
    ] {
        mismatches += compare(
            "fp8 literal",
            &run_fp8(&mut gpu, &x, Some(&scales), &codes, &ws, cols, rows),
            &run_fp8(&mut cpu(), &x, Some(&scales), &codes, &ws, cols, rows),
        );
    }
    for (seed, cols, rows) in [
        (31_u64, 256_u64, 130_u64),
        (32, 384, 129),
        (33, 128, 7),
        (34, 1024, 300),
    ] {
        let x = values(seed, cols as usize, 5.0);
        let quantised = oracle_act_quant(&x, 128);
        let (decoded, scales) = quantised.split_at(cols as usize);
        let codes: Vec<u8> = (0..cols * rows)
            .map(|i| {
                let code = ((i * 37 + seed) % 255) as u8;
                if code & 0x7f == 0x7f { 0x38 } else { code }
            })
            .collect();
        let ws: Vec<u8> = (0..rows.div_ceil(128) * cols.div_ceil(128))
            .map(|i| 120 + (i % 12) as u8)
            .collect();
        mismatches += compare(
            &format!("fp8 seed {seed}"),
            &run_fp8(&mut gpu, decoded, Some(scales), &codes, &ws, cols, rows),
            &run_fp8(&mut cpu(), decoded, Some(scales), &codes, &ws, cols, rows),
        );
    }
    for fixture in fp8_support::all_fixtures() {
        mismatches += compare(
            &fixture.name,
            &run_fp8(
                &mut gpu,
                &fixture.x,
                None,
                &fixture.codes,
                &fixture.scales,
                fixture.in_features,
                fixture.out_features,
            ),
            &run_fp8(
                &mut cpu(),
                &fixture.x,
                None,
                &fixture.codes,
                &fixture.scales,
                fixture.in_features,
                fixture.out_features,
            ),
        );
    }
    assert_eq!(
        mismatches, 0,
        "ROCm must be bit-identical to the CPU reference"
    );
}

#[test]
#[ignore = "requires ROCm ordinal 0 and /dev/kfd"]
fn rocm_activation_scaled_fp4_is_bit_identical_to_the_cpu_reference() {
    let mut gpu = rocm();
    let mut mismatches = 0;
    let two_100 = 2.0_f32.powi(100);
    let mut x = vec![0.0; 32];
    x[0] = two_100;
    let mut packed = vec![0_u8; 16];
    packed[0] = 0x02;
    mismatches += compare(
        "fp4 overflow order",
        &run_f4(
            &mut gpu,
            &x,
            Some((&[two_100], 32)),
            &packed,
            &[127 - 100],
            32,
            1,
        ),
        &run_f4(
            &mut cpu(),
            &x,
            Some((&[two_100], 32)),
            &packed,
            &[127 - 100],
            32,
            1,
        ),
    );
    for (seed, cols, rows, block) in [
        (51_u64, 256_u64, 6_u64, 128_u64),
        (52, 512, 3, 128),
        (53, 128, 9, 64),
        (54, 4096, 40, 128),
        (55, 256, 5, 32),
    ] {
        let x = values(seed, cols as usize, 4.0);
        let quantised = oracle_act_quant(&x, block as usize);
        let (decoded, scales) = quantised.split_at(cols as usize);
        let packed: Vec<u8> = (0..cols / 2 * rows)
            .map(|i| (i * 73 + seed) as u8)
            .collect();
        let ws: Vec<u8> = (0..rows * cols / 32).map(|i| 122 + (i % 9) as u8).collect();
        mismatches += compare(
            &format!("fp4 seed {seed}"),
            &run_f4(
                &mut gpu,
                decoded,
                Some((scales, block)),
                &packed,
                &ws,
                cols,
                rows,
            ),
            &run_f4(
                &mut cpu(),
                decoded,
                Some((scales, block)),
                &packed,
                &ws,
                cols,
                rows,
            ),
        );
    }
    for (seed, cols, rows) in [
        (41_u64, 34_u64, 3_u64),
        (42, 256, 5),
        (43, 130, 2),
        (44, 4096, 4),
    ] {
        let x = values(seed, cols as usize, 2.0);
        let packed: Vec<u8> = (0..cols / 2 * rows)
            .map(|i| (i * 37 + seed) as u8)
            .collect();
        let ws: Vec<u8> = (0..rows * cols.div_ceil(32))
            .map(|i| 124 + (i % 6) as u8)
            .collect();
        mismatches += compare(
            &format!("fp4 plain seed {seed}"),
            &run_f4(&mut gpu, &x, None, &packed, &ws, cols, rows),
            &run_f4(&mut cpu(), &x, None, &packed, &ws, cols, rows),
        );
    }
    assert_eq!(
        mismatches, 0,
        "ROCm must be bit-identical to the CPU reference"
    );
}

#[test]
#[ignore = "requires ROCm ordinal 0 and /dev/kfd"]
fn rocm_weightless_rms_bf16_mode_is_bit_identical_to_the_cpu_reference() {
    let mut gpu = rocm();
    let mut mismatches = 0;
    for (seed, features, rows, amplitude) in [
        (61_u64, 512_u64, 4_u64, 3.0_f32),
        (62, 128, 2, 0.01),
        (63, 130, 3, 60.0),
        (64, 512, 64, 40.0),
    ] {
        let x: Vec<f32> = values(seed, (features * rows) as usize, amplitude)
            .into_iter()
            .map(oracle_bf16)
            .collect();
        mismatches += compare(
            &format!("rms bf16 seed {seed}"),
            &run_rms(&mut gpu, &x, rows, features, 1e-6, true),
            &run_rms(&mut cpu(), &x, rows, features, 1e-6, true),
        );
        mismatches += compare(
            &format!("rms plain seed {seed}"),
            &run_rms(&mut gpu, &x, rows, features, 1e-6, false),
            &run_rms(&mut cpu(), &x, rows, features, 1e-6, false),
        );
    }
    assert_eq!(
        mismatches, 0,
        "ROCm must be bit-identical to the CPU reference"
    );
}

#[test]
#[ignore = "requires ROCm ordinal 0 and /dev/kfd"]
fn rocm_sink_attention_bf16_mode_stays_within_the_repository_tolerance() {
    let mut gpu = rocm();
    let mut max_abs = 0.0_f32;
    let mut mismatches = 0;
    let mut total = 0;
    for (seed, heads, head_dim, keys) in [
        (71_u64, 3_u64, 64_u64, 1_u64),
        (72, 2, 32, 4),
        (73, 4, 130, 3),
        (74, 64, 512, 1),
    ] {
        let q = values(seed, (heads * head_dim) as usize, 1.5);
        let k = values(seed + 100, (keys * head_dim) as usize, 1.5);
        let s = values(seed + 200, heads as usize, 1.0);
        let expected = run_sink(&mut cpu(), &q, &k, &s, heads, head_dim, true);
        let actual = run_sink(&mut gpu, &q, &k, &s, heads, head_dim, true);
        for (a, e) in actual.iter().zip(&expected) {
            total += 1;
            if a.to_bits() != e.to_bits() {
                mismatches += 1;
                max_abs = max_abs.max((a - e).abs());
            }
            // GPU `expf` may flip a BF16 rounding: one BF16 ulp is 2^-8 relative.
            assert!(
                (a - e).abs() <= 1e-5 * (1.0 + e.abs()) + e.abs() * 2.0_f32.powi(-7),
                "seed {seed}: rocm {a} cpu {e}"
            );
        }
        let plain_cpu = run_sink(&mut cpu(), &q, &k, &s, heads, head_dim, false);
        let plain_gpu = run_sink(&mut gpu, &q, &k, &s, heads, head_dim, false);
        for (a, e) in plain_gpu.iter().zip(&plain_cpu) {
            assert!(
                (a - e).abs() <= 1e-5 * (1.0 + e.abs()),
                "plain seed {seed}: {a} vs {e}"
            );
        }
    }
    println!("sink bf16: {total} values, {mismatches} bit mismatches, max abs {max_abs:e}");
}
