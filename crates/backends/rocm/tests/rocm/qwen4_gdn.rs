use super::qwen4_support::*;
use atlas_backend::*;
use atlas_core::{ActivationPrecision, StoredDType};
use atlas_testkit::ok;

struct Case {
    key_heads: u64,
    value_heads: u64,
    key_dim: u64,
    value_dim: u64,
    kernel: u64,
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

/// Five consecutive tokens through one layer; returns the outputs of every
/// token followed by the final conv tail and recurrent state.
fn run<B: Dev + GatedDeltaNetExecutionBackend>(b: &mut B, c: &Case) -> Vec<Vec<f32>> {
    let (kh, vh, kd, vd, kernel) = (c.key_heads, c.value_heads, c.key_dim, c.value_dim, c.kernel);
    let channels = (2 * kh * kd + vh * vd) as usize;
    let element = if c.dtype == StoredDType::F32 { 4 } else { 2 };
    let g = ok(GatedDeltaNetGeometry::new(
        kh,
        vh,
        kd,
        vd,
        kernel,
        1e-6,
        1e-6,
        c.precision,
        c.dtype,
    ));
    let conv = upload(b, &pack(&lcg(1, channels * kernel as usize, 0.7), c.dtype));
    let a_log = upload(b, &pack(&lcg(2, vh as usize, 1.0), c.dtype));
    let dt_bias = upload(b, &pack(&lcg(3, vh as usize, 1.0), c.dtype));
    let norm = upload(b, &pack(&lcg(4, vd as usize, 1.0), c.dtype));
    let conv_bytes = (channels as u64) * (kernel - 1) * 4;
    let state_bytes = vh * kd * vd * 4;
    let mut conv_state = zeros(b, conv_bytes);
    let mut recurrent = zeros(b, state_bytes);
    let mut outputs = Vec::new();
    for token in 0..5_u64 {
        let qkv = upload(b, &f32_bytes(&lcg(10 + token, channels, 2.0)));
        let z = upload(b, &f32_bytes(&lcg(20 + token, (vh * vd) as usize, 2.0)));
        let beta = upload(b, &f32_bytes(&lcg(30 + token, vh as usize, 2.0)));
        let alpha = upload(b, &f32_bytes(&lcg(40 + token, vh as usize, 2.0)));
        let mut out = zeros(b, vh * vd * 4);
        ok(b.execute_gated_delta_net(
            GatedDeltaNetInputs {
                qkv: view(&qkv, channels as u64 * 4),
                z: view(&z, vh * vd * 4),
                beta: view(&beta, vh * 4),
                alpha: view(&alpha, vh * 4),
            },
            GatedDeltaNetWeights {
                conv: view(&conv, channels as u64 * kernel * element),
                a_log: view(&a_log, vh * element),
                dt_bias: view(&dt_bias, vh * element),
                norm: view(&norm, vd * element),
            },
            g,
            GatedDeltaNetState {
                conv: view_mut(&mut conv_state, conv_bytes),
                recurrent: view_mut(&mut recurrent, state_bytes),
            },
            view_mut(&mut out, vh * vd * 4),
        ));
        outputs.push(read_f32(b, &out, (vh * vd) as usize));
    }
    outputs.push(read_f32(b, &conv_state, (conv_bytes / 4) as usize));
    outputs.push(read_f32(b, &recurrent, (state_bytes / 4) as usize));
    outputs
}

#[test]
#[ignore = "requires an accessible ROCm device and /dev/kfd"]
fn rocm_gated_delta_net_matches_the_cpu_reference() {
    let mut gpu = open_gpu();
    let mut cpu = open_cpu();
    for (key_heads, value_heads, key_dim, value_dim, kernel) in [
        (2_u64, 4_u64, 8_u64, 12_u64, 4_u64),
        (3, 3, 17, 29, 2),
        (16, 32, 128, 128, 4),
    ] {
        for dtype in [StoredDType::F32, StoredDType::Bf16] {
            for precision in [ActivationPrecision::Bf16, ActivationPrecision::F32] {
                let case = Case {
                    key_heads,
                    value_heads,
                    key_dim,
                    value_dim,
                    kernel,
                    dtype,
                    precision,
                };
                let g = run(&mut gpu, &case);
                let c = run(&mut cpu, &case);
                for (index, (gv, cv)) in g.iter().zip(&c).enumerate() {
                    let tag = format!(
                        "gdn {key_heads}/{value_heads}x{key_dim}x{value_dim} k{kernel} {dtype:?} {precision:?} #{index}"
                    );
                    let d = diff(&tag, gv, cv);
                    // exp, log1p and sigmoid are the only operations that may differ.
                    assert!(d.max_abs <= 1e-4, "{tag}");
                }
            }
        }
    }
}
