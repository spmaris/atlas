//! Gated DeltaNet over several tokens in one call equals one call per token, bit for bit.

use super::qwen4_support::*;
use atlas_backend::*;
use atlas_core::{ActivationPrecision, StoredDType};
use atlas_testkit::ok;

fn pack(values: &[f32], dtype: StoredDType) -> Vec<u8> {
    if dtype == StoredDType::F32 {
        f32_bytes(values)
    } else {
        bf16_bytes(values)
    }
}

/// `tokens` tokens through one layer, together or one per call; returns every
/// token's output followed by the final conv tail and recurrent state.
fn run<B: Dev + GatedDeltaNetExecutionBackend>(
    b: &mut B,
    (kh, vh, kd, vd, kernel): (u64, u64, u64, u64, u64),
    dtype: StoredDType,
    tokens: u64,
    together: bool,
) -> Vec<Vec<f32>> {
    let channels = 2 * kh * kd + vh * vd;
    let element = if dtype == StoredDType::F32 { 4 } else { 2 };
    let g = ok(GatedDeltaNetGeometry::new(
        kh,
        vh,
        kd,
        vd,
        kernel,
        1e-6,
        1e-6,
        ActivationPrecision::Bf16,
        dtype,
    ));
    let conv = upload(b, &pack(&lcg(1, (channels * kernel) as usize, 0.7), dtype));
    let a_log = upload(b, &pack(&lcg(2, vh as usize, 1.0), dtype));
    let dt_bias = upload(b, &pack(&lcg(3, vh as usize, 1.0), dtype));
    let norm = upload(b, &pack(&lcg(4, vd as usize, 1.0), dtype));
    let weights = GatedDeltaNetWeights {
        conv: view(&conv, channels * kernel * element),
        a_log: view(&a_log, vh * element),
        dt_bias: view(&dt_bias, vh * element),
        norm: view(&norm, vd * element),
    };
    let conv_bytes = channels * (kernel - 1) * 4;
    let state_bytes = vh * kd * vd * 4;
    let mut conv_state = upload(b, &f32_bytes(&lcg(5, (conv_bytes / 4) as usize, 1.0)));
    let mut recurrent = upload(b, &f32_bytes(&lcg(6, (state_bytes / 4) as usize, 0.1)));
    let width = vh * vd;
    let mut acts = Vec::new();
    for t in 0..tokens {
        acts.push([
            upload(b, &f32_bytes(&lcg(10 + t, channels as usize, 2.0))),
            upload(b, &f32_bytes(&lcg(1000 + t, width as usize, 2.0))),
            upload(b, &f32_bytes(&lcg(2000 + t, vh as usize, 2.0))),
            upload(b, &f32_bytes(&lcg(3000 + t, vh as usize, 2.0))),
        ]);
    }
    let mut outs: Vec<_> = (0..tokens).map(|_| zeros(b, width * 4)).collect();
    {
        let inputs: Vec<_> = acts
            .iter()
            .map(|[qkv, z, beta, alpha]| GatedDeltaNetInputs {
                qkv: view(qkv, channels * 4),
                z: view(z, width * 4),
                beta: view(beta, vh * 4),
                alpha: view(alpha, vh * 4),
            })
            .collect();
        let mut views: Vec<_> = outs.iter_mut().map(|o| view_mut(o, width * 4)).collect();
        let mut state = GatedDeltaNetState {
            conv: view_mut(&mut conv_state, conv_bytes),
            recurrent: view_mut(&mut recurrent, state_bytes),
        };
        if together {
            ok(b.execute_gated_delta_net_rows(&inputs, &weights, g, &mut state, &mut views));
        } else {
            for (input, out) in inputs.iter().zip(views.iter_mut()) {
                ok(b.execute_gated_delta_net(
                    input.reborrow(),
                    weights.reborrow(),
                    g,
                    state.reborrow(),
                    out.reborrow(),
                ));
            }
        }
    }
    let mut got: Vec<_> = outs
        .iter()
        .map(|o| read_f32(b, o, width as usize))
        .collect();
    got.push(read_f32(b, &conv_state, (conv_bytes / 4) as usize));
    got.push(read_f32(b, &recurrent, (state_bytes / 4) as usize));
    got
}

#[test]
#[ignore = "requires an accessible ROCm device and /dev/kfd"]
fn rocm_gated_delta_net_rows_equal_one_call_per_token() {
    // One-token calls and chunks over one launch table engage the early gate.
    let _count = early_gate_count();
    let mut gpu = open_gpu();
    for shape in [(2, 4, 8, 12, 4), (3, 3, 17, 29, 2), (16, 32, 128, 128, 4)] {
        for dtype in [StoredDType::Bf16, StoredDType::F32] {
            // Both sides of the chunk stages' smallest and largest launches.
            let long: &[u64] = if shape.2 == 128 {
                &[37, 64, 129, 512, 515]
            } else {
                &[]
            };
            for &tokens in [1, 2, 3, 4, 7, 16, 19].iter().chain(long) {
                let got = run(&mut gpu, shape, dtype, tokens, true);
                let want = run(&mut gpu, shape, dtype, tokens, false);
                assert_eq!(got.len(), want.len());
                for (k, (g, w)) in got.iter().zip(&want).enumerate() {
                    let name = format!("{shape:?} {dtype:?} x{tokens} [{k}]");
                    let d = diff(&name, g, w);
                    assert_eq!(d.exact, d.total, "{name}");
                }
            }
        }
    }
}
