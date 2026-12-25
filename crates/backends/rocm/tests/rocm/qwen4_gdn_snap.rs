//! Gated DeltaNet rows with per-row state snapshots: outputs and final state
//! equal the plain rows call, and snapshot `k` equals the state rows `0..=k`
//! leave alone, bit for bit.

use super::qwen4_support::*;
use atlas_backend::*;
use atlas_core::{ActivationPrecision, RecurrenceArithmetic, StoredDType};
use atlas_testkit::ok;

type Shape = (u64, u64, u64, u64, u64);

fn pack(values: &[f32], dtype: StoredDType) -> Vec<u8> {
    if dtype == StoredDType::F32 {
        f32_bytes(values)
    } else {
        bf16_bytes(values)
    }
}

/// Every row's output, then the final conv tail and recurrent state, then the
/// conv tail and recurrent state of each snapshot (none unless `snap`).
fn run<B: Dev + GatedDeltaNetExecutionBackend + DeviceCopyExecutionBackend>(
    b: &mut B,
    (kh, vh, kd, vd, kernel): Shape,
    dtype: StoredDType,
    tokens: u64,
    snap: bool,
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
    // A state that is not zero, so the snapshots carry history.
    let mut conv_state = upload(b, &f32_bytes(&lcg(5, (conv_bytes / 4) as usize, 1.0)));
    let mut recurrent = upload(b, &f32_bytes(&lcg(6, (state_bytes / 4) as usize, 0.3)));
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
    // Snapshot buffers start as noise, so a missed store shows.
    let mut snaps: Vec<_> = (0..tokens.saturating_sub(1))
        .map(|t| {
            [
                upload(
                    b,
                    &f32_bytes(&lcg(7000 + t, (conv_bytes / 4) as usize, 9.0)),
                ),
                upload(
                    b,
                    &f32_bytes(&lcg(8000 + t, (state_bytes / 4) as usize, 9.0)),
                ),
            ]
        })
        .collect();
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
        if snap {
            let mut snapshots: Vec<_> = snaps
                .iter_mut()
                .map(|[c, r]| {
                    Some(GatedDeltaNetState {
                        conv: view_mut(c, conv_bytes),
                        recurrent: view_mut(r, state_bytes),
                    })
                })
                .collect();
            snapshots.push(None);
            ok(b.execute_gated_delta_net_rows_snapshots(
                &inputs,
                &weights,
                g,
                &mut state,
                &mut views,
                &mut snapshots,
            ));
        } else {
            ok(b.execute_gated_delta_net_rows(&inputs, &weights, g, &mut state, &mut views));
        }
    }
    let mut got: Vec<_> = outs
        .iter()
        .map(|o| read_f32(b, o, width as usize))
        .collect();
    got.push(read_f32(b, &conv_state, (conv_bytes / 4) as usize));
    got.push(read_f32(b, &recurrent, (state_bytes / 4) as usize));
    if snap {
        for [c, r] in &snaps {
            got.push(read_f32(b, c, (conv_bytes / 4) as usize));
            got.push(read_f32(b, r, (state_bytes / 4) as usize));
        }
    }
    got
}

fn same(name: &str, got: &[f32], want: &[f32]) {
    let d = diff(name, got, want);
    assert_eq!(d.exact, d.total, "{name}");
}

#[test]
#[ignore = "requires an accessible ROCm device and /dev/kfd"]
fn rocm_gated_delta_net_row_snapshots_equal_the_state_after_each_row() {
    let mut gpu = open_gpu();
    for arithmetic in [RecurrenceArithmetic::Ordered, RecurrenceArithmetic::Fused] {
        gpu.set_recurrence_arithmetic(arithmetic);
        check_snapshots(&mut gpu);
    }
}

fn check_snapshots(gpu: &mut atlas_backend_rocm::RocmDeviceMemory) {
    // Uncached key dims, then the cached key_dim 128.
    let shapes = [
        (2, 4, 8, 12, 4),
        (3, 3, 17, 29, 2),
        (2, 4, 128, 64, 4),
        (16, 32, 128, 128, 4),
    ];
    for shape in shapes {
        for dtype in [StoredDType::Bf16, StoredDType::F32] {
            for tokens in [2u64, 4, 19] {
                let got = run(gpu, shape, dtype, tokens, true);
                let want = run(gpu, shape, dtype, tokens, false);
                let live = want.len();
                assert_eq!(got.len(), live + 2 * (tokens as usize - 1));
                for (k, (g, w)) in got.iter().zip(&want).enumerate() {
                    same(&format!("{shape:?} {dtype:?} x{tokens} [{k}]"), g, w);
                }
                for k in 0..tokens - 1 {
                    let alone = run(gpu, shape, dtype, k + 1, false);
                    let at = live + 2 * k as usize;
                    let name = format!("{shape:?} {dtype:?} x{tokens} snapshot {k}");
                    same(&format!("{name} conv"), &got[at], &alone[alone.len() - 2]);
                    same(
                        &format!("{name} recurrent"),
                        &got[at + 1],
                        &alone[alone.len() - 1],
                    );
                }
            }
        }
    }
}
