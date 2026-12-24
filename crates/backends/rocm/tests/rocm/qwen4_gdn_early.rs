//! The Gated DeltaNet early gate. A one-row GDN launched right after the mixed linear group that produces its
//! inputs loads its state column and conv tail before the group has finished. Over several steps (so state carries
//! from one step into the next) its outputs and states are bit-equal to the same steps on the ordinary full-wait
//! path, and the flow counter proves the early wait really was relaxed.
use super::qwen4_support::*;
use atlas_backend::*;
use atlas_core::{ActivationPrecision, StoredDType, Summation};
use atlas_testkit::ok;

const COLUMNS: u64 = 64;
const STEPS: u64 = 5;
/// Attempts to get every GDN after the first early. More than one runs only while none has.
const MAX_ATTEMPTS: usize = 64;

fn pack(values: &[f32], dtype: StoredDType) -> Vec<u8> {
    if dtype == StoredDType::F32 {
        f32_bytes(values)
    } else {
        bf16_bytes(values)
    }
}

/// How the steps are run.
#[derive(Clone, Copy, Debug)]
enum Mode {
    /// Each step: the mixed group (one launch), then that step's GDN as one row, straight after it; through the
    /// rows entry when `true`. This is where the early gate engages.
    Early(bool),
    /// Every step's in-projection (one grouped call per dtype), then all steps in one GDN rows call: the original
    /// kernel, waiting for everything before it.
    Together,
}

/// The GDN inputs of the steps in `acts` (qkv, z, beta, alpha per step).
fn gdn_inputs<B: Dev>(
    acts: &[Vec<B::Allocation>],
    (channels, width, vh): (u64, u64, u64),
) -> Vec<GatedDeltaNetInputs<'_, B::Allocation>> {
    acts.iter()
        .map(|a| GatedDeltaNetInputs {
            qkv: view(&a[0], channels * 4),
            z: view(&a[1], width * 4),
            beta: view(&a[2], vh * 4),
            alpha: view(&a[3], vh * 4),
        })
        .collect()
}

/// `STEPS` steps of in-projection (qkv and z in BF16, beta and alpha in F32) and one GDN token. Returns every step's
/// output followed by the final conv tail and recurrent state.
fn steps<B>(
    b: &mut B,
    (kh, vh, kd, vd, kernel): (u64, u64, u64, u64, u64),
    precision: ActivationPrecision,
    mode: Mode,
) -> Vec<Vec<f32>>
where
    B: Dev + SequentialLinearGroupBackend + GatedDeltaNetExecutionBackend + SummationOrderBackend,
{
    b.set_summation(Summation::Parallel);
    let channels = 2 * kh * kd + vh * vd;
    let width = vh * vd;
    let g = ok(GatedDeltaNetGeometry::new(
        kh,
        vh,
        kd,
        vd,
        kernel,
        1e-6,
        1e-6,
        precision,
        StoredDType::Bf16,
    ));
    let conv = upload(b, &bf16_bytes(&lcg(1, (channels * kernel) as usize, 0.7)));
    let a_log = upload(b, &bf16_bytes(&lcg(2, vh as usize, 1.0)));
    let dt_bias = upload(b, &bf16_bytes(&lcg(3, vh as usize, 1.0)));
    let norm = upload(b, &bf16_bytes(&lcg(4, vd as usize, 1.0)));
    // In-projection weights: part 0 (BF16) gives qkv and z, part 1 (F32) gives beta and alpha.
    let shapes = [
        (channels, StoredDType::Bf16),
        (width, StoredDType::Bf16),
        (vh, StoredDType::F32),
        (vh, StoredDType::F32),
    ];
    let projections: Vec<_> = shapes
        .iter()
        .enumerate()
        .map(|(i, &(r, dtype))| {
            let bytes = pack(&lcg(20 + i as u64, (r * COLUMNS) as usize, 0.2), dtype);
            (upload(b, &bytes), bytes.len() as u64)
        })
        .collect();
    let xs: Vec<_> = (0..STEPS)
        .map(|t| upload(b, &f32_bytes(&lcg(100 + t, COLUMNS as usize, 2.0))))
        .collect();
    let mut acts: Vec<Vec<_>> = (0..STEPS)
        .map(|_| shapes.iter().map(|&(r, _)| zeros(b, r * 4)).collect())
        .collect();
    let conv_bytes = channels * (kernel - 1) * 4;
    let state_bytes = vh * kd * vd * 4;
    let mut conv_state = zeros(b, conv_bytes);
    let mut recurrent = zeros(b, state_bytes);
    let mut outs: Vec<_> = (0..STEPS).map(|_| zeros(b, width * 4)).collect();
    let weights = GatedDeltaNetWeights {
        conv: view(&conv, channels * kernel * 2),
        a_log: view(&a_log, vh * 2),
        dt_bias: view(&dt_bias, vh * 2),
        norm: view(&norm, vd * 2),
    };
    for t in 0..STEPS as usize {
        {
            let mut segments: Vec<_> = projections
                .iter()
                .zip(&shapes)
                .zip(acts[t].iter_mut())
                .map(|(((w, len), &(r, _)), act)| SequentialLinearSegment {
                    weights: view(w, *len),
                    row_scales: None,
                    output_features: r,
                    output: view_mut(act, r * 4),
                })
                .collect();
            let (bf16_part, f32_part) = segments.split_at_mut(2);
            let launched = matches!(mode, Mode::Early(_))
                && ok(b.execute_sequential_linear_group_mixed(
                    view(&xs[t], COLUMNS * 4),
                    [
                        LinearGroupPart {
                            segments: bf16_part,
                            dtype: StoredDType::Bf16,
                        },
                        LinearGroupPart {
                            segments: f32_part,
                            dtype: StoredDType::F32,
                        },
                    ],
                    COLUMNS,
                    precision,
                    None,
                ));
            if !launched {
                for (part, dtype) in [(bf16_part, StoredDType::Bf16), (f32_part, StoredDType::F32)]
                {
                    ok(b.execute_sequential_linear_group(
                        view(&xs[t], COLUMNS * 4),
                        part,
                        COLUMNS,
                        dtype,
                        precision,
                    ));
                }
            }
        }
        if let Mode::Early(rows) = mode {
            let mut input = gdn_inputs::<B>(&acts[t..=t], (channels, width, vh));
            let mut state = GatedDeltaNetState {
                conv: view_mut(&mut conv_state, conv_bytes),
                recurrent: view_mut(&mut recurrent, state_bytes),
            };
            let out = view_mut(&mut outs[t], width * 4);
            if rows {
                ok(b.execute_gated_delta_net_rows(&input, &weights, g, &mut state, &mut [out]));
            } else {
                let Some(one) = input.pop() else {
                    unreachable!("one row");
                };
                ok(b.execute_gated_delta_net(one, weights.reborrow(), g, state, out));
            }
        }
    }
    if let Mode::Together = mode {
        let all = gdn_inputs::<B>(&acts, (channels, width, vh));
        let mut state = GatedDeltaNetState {
            conv: view_mut(&mut conv_state, conv_bytes),
            recurrent: view_mut(&mut recurrent, state_bytes),
        };
        let mut views: Vec<_> = outs.iter_mut().map(|o| view_mut(o, width * 4)).collect();
        ok(b.execute_gated_delta_net_rows(&all, &weights, g, &mut state, &mut views));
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
fn rocm_qwen4_gdn_early_gate_is_bit_identical_to_the_full_wait() {
    let _count = early_gate_count();
    let mut gpu = open_gpu();
    let mut cpu = open_cpu();
    // The cached key dimension (128) and an uncached one with a short conv.
    for shape in [(2, 4, 128, 128, 4), (3, 3, 17, 29, 2)] {
        for precision in [ActivationPrecision::F32, ActivationPrecision::Bf16] {
            for rows in [false, true] {
                let before = gpu.flow_early_gates_engaged();
                let late = steps(&mut gpu, shape, precision, Mode::Together);
                assert_eq!(
                    gpu.flow_early_gates_engaged(),
                    before,
                    "{shape:?} {precision:?}: the rows call went early"
                );
                // The flow state is per process and the test harness runs other tests on other threads: a launch of
                // theirs between a group and its GDN turns that GDN's early wait back into the full wait. Every attempt
                // must be bit-identical; at least one must have had every GDN after the first early (the first step's
                // group may go out ordered after the uploads).
                let mut most = 0;
                let mut early = Vec::new();
                for _ in 0..MAX_ATTEMPTS {
                    let before = gpu.flow_early_gates_engaged();
                    early = steps(&mut gpu, shape, precision, Mode::Early(rows));
                    let engaged = gpu.flow_early_gates_engaged() - before;
                    most = most.max(engaged);
                    for (k, (e, l)) in early.iter().zip(&late).enumerate() {
                        let name =
                            format!("{shape:?} {precision:?} rows={rows} engaged={engaged} [{k}]");
                        let d = diff(&name, e, l);
                        assert_eq!(d.exact, d.total, "{name}: early against full wait");
                    }
                    if engaged >= STEPS - 1 {
                        break;
                    }
                }
                assert!(
                    most >= STEPS - 1,
                    "{shape:?} {precision:?} rows={rows}: early gate engaged at most {most} times"
                );
                let reference = steps(&mut cpu, shape, precision, Mode::Early(rows));
                for (k, (e, c)) in early.iter().zip(&reference).enumerate() {
                    let name = format!("{shape:?} {precision:?} rows={rows} [{k}]");
                    // exp, log1p and sigmoid are the only operations that may differ from the CPU.
                    assert!(
                        diff(&name, e, c).max_abs <= 1e-4,
                        "{name}: against the CPU reference"
                    );
                }
            }
        }
    }
}
