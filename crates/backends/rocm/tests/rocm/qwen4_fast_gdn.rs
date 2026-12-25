//! The gated DeltaNet in `RecurrenceArithmetic::Fused`: against the host formula,
//! the same bits wherever a chunk is split and for a stream alone or among others, NaN and infinity
//! confined to their key head and to the tokens after them, guard bytes, and the
//! exact bits under `Ordered`.

use super::qwen4_support::*;
use atlas_backend::*;
use atlas_backend_rocm::RocmDeviceMemory;
use atlas_core::{ActivationPrecision, RecurrenceArithmetic, StoredDType};
use atlas_testkit::ok;

const KEY_HEADS: usize = 4;
const VALUE_HEADS: usize = 8;
const DIM: usize = 128;
const KERNEL: usize = 4;
const KEY_WIDTH: usize = KEY_HEADS * DIM;
const WIDTH: usize = VALUE_HEADS * DIM;
const CHANNELS: usize = 2 * KEY_WIDTH + WIDTH;
const EPSILON: f32 = 1e-6;
const GUARD: u64 = 256;
const FILL: u8 = 0xab;

struct Token {
    qkv: Vec<f32>,
    z: Vec<f32>,
    beta: Vec<f32>,
    alpha: Vec<f32>,
}

fn tokens(count: u64) -> Vec<Token> {
    (0..count)
        .map(|t| Token {
            qkv: lcg(10 + t, CHANNELS, 2.0),
            z: lcg(1000 + t, WIDTH, 2.0),
            beta: lcg(2000 + t, VALUE_HEADS, 2.0),
            alpha: lcg(3000 + t, VALUE_HEADS, 2.0),
        })
        .collect()
}

struct Layer {
    conv: Vec<f32>,
    a_log: Vec<f32>,
    dt_bias: Vec<f32>,
    norm: Vec<f32>,
    tail: Vec<f32>,
    state: Vec<f32>,
}

fn layer() -> Layer {
    Layer {
        conv: lcg(1, CHANNELS * KERNEL, 0.7),
        a_log: lcg(2, VALUE_HEADS, 1.0),
        // A slow decay, so that old tokens still count.
        dt_bias: lcg(3, VALUE_HEADS, 1.0).iter().map(|b| b - 5.0).collect(),
        norm: lcg(4, DIM, 1.0),
        tail: lcg(5, CHANNELS * (KERNEL - 1), 1.0),
        state: lcg(6, VALUE_HEADS * DIM * DIM, 0.1),
    }
}

/// Outputs of every token, the conv tail and the recurrent state.
struct Run {
    outputs: Vec<Vec<f32>>,
    tail: Vec<f32>,
    state: Vec<f32>,
}

fn guarded(
    gpu: &mut RocmDeviceMemory,
    a: &<RocmDeviceMemory as DeviceMemoryBackend>::Allocation,
    count: usize,
) -> Vec<f32> {
    ok(gpu.wait());
    let length = count as u64 * 4;
    let bytes = gpu.read(a, length + 2 * GUARD);
    let (head, rest) = bytes.split_at(GUARD as usize);
    let (body, tail) = rest.split_at(length as usize);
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

fn with_guards(
    gpu: &mut RocmDeviceMemory,
    values: &[f32],
) -> <RocmDeviceMemory as DeviceMemoryBackend>::Allocation {
    let guard = [FILL; GUARD as usize];
    let bytes = [guard.as_slice(), &f32_bytes(values), &guard].concat();
    upload(gpu, &bytes)
}

/// The tokens in one call per entry of `calls`.
fn run(
    gpu: &mut RocmDeviceMemory,
    layer: &Layer,
    tokens: &[Token],
    calls: &[usize],
    precision: ActivationPrecision,
) -> Run {
    assert_eq!(calls.iter().sum::<usize>(), tokens.len());
    let geometry = ok(GatedDeltaNetGeometry::new(
        KEY_HEADS as u64,
        VALUE_HEADS as u64,
        DIM as u64,
        DIM as u64,
        KERNEL as u64,
        EPSILON,
        EPSILON,
        precision,
        StoredDType::F32,
    ));
    let parameters = [&layer.conv, &layer.a_log, &layer.dt_bias, &layer.norm]
        .map(|p| upload(gpu, &f32_bytes(p)));
    let [conv, a_log, dt_bias, norm] = &parameters;
    let weights = GatedDeltaNetWeights {
        conv: view(conv, layer.conv.len() as u64 * 4),
        a_log: view(a_log, layer.a_log.len() as u64 * 4),
        dt_bias: view(dt_bias, layer.dt_bias.len() as u64 * 4),
        norm: view(norm, layer.norm.len() as u64 * 4),
    };
    let mut tail = with_guards(gpu, &layer.tail);
    let mut recurrent = with_guards(gpu, &layer.state);
    let mut outputs = Vec::new();
    let mut inputs = Vec::new();
    for token in tokens {
        inputs.push(
            [&token.qkv, &token.z, &token.beta, &token.alpha].map(|x| upload(gpu, &f32_bytes(x))),
        );
        outputs.push(with_guards(gpu, &vec![0.0; WIDTH]));
    }
    let mut first = 0;
    for &count in calls {
        let range = first..first + count;
        let views: Vec<_> = inputs[range.clone()]
            .iter()
            .map(|[qkv, z, beta, alpha]| GatedDeltaNetInputs {
                qkv: view(qkv, CHANNELS as u64 * 4),
                z: view(z, WIDTH as u64 * 4),
                beta: view(beta, VALUE_HEADS as u64 * 4),
                alpha: view(alpha, VALUE_HEADS as u64 * 4),
            })
            .collect();
        let mut targets: Vec<_> = outputs[range]
            .iter_mut()
            .map(|o| ok(DeviceAllocationViewMut::new(o, GUARD, WIDTH as u64 * 4)))
            .collect();
        let mut state = GatedDeltaNetState {
            conv: ok(DeviceAllocationViewMut::new(
                &mut tail,
                GUARD,
                layer.tail.len() as u64 * 4,
            )),
            recurrent: ok(DeviceAllocationViewMut::new(
                &mut recurrent,
                GUARD,
                layer.state.len() as u64 * 4,
            )),
        };
        ok(gpu.execute_gated_delta_net_rows(&views, &weights, geometry, &mut state, &mut targets));
        first += count;
    }
    Run {
        outputs: outputs.iter().map(|o| guarded(gpu, o, WIDTH)).collect(),
        tail: guarded(gpu, &tail, layer.tail.len()),
        state: guarded(gpu, &recurrent, layer.state.len()),
    }
}

/// The definition in F64: outputs and final state.
fn host(layer: &Layer, tokens: &[Token]) -> (Vec<Vec<f64>>, Vec<f64>) {
    let sigmoid = |x: f64| 1.0 / (1.0 + (-x).exp());
    let mut state: Vec<f64> = layer.state.iter().map(|x| f64::from(*x)).collect();
    let mut outputs = Vec::new();
    for (t, token) in tokens.iter().enumerate() {
        let input = |channel: usize, tap: usize| {
            f64::from(if t + tap >= KERNEL - 1 {
                tokens[t + tap + 1 - KERNEL].qkv[channel]
            } else {
                layer.tail[channel * (KERNEL - 1) + t + tap]
            })
        };
        let mixed: Vec<f64> = (0..CHANNELS)
            .map(|c| {
                let x: f64 = (0..KERNEL)
                    .map(|tap| input(c, tap) * f64::from(layer.conv[c * KERNEL + tap]))
                    .sum();
                x * sigmoid(x)
            })
            .collect();
        let unit = |row: &[f64]| -> Vec<f64> {
            let length = (row.iter().map(|x| x * x).sum::<f64>() + f64::from(EPSILON)).sqrt();
            row.iter().map(|x| x / length).collect()
        };
        let mut output = vec![0.0; WIDTH];
        for h in 0..VALUE_HEADS {
            let key_head = h * KEY_HEADS / VALUE_HEADS * DIM;
            let q = unit(&mixed[key_head..key_head + DIM]);
            let k = unit(&mixed[KEY_WIDTH + key_head..KEY_WIDTH + key_head + DIM]);
            let v = &mixed[2 * KEY_WIDTH + h * DIM..2 * KEY_WIDTH + (h + 1) * DIM];
            let rate = (f64::from(token.alpha[h]) + f64::from(layer.dt_bias[h]))
                .exp()
                .ln_1p();
            let decay = (-f64::from(layer.a_log[h]).exp() * rate).exp();
            let beta = sigmoid(f64::from(token.beta[h]));
            let state = &mut state[h * DIM * DIM..(h + 1) * DIM * DIM];
            let mut raw = [0.0; DIM];
            for j in 0..DIM {
                let read: f64 = (0..DIM).map(|i| state[i * DIM + j] * decay * k[i]).sum();
                let delta = (v[j] - read) * beta;
                for i in 0..DIM {
                    let cell = &mut state[i * DIM + j];
                    *cell = *cell * decay + k[i] * delta;
                    raw[j] += *cell * q[i] / (DIM as f64).sqrt();
                }
            }
            let mean = raw.iter().map(|x| x * x).sum::<f64>() / DIM as f64;
            let scale = 1.0 / (mean + f64::from(EPSILON)).sqrt();
            for j in 0..DIM {
                let gate = sigmoid(f64::from(token.z[h * DIM + j]));
                output[h * DIM + j] = raw[j] * scale * f64::from(layer.norm[j]) * gate;
            }
        }
        outputs.push(output);
    }
    (outputs, state)
}

fn relative_rms(got: &[f32], want: &[f64]) -> f64 {
    assert_eq!(got.len(), want.len());
    let error: f64 = got
        .iter()
        .zip(want)
        .map(|(g, w)| (f64::from(*g) - w).powi(2))
        .sum();
    (error / want.iter().map(|w| w * w).sum::<f64>()).sqrt()
}

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|v| v.to_bits()).collect()
}

fn assert_same(name: &str, got: &Run, want: &Run) {
    for (t, (g, w)) in got.outputs.iter().zip(&want.outputs).enumerate() {
        assert_eq!(bits(g), bits(w), "{name}: output {t}");
    }
    assert_eq!(bits(&got.tail), bits(&want.tail), "{name}: conv tail");
    assert_eq!(bits(&got.state), bits(&want.state), "{name}: state");
}

#[test]
#[ignore = "requires an accessible ROCm device and /dev/kfd"]
fn rocm_fast_gated_delta_net_matches_the_host_formula() {
    // One-token calls and chunks over one launch table engage the early gate.
    let _count = early_gate_count();
    let mut gpu = open_gpu();
    let (layer, tokens) = (layer(), tokens(150));
    let (outputs, state) = host(&layer, &tokens);
    for arithmetic in [RecurrenceArithmetic::Fused, RecurrenceArithmetic::Ordered] {
        gpu.set_recurrence_arithmetic(arithmetic);
        let got = run(&mut gpu, &layer, &tokens, &[150], ActivationPrecision::F32);
        for (t, (g, w)) in got.outputs.iter().zip(&outputs).enumerate() {
            let error = relative_rms(g, w);
            assert!(error < 3e-6, "{arithmetic:?} output {t}: {error:e}");
        }
        let error = relative_rms(&got.state, &state);
        assert!(error < 1e-6, "{arithmetic:?} state: {error:e}");
    }
}

#[test]
#[ignore = "requires an accessible ROCm device and /dev/kfd"]
fn rocm_fast_gated_delta_net_does_not_depend_on_the_chunk_split() {
    // One-token calls and chunks over one launch table engage the early gate.
    let _count = early_gate_count();
    let mut gpu = open_gpu();
    let (layer, tokens) = (layer(), tokens(600));
    let bf16 = ActivationPrecision::Bf16;
    gpu.set_recurrence_arithmetic(RecurrenceArithmetic::Fused);
    let whole = run(&mut gpu, &layer, &tokens, &[600], bf16);
    for calls in [
        &[512, 88][..],
        &[37, 4, 5, 6, 7, 541],
        &[1, 2, 3, 1, 593],
        &[1; 600],
    ] {
        let split = run(&mut gpu, &layer, &tokens, calls, bf16);
        assert_same(&format!("{calls:?}"), &split, &whole);
    }
    // The fused operations did run: their state is not the exact one.
    gpu.set_recurrence_arithmetic(RecurrenceArithmetic::Ordered);
    let precise = run(&mut gpu, &layer, &tokens, &[600], bf16);
    assert_ne!(bits(&precise.state), bits(&whole.state));
    let single = run(&mut gpu, &layer, &tokens, &[1; 600], bf16);
    assert_same("precise", &precise, &single);
}

#[test]
#[ignore = "requires an accessible ROCm device and /dev/kfd"]
fn rocm_fast_gated_delta_net_confines_non_finite_values() {
    // One-token calls and chunks over one launch table engage the early gate.
    let _count = early_gate_count();
    const AT: usize = 70;
    let mut gpu = open_gpu();
    let layer = layer();
    gpu.set_recurrence_arithmetic(RecurrenceArithmetic::Fused);
    let clean = run(
        &mut gpu,
        &layer,
        &tokens(140),
        &[140],
        ActivationPrecision::Bf16,
    );
    for bad in [f32::NAN, f32::INFINITY] {
        // A key of key head 1, which value heads 2 and 3 read.
        let mut poisoned = tokens(140);
        poisoned[AT].qkv[KEY_WIDTH + DIM + 9] = bad;
        let got = run(
            &mut gpu,
            &layer,
            &poisoned,
            &[140],
            ActivationPrecision::Bf16,
        );
        for (t, (g, c)) in got.outputs.iter().zip(&clean.outputs).enumerate() {
            for h in 0..VALUE_HEADS {
                let head = h * DIM..(h + 1) * DIM;
                if t >= AT && (h == 2 || h == 3) {
                    assert!(
                        g[head].iter().all(|x| x.is_nan()),
                        "{bad} token {t} head {h}"
                    );
                } else {
                    assert_eq!(
                        bits(&g[head.clone()]),
                        bits(&c[head]),
                        "{bad} token {t} head {h}"
                    );
                }
            }
        }
        // Another stream's state and results after the poisoned call.
        let after = run(
            &mut gpu,
            &layer,
            &tokens(140),
            &[140],
            ActivationPrecision::Bf16,
        );
        assert_same("next stream", &after, &clean);
    }
}

/// One token of each of `streams`, all in one call: outputs, conv tails and states.
fn run_streams(gpu: &mut RocmDeviceMemory, layer: &Layer, streams: &[usize]) -> Vec<Run> {
    let geometry = ok(GatedDeltaNetGeometry::new(
        KEY_HEADS as u64,
        VALUE_HEADS as u64,
        DIM as u64,
        DIM as u64,
        KERNEL as u64,
        EPSILON,
        EPSILON,
        ActivationPrecision::Bf16,
        StoredDType::F32,
    ));
    let parameters = [&layer.conv, &layer.a_log, &layer.dt_bias, &layer.norm]
        .map(|p| upload(gpu, &f32_bytes(p)));
    let [conv, a_log, dt_bias, norm] = &parameters;
    let weights = GatedDeltaNetWeights {
        conv: view(conv, layer.conv.len() as u64 * 4),
        a_log: view(a_log, layer.a_log.len() as u64 * 4),
        dt_bias: view(dt_bias, layer.dt_bias.len() as u64 * 4),
        norm: view(norm, layer.norm.len() as u64 * 4),
    };
    let all = tokens(40);
    let (mut inputs, mut outputs, mut tails, mut recurrents) = (vec![], vec![], vec![], vec![]);
    for &n in streams {
        let token = &all[n];
        let scale = 1.0 + n as f32 / 8.0;
        let scaled = |values: &[f32]| -> Vec<f32> { values.iter().map(|x| x * scale).collect() };
        inputs.push(
            [&token.qkv, &token.z, &token.beta, &token.alpha].map(|x| upload(gpu, &f32_bytes(x))),
        );
        outputs.push(with_guards(gpu, &vec![0.0; WIDTH]));
        tails.push(with_guards(gpu, &scaled(&layer.tail)));
        recurrents.push(with_guards(gpu, &scaled(&layer.state)));
    }
    {
        let views: Vec<_> = inputs
            .iter()
            .map(|[qkv, z, beta, alpha]| GatedDeltaNetInputs {
                qkv: view(qkv, CHANNELS as u64 * 4),
                z: view(z, WIDTH as u64 * 4),
                beta: view(beta, VALUE_HEADS as u64 * 4),
                alpha: view(alpha, VALUE_HEADS as u64 * 4),
            })
            .collect();
        let guarded_view =
            |a, count: usize| ok(DeviceAllocationViewMut::new(a, GUARD, count as u64 * 4));
        let mut states: Vec<_> = tails
            .iter_mut()
            .zip(recurrents.iter_mut())
            .map(|(tail, state)| GatedDeltaNetState {
                conv: guarded_view(tail, layer.tail.len()),
                recurrent: guarded_view(state, layer.state.len()),
            })
            .collect();
        let mut targets: Vec<_> = outputs.iter_mut().map(|o| guarded_view(o, WIDTH)).collect();
        ok(gpu.execute_gated_delta_net_streams(
            &views,
            &weights,
            geometry,
            &mut states,
            &mut targets,
        ));
    }
    (0..streams.len())
        .map(|n| Run {
            outputs: vec![guarded(gpu, &outputs[n], WIDTH)],
            tail: guarded(gpu, &tails[n], layer.tail.len()),
            state: guarded(gpu, &recurrents[n], layer.state.len()),
        })
        .collect()
}

#[test]
#[ignore = "requires an accessible ROCm device and /dev/kfd"]
fn rocm_fused_gated_delta_net_streams_equal_each_alone() {
    // One-stream calls engage the early gate.
    let _count = early_gate_count();
    let mut gpu = open_gpu();
    let layer = layer();
    gpu.set_recurrence_arithmetic(RecurrenceArithmetic::Fused);
    let alone: Vec<Run> = (0..33)
        .flat_map(|n| run_streams(&mut gpu, &layer, &[n]))
        .collect();
    for count in [2usize, 3, 4, 12, 13, 16, 17, 32, 33] {
        let streams: Vec<usize> = (0..count).rev().collect();
        let together = run_streams(&mut gpu, &layer, &streams);
        for (n, got) in streams.iter().zip(&together) {
            assert_same(&format!("{count} streams, stream {n}"), got, &alone[*n]);
        }
    }
    gpu.set_recurrence_arithmetic(RecurrenceArithmetic::Ordered);
    let ordered = run_streams(&mut gpu, &layer, &[5]);
    assert_ne!(bits(&ordered[0].state), bits(&alone[5].state));
}
