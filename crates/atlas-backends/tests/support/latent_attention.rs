#![allow(dead_code)]
use atlas_backends::*;
use atlas_core::StoredDType;

pub fn ok<T, E: std::fmt::Debug>(r: Result<T, E>) -> T {
    match r {
        Ok(v) => v,
        Err(e) => panic!("{e:?}"),
    }
}

pub fn bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|v| v.to_le_bytes()).collect()
}

pub fn bf16_bytes(v: &[f32]) -> Vec<u8> {
    v.iter()
        .flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes())
        .collect()
}

pub fn values(seed: u64, count: usize, amplitude: f32) -> Vec<f32> {
    let mut state = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    (0..count)
        .map(|_| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let unit = ((state >> 40) as f32) / ((1u64 << 24) as f32);
            (unit * 2.0 - 1.0) * amplitude
        })
        .collect()
}

pub fn same_bits(actual: &[f32], expected: &[f32], name: &str) {
    assert_eq!(actual.len(), expected.len(), "{name}");
    for (index, (a, e)) in actual.iter().zip(expected).enumerate() {
        let equal = a.to_bits() == e.to_bits() || (a.is_nan() && e.is_nan());
        assert!(
            equal,
            "{name}[{index}]: {a} ({:#x}) vs {e} ({:#x})",
            a.to_bits(),
            e.to_bits()
        );
    }
}

pub fn ulp_distance(a: f32, b: f32) -> u64 {
    fn key(v: f32) -> i64 {
        let bits = v.to_bits() as i32;
        if bits < 0 {
            i64::from(i32::MIN) - i64::from(bits)
        } else {
            i64::from(bits)
        }
    }
    (key(a) - key(b)).unsigned_abs()
}

pub trait Readable: DeviceMemoryBackend {
    fn read(&self, allocation: &Self::Allocation) -> Vec<u8>;
}

impl Readable for ReferenceDeviceMemory {
    fn read(&self, allocation: &Self::Allocation) -> Vec<u8> {
        ok(self.read_allocation_bytes(allocation, 0, allocation.byte_len()))
    }
}

#[cfg(feature = "rocm")]
impl Readable for RocmDeviceMemory {
    fn read(&self, allocation: &Self::Allocation) -> Vec<u8> {
        ok(self.read_allocation_bytes(allocation, 0, allocation.byte_len()))
    }
}

pub fn floats(raw: &[u8]) -> Vec<f32> {
    raw.chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

pub fn upload<B: DeviceMemoryBackend>(backend: &mut B, raw: &[u8]) -> B::Allocation {
    let mut a = ok(backend.allocate_device_bytes(raw.len() as u64));
    ok(backend.populate_device_allocation_from_host(&mut a, 0, raw));
    ok(backend.synchronize_device_transfers());
    a
}

pub fn view<A: DeviceAllocation>(allocation: &A) -> DeviceAllocationView<'_, A> {
    ok(DeviceAllocationView::new(
        allocation,
        0,
        allocation.byte_len(),
    ))
}

pub fn release<B: DeviceMemoryBackend>(backend: &mut B, allocations: Vec<B::Allocation>) {
    for mut a in allocations {
        ok(backend.release_device_allocation(&mut a));
    }
}

pub fn dot_blocked(a: &[f32], b: &[f32]) -> f32 {
    let mut total = 0.0_f32;
    for (chunk_a, chunk_b) in a.chunks(128).zip(b.chunks(128)) {
        let mut partial = 0.0_f32;
        for (x, y) in chunk_a.iter().zip(chunk_b.iter()) {
            partial += x * y;
        }
        total += partial;
    }
    total
}

pub fn dot_sequential(a: &[f32], b: &[f32]) -> f32 {
    let mut total = 0.0_f32;
    for (x, y) in a.iter().zip(b.iter()) {
        total += x * y;
    }
    total
}

pub fn oracle_rms(x: &[f32], features: usize, epsilon: f32) -> Vec<f32> {
    let mut out = Vec::with_capacity(x.len());
    for row in x.chunks(features) {
        let mean = dot_blocked(row, row) / features as f32;
        let scale = 1.0 / (mean + epsilon).sqrt();
        out.extend(row.iter().map(|v| v * scale));
    }
    out
}

pub fn oracle_rms_sequential(x: &[f32], features: usize, epsilon: f32) -> Vec<f32> {
    let mut out = Vec::with_capacity(x.len());
    for row in x.chunks(features) {
        let mean = dot_sequential(row, row) / features as f32;
        let scale = 1.0 / (mean + epsilon).sqrt();
        out.extend(row.iter().map(|v| v * scale));
    }
    out
}

pub fn oracle_frequencies(
    dims: usize,
    base: f64,
    yarn: Option<(f64, usize, f64, f64)>,
) -> Vec<f32> {
    let base_f32 = base as f32;
    let mut freqs: Vec<f32> = (0..dims / 2)
        .map(|i| 1.0 / base_f32.powf((2 * i) as f32 / dims as f32))
        .collect();
    if let Some((factor, original, beta_fast, beta_slow)) = yarn {
        let correction = |rotations: f64| {
            dims as f64 * (original as f64 / (rotations * 2.0 * std::f64::consts::PI)).ln()
                / (2.0 * base.ln())
        };
        let low = correction(beta_fast).floor().max(0.0);
        let high = correction(beta_slow).ceil().min((dims - 1) as f64);
        let ramp_max = if low == high { high + 0.001 } else { high };
        for (i, freq) in freqs.iter_mut().enumerate() {
            let ramp = ((i as f32 - low as f32) / (ramp_max as f32 - low as f32)).clamp(0.0, 1.0);
            let smooth = 1.0 - ramp;
            *freq = *freq / factor as f32 * (1.0 - smooth) + *freq * smooth;
        }
    }
    freqs
}

pub fn oracle_tail_rotary(
    x: &[f32],
    width: usize,
    dims: usize,
    freqs: &[f32],
    position: u64,
    inverse: bool,
) -> Vec<f32> {
    let mut out = x.to_vec();
    for row in out.chunks_mut(width) {
        let tail = &mut row[width - dims..];
        for (pair, inv_freq) in freqs.iter().enumerate() {
            let theta = position as f32 * inv_freq;
            let cos = theta.cos();
            let sin = if inverse { -theta.sin() } else { theta.sin() };
            let (a, b) = (tail[2 * pair], tail[2 * pair + 1]);
            tail[2 * pair] = a * cos - b * sin;
            tail[2 * pair + 1] = a * sin + b * cos;
        }
    }
    out
}

pub fn oracle_sink_attention(
    q: &[f32],
    keys: &[f32],
    sinks: &[f32],
    heads: usize,
    head_dim: usize,
) -> Vec<f32> {
    let scale = (head_dim as f64).powf(-0.5) as f32;
    let rows: Vec<&[f32]> = keys.chunks(head_dim).collect();
    let mut out = Vec::new();
    for (head, q_head) in q.chunks(head_dim).enumerate().take(heads) {
        let scores: Vec<f32> = rows
            .iter()
            .map(|k| dot_blocked(q_head, k) * scale)
            .collect();
        let max = scores.iter().fold(f32::NEG_INFINITY, |acc, s| acc.max(*s));
        let probabilities: Vec<f32> = scores.iter().map(|s| (s - max).exp()).collect();
        let mut denominator = 0.0_f32;
        for p in &probabilities {
            denominator += p;
        }
        let mut accumulator = vec![0.0_f32; head_dim];
        for (p, key) in probabilities.iter().zip(rows.iter()) {
            for (slot, value) in accumulator.iter_mut().zip(key.iter()) {
                *slot += p * value;
            }
        }
        denominator += (sinks[head] - max).exp();
        out.extend(accumulator.into_iter().map(|v| v / denominator));
    }
    out
}

pub fn f64_sink_attention(
    q: &[f32],
    keys: &[f32],
    sinks: &[f32],
    heads: usize,
    head_dim: usize,
) -> Vec<f64> {
    let scale = (head_dim as f64).powf(-0.5);
    let rows: Vec<&[f32]> = keys.chunks(head_dim).collect();
    let mut out = Vec::new();
    for (head, q_head) in q.chunks(head_dim).enumerate().take(heads) {
        let scores: Vec<f64> = rows
            .iter()
            .map(|k| {
                q_head
                    .iter()
                    .zip(k.iter())
                    .map(|(a, b)| f64::from(*a) * f64::from(*b))
                    .sum::<f64>()
                    * scale
            })
            .collect();
        let max = scores.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let weights: Vec<f64> = scores.iter().map(|s| (s - max).exp()).collect();
        let denominator: f64 = weights.iter().sum::<f64>() + (f64::from(sinks[head]) - max).exp();
        for d in 0..head_dim {
            let numerator: f64 = weights
                .iter()
                .zip(rows.iter())
                .map(|(p, k)| p * f64::from(k[d]))
                .sum();
            out.push(numerator / denominator);
        }
    }
    out
}

pub fn run_rms<B: UnweightedRmsNormalizationExecutionBackend + Readable>(
    backend: &mut B,
    x: &[f32],
    rows: u64,
    features: u64,
    epsilon: f32,
) -> Vec<f32> {
    let g = ok(UnweightedRmsGeometry::new(rows, features, epsilon));
    let input = upload(backend, &bytes(x));
    let mut output = ok(backend.allocate_device_bytes(g.bytes()));
    ok(backend.execute_unweighted_rms_normalization(
        view(&input),
        g,
        ok(DeviceAllocationViewMut::new(&mut output, 0, g.bytes())),
    ));
    ok(backend.synchronize_unweighted_rms_normalization());
    let out = floats(&backend.read(&output));
    release(backend, vec![input, output]);
    out
}

#[allow(clippy::too_many_arguments, reason = "explicit test operands")]
pub fn run_rotary<B: TailRotaryExecutionBackend + Readable>(
    backend: &mut B,
    x: &[f32],
    rows: u64,
    width: u64,
    dims: u64,
    base: f64,
    yarn: Option<YarnParameters>,
    position: u64,
    inverse: bool,
) -> Vec<f32> {
    let g = ok(TailRotaryGeometry::new(
        rows, width, dims, base, yarn, position, inverse,
    ));
    let input = upload(backend, &bytes(x));
    let mut output = ok(backend.allocate_device_bytes(g.bytes()));
    ok(backend.execute_tail_rotary(
        view(&input),
        g,
        ok(DeviceAllocationViewMut::new(&mut output, 0, g.bytes())),
    ));
    ok(backend.synchronize_tail_rotary());
    let out = floats(&backend.read(&output));
    release(backend, vec![input, output]);
    out
}

pub fn run_sink<B: SinkAttentionExecutionBackend + Readable>(
    backend: &mut B,
    q: &[f32],
    keys: &[f32],
    sinks: &[f32],
    heads: u64,
    head_dim: u64,
    sink_dtype: StoredDType,
) -> Vec<f32> {
    let key_count = (keys.len() as u64) / head_dim;
    let g = ok(SinkAttentionGeometry::new(
        heads, head_dim, key_count, sink_dtype,
    ));
    let qa = upload(backend, &bytes(q));
    let ka = upload(backend, &bytes(keys));
    let sa = upload(
        backend,
        &if sink_dtype == StoredDType::Bf16 {
            bf16_bytes(sinks)
        } else {
            bytes(sinks)
        },
    );
    let mut output = ok(backend.allocate_device_bytes(g.query_bytes()));
    ok(backend.execute_sink_attention(
        view(&qa),
        view(&ka),
        view(&sa),
        g,
        ok(DeviceAllocationViewMut::new(
            &mut output,
            0,
            g.query_bytes(),
        )),
    ));
    ok(backend.synchronize_sink_attention());
    let out = floats(&backend.read(&output));
    release(backend, vec![qa, ka, sa, output]);
    out
}

pub struct SinkFixture {
    pub name: &'static str,
    pub heads: usize,
    pub head_dim: usize,
    pub keys: usize,
    pub q: Vec<f32>,
    pub key_rows: Vec<f32>,
    pub sinks: Vec<f32>,
}

pub fn sink_fixture(name: &'static str, heads: usize, head_dim: usize, keys: usize) -> SinkFixture {
    let seed = (heads * 10_000 + head_dim * 10 + keys) as u64;
    SinkFixture {
        name,
        heads,
        head_dim,
        keys,
        q: values(seed + 1, heads * head_dim, 1.5),
        key_rows: values(seed + 2, keys * head_dim, 1.5),
        sinks: values(seed + 3, heads, 2.0),
    }
}

pub fn sink_fixtures() -> Vec<SinkFixture> {
    vec![
        sink_fixture("h1_d4_k1", 1, 4, 1),
        sink_fixture("h2_d8_k1", 2, 8, 1),
        sink_fixture("h3_d7_k2", 3, 7, 2),
        sink_fixture("h2_d16_k5", 2, 16, 5),
        sink_fixture("h4_d130_k1_two_blocks", 4, 130, 1),
        sink_fixture("h2_d130_k3_two_blocks", 2, 130, 3),
        sink_fixture("h8_d64_k1", 8, 64, 1),
    ]
}
