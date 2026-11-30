#![allow(
    dead_code,
    reason = "shared by the reference and ROCm test targets, each using a subset"
)]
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

pub fn oracle_bf16(x: f32) -> f32 {
    if x.is_nan() {
        return f32::from_bits((x.to_bits() | 0x0040_0000) & 0xFFFF_0000);
    }
    let bits = x.to_bits();
    let (high, low) = (bits >> 16, bits & 0xFFFF);
    let up = low > 0x8000 || (low == 0x8000 && high % 2 == 1);
    f32::from_bits((high + u32::from(up)) << 16)
}

pub fn oracle_e4m3_decode(code: u8) -> f32 {
    if code & 0x7f == 0x7f {
        return f32::NAN;
    }
    let sign = if code & 0x80 != 0 { -1.0_f64 } else { 1.0 };
    let exponent = i32::from((code >> 3) & 15);
    let mantissa = f64::from(code & 7);
    let magnitude = if exponent == 0 {
        mantissa / 8.0 * 2f64.powi(-6)
    } else {
        (1.0 + mantissa / 8.0) * 2f64.powi(exponent - 7)
    };
    (sign * magnitude) as f32
}

pub fn oracle_e4m3_encode(x: f32) -> u8 {
    if x.is_nan() {
        return 0x7f;
    }
    let sign = if x.is_sign_negative() { 0x80 } else { 0 };
    let magnitude = x.abs();
    if magnitude >= 448.0 {
        return 0x7e | sign;
    }
    let table: Vec<f32> = (0..0x7f).map(oracle_e4m3_decode).collect();
    let upper_count = table.partition_point(|&value| value <= magnitude);
    let lower = upper_count - 1;
    let midpoint = (table[lower] + table[lower + 1]) / 2.0;
    let code = if magnitude < midpoint {
        lower
    } else if magnitude > midpoint {
        lower + 1
    } else if lower % 2 == 0 {
        lower
    } else {
        lower + 1
    };
    (code as u8) | sign
}

pub fn oracle_scale(block: &[f32]) -> f32 {
    let amax = block.iter().fold(0.0_f32, |acc, v| acc.max(v.abs()));
    let scaled = amax.max(1e-4) * (1.0_f32 / 448.0);
    let bits = scaled.to_bits();
    let exponent = ((bits >> 23) & 0xFF) as i32;
    let ceil = exponent - 127 + i32::from(bits & 0x7F_FFFF != 0);
    f32::from_bits(((ceil + 127) as u32) << 23)
}

fn oracle_quantise(x: f32, scale: f32) -> f32 {
    oracle_e4m3_decode(oracle_e4m3_encode((x / scale).clamp(-448.0, 448.0)))
}

pub fn oracle_act_quant(x: &[f32], block: usize) -> Vec<f32> {
    let mut values = vec![];
    let mut scales = vec![];
    for chunk in x.chunks(block) {
        let scale = oracle_scale(chunk);
        scales.push(scale);
        values.extend(chunk.iter().map(|&v| oracle_quantise(v, scale)));
    }
    values.extend(scales);
    values
}

pub fn oracle_fake_quant(x: &[f32], block: usize) -> Vec<f32> {
    let mut out = vec![];
    for chunk in x.chunks(block) {
        let scale = oracle_scale(chunk);
        out.extend(
            chunk
                .iter()
                .map(|&v| oracle_bf16(oracle_quantise(v, scale) * scale)),
        );
    }
    out
}

pub fn ue8m0(code: u8) -> f32 {
    match code {
        0 => f32::from_bits(0x0040_0000),
        255 => f32::NAN,
        other => f32::from_bits(u32::from(other) << 23),
    }
}

/// `acc += partial * (scale_a * scale_b)` over 128-wide K blocks.
pub fn oracle_fp8_gemm(
    x: &[f32],
    act_scales: Option<&[f32]>,
    codes: &[u8],
    weight_scales: &[u8],
    cols: usize,
    rows: usize,
) -> Vec<f32> {
    let k_blocks = cols.div_ceil(128);
    (0..rows)
        .map(|row| {
            let mut acc = 0.0_f32;
            for kb in 0..k_blocks {
                let mut partial = 0.0_f32;
                for k in kb * 128..((kb + 1) * 128).min(cols) {
                    partial += x[k] * oracle_e4m3_decode(codes[row * cols + k]);
                }
                let scale_b = ue8m0(weight_scales[(row / 128) * k_blocks + kb]);
                acc += match act_scales {
                    Some(scales) => partial * (scales[kb] * scale_b),
                    None => partial * scale_b,
                };
            }
            acc
        })
        .collect()
}

fn e2m1(nibble: u8) -> f32 {
    let table = [
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    ];
    table[usize::from(nibble & 15)]
}

/// `acc += partial * scale_a * scale_b`, left to right, per 32-column block.
pub fn oracle_f4_gemm(
    x: &[f32],
    act: Option<(&[f32], usize)>,
    packed: &[u8],
    weight_scales: &[u8],
    cols: usize,
    rows: usize,
) -> Vec<f32> {
    let blocks = cols.div_ceil(32);
    (0..rows)
        .map(|row| {
            let mut acc = 0.0_f32;
            for block in 0..blocks {
                let mut partial = 0.0_f32;
                for c in block * 32..((block + 1) * 32).min(cols) {
                    let byte = packed[row * (cols / 2) + c / 2];
                    let nibble = if c % 2 == 0 { byte & 15 } else { byte >> 4 };
                    partial += x[c] * e2m1(nibble);
                }
                let scale_b = ue8m0(weight_scales[row * blocks + block]);
                acc += match act {
                    Some((scales, activation_block)) => {
                        partial * scales[block * 32 / activation_block] * scale_b
                    }
                    None => partial * scale_b,
                };
            }
            acc
        })
        .collect()
}

fn dot_blocked(a: &[f32], b: &[f32]) -> f32 {
    let mut total = 0.0_f32;
    for (ca, cb) in a.chunks(128).zip(b.chunks(128)) {
        let mut partial = 0.0_f32;
        for (x, y) in ca.iter().zip(cb.iter()) {
            partial += x * y;
        }
        total += partial;
    }
    total
}

pub fn oracle_rms_bf16(x: &[f32], features: usize, epsilon: f32) -> Vec<f32> {
    let mut out = vec![];
    for row in x.chunks(features) {
        let squares: Vec<f32> = row.iter().map(|v| oracle_bf16(v * v)).collect();
        let ones = vec![1.0_f32; features];
        let mean = oracle_bf16(dot_blocked(&squares, &ones) / features as f32);
        let shifted = oracle_bf16(mean + epsilon);
        let scale = oracle_bf16(1.0 / shifted.sqrt());
        out.extend(row.iter().map(|v| oracle_bf16(v * scale)));
    }
    out
}

pub fn oracle_sink_bf16(
    q: &[f32],
    keys: &[f32],
    sinks: &[f32],
    heads: usize,
    head_dim: usize,
) -> Vec<f32> {
    let scale = (head_dim as f64).powf(-0.5) as f32;
    let rows: Vec<&[f32]> = keys.chunks(head_dim).collect();
    let mut out = vec![];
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
            let p = oracle_bf16(*p);
            for (slot, value) in accumulator.iter_mut().zip(key.iter()) {
                *slot += p * value;
            }
        }
        denominator += (sinks[head] - max).exp();
        out.extend(
            accumulator
                .into_iter()
                .map(|v| oracle_bf16(v / denominator)),
        );
    }
    out
}

pub trait QuantizationBackend:
    ActivationQuantizationExecutionBackend
    + KvFakeQuantizationExecutionBackend
    + Bf16RoundingExecutionBackend
    + BlockScaledFp8LinearBackend
    + PackedF4ExecutionBackend
    + UnweightedRmsNormalizationExecutionBackend
    + SinkAttentionExecutionBackend
    + BoundedF32ReadbackBackend
{
}

impl<
    B: ActivationQuantizationExecutionBackend
        + KvFakeQuantizationExecutionBackend
        + Bf16RoundingExecutionBackend
        + BlockScaledFp8LinearBackend
        + PackedF4ExecutionBackend
        + UnweightedRmsNormalizationExecutionBackend
        + SinkAttentionExecutionBackend
        + BoundedF32ReadbackBackend,
> QuantizationBackend for B
{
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

pub fn view_of<A: DeviceAllocation>(
    allocation: &A,
    offset: u64,
    length: u64,
) -> DeviceAllocationView<'_, A> {
    ok(DeviceAllocationView::new(allocation, offset, length))
}

pub fn read<B: QuantizationBackend>(backend: &mut B, allocation: &B::Allocation) -> Vec<f32> {
    let mut values = vec![0.0_f32; (allocation.byte_len() / 4) as usize];
    ok(backend.read_f32_slice(view(allocation), &mut values));
    ok(backend.synchronize_f32_readback());
    values
}

pub fn release<B: DeviceMemoryBackend>(backend: &mut B, allocations: Vec<B::Allocation>) {
    for mut a in allocations {
        ok(backend.release_device_allocation(&mut a));
    }
}

pub fn run_act_quant<B: QuantizationBackend>(b: &mut B, x: &[f32], block: u64) -> Vec<f32> {
    let g = ok(ActivationQuantizationGeometry::new(x.len() as u64, block));
    let input = upload(b, &bytes(x));
    let mut output = upload(b, &vec![0xaa; g.output_bytes() as usize]);
    ok(b.execute_activation_quantization(
        view(&input),
        g,
        ok(DeviceAllocationViewMut::new(
            &mut output,
            0,
            g.output_bytes(),
        )),
    ));
    ok(b.synchronize_activation_quantization());
    let values = read(b, &output);
    release(b, vec![input, output]);
    values
}

pub fn run_fake_quant<B: QuantizationBackend>(b: &mut B, x: &[f32], block: u64) -> Vec<f32> {
    let g = ok(KvFakeQuantizationGeometry::new(x.len() as u64, block));
    let mut span = upload(b, &bytes(x));
    ok(b.execute_kv_fake_quantization(
        ok(DeviceAllocationViewMut::new(&mut span, 0, g.bytes())),
        g,
    ));
    ok(b.synchronize_kv_fake_quantization());
    let values = read(b, &span);
    release(b, vec![span]);
    values
}

pub fn run_round<B: QuantizationBackend>(b: &mut B, x: &[f32]) -> Vec<f32> {
    let g = ok(Bf16RoundingGeometry::new(x.len() as u64));
    let mut span = upload(b, &bytes(x));
    ok(b.execute_bf16_rounding(ok(DeviceAllocationViewMut::new(&mut span, 0, g.bytes())), g));
    ok(b.synchronize_bf16_rounding());
    let values = read(b, &span);
    release(b, vec![span]);
    values
}

pub fn run_fp8<B: QuantizationBackend>(
    b: &mut B,
    x: &[f32],
    act_scales: Option<&[f32]>,
    codes: &[u8],
    weight_scales: &[u8],
    cols: u64,
    rows: u64,
) -> Vec<f32> {
    let g = ok(BlockScaledFp8Geometry::new(cols, rows));
    let input = upload(b, &bytes(x));
    let weights = upload(b, codes);
    let scales = upload(b, weight_scales);
    let mut output = upload(b, &vec![0xaa; g.output_bytes() as usize]);
    let activation = act_scales.map(|s| upload(b, &bytes(s)));
    let out = ok(DeviceAllocationViewMut::new(
        &mut output,
        0,
        g.output_bytes(),
    ));
    match &activation {
        Some(a) => ok(
            b.execute_block_scaled_fp8_linear_with_activation_scales_to_f32(
                view(&input),
                view(a),
                view(&weights),
                view(&scales),
                g,
                out,
            ),
        ),
        None => ok(b.execute_block_scaled_fp8_linear_to_f32(
            view(&input),
            view(&weights),
            view(&scales),
            g,
            out,
        )),
    }
    ok(b.synchronize_block_scaled_fp8_linear());
    let values = read(b, &output);
    let mut all = vec![input, weights, scales, output];
    all.extend(activation);
    release(b, all);
    values
}

pub fn run_f4<B: QuantizationBackend>(
    b: &mut B,
    x: &[f32],
    act: Option<(&[f32], u64)>,
    packed: &[u8],
    weight_scales: &[u8],
    cols: u64,
    rows: u64,
) -> Vec<f32> {
    let g = ok(PackedF4Geometry::new(cols, rows));
    let input = upload(b, &bytes(x));
    let weights = upload(b, packed);
    let scales = upload(b, weight_scales);
    let mut output = upload(b, &vec![0xaa; (rows * 4) as usize]);
    let activation = act.map(|(s, _)| upload(b, &bytes(s)));
    let out = ok(DeviceAllocationViewMut::new(&mut output, 0, rows * 4));
    match (&activation, act) {
        (Some(a), Some((_, block))) => ok(b.execute_packed_f4_with_activation_scales_to_f32(
            view(&input),
            view(a),
            block,
            view(&weights),
            view(&scales),
            g,
            out,
        )),
        _ => ok(b.execute_packed_f4_to_f32(view(&input), view(&weights), view(&scales), g, out)),
    }
    ok(b.synchronize_packed_f4());
    let values = read(b, &output);
    let mut all = vec![input, weights, scales, output];
    all.extend(activation);
    release(b, all);
    values
}

pub fn run_rms<B: QuantizationBackend>(
    b: &mut B,
    x: &[f32],
    rows: u64,
    features: u64,
    epsilon: f32,
    bf16: bool,
) -> Vec<f32> {
    let mut g = ok(UnweightedRmsGeometry::new(rows, features, epsilon));
    if bf16 {
        g = g.with_bf16_rounding();
    }
    let input = upload(b, &bytes(x));
    let mut output = upload(b, &vec![0xaa; x.len() * 4]);
    ok(b.execute_unweighted_rms_normalization(
        view(&input),
        g,
        ok(DeviceAllocationViewMut::new(&mut output, 0, g.bytes())),
    ));
    ok(b.synchronize_unweighted_rms_normalization());
    let values = read(b, &output);
    release(b, vec![input, output]);
    values
}

pub fn run_sink<B: QuantizationBackend>(
    b: &mut B,
    q: &[f32],
    keys: &[f32],
    sinks: &[f32],
    heads: u64,
    head_dim: u64,
    bf16: bool,
) -> Vec<f32> {
    let key_count = keys.len() as u64 / head_dim;
    let mut g = ok(SinkAttentionGeometry::new(
        heads,
        head_dim,
        key_count,
        StoredDType::F32,
    ));
    if bf16 {
        g = g.with_bf16_rounding();
    }
    let query = upload(b, &bytes(q));
    let key = upload(b, &bytes(keys));
    let sink = upload(b, &bytes(sinks));
    let mut output = upload(b, &vec![0xaa; q.len() * 4]);
    ok(b.execute_sink_attention(
        view(&query),
        view(&key),
        view(&sink),
        g,
        ok(DeviceAllocationViewMut::new(
            &mut output,
            0,
            g.query_bytes(),
        )),
    ));
    ok(b.synchronize_sink_attention());
    let values = read(b, &output);
    release(b, vec![query, key, sink, output]);
    values
}

/// A 128-element block whose first element is 448 (so the scale is exactly 1)
/// followed by `probe` values and zero padding: the decoded output reads back
/// `decode(encode(probe))` directly.
pub fn unit_scale_block(probe: &[f32]) -> Vec<f32> {
    let mut block = vec![0.0_f32; 128];
    block[0] = 448.0;
    block[1..=probe.len()].copy_from_slice(probe);
    block
}

pub fn encode_probe_values() -> Vec<f32> {
    let table: Vec<f32> = (0..0x7f).map(oracle_e4m3_decode).collect();
    let mut probes = vec![];
    for pair in table.windows(2) {
        let midpoint = (pair[0] + pair[1]) / 2.0;
        for value in [
            pair[0],
            midpoint,
            f32::from_bits(midpoint.to_bits() - 1),
            f32::from_bits(midpoint.to_bits() + 1),
        ] {
            probes.push(value);
            probes.push(-value);
        }
    }
    probes.push(448.0);
    probes
}

pub fn bf16_probe_values() -> Vec<f32> {
    let mut bits = vec![
        0x3F80_0000_u32,
        0x3F80_8000,
        0x3F81_8000,
        0x3F80_7FFF,
        0x3F80_8001,
        0x3F81_7FFF,
        0x3F81_8001,
        0x0000_0001,
        0x0000_7FFF,
        0x0000_8000,
        0x0001_8000,
        0x0000_8001,
        0x007F_FFFF,
        0x0080_0000,
        0x7F7F_FFFF,
        0x7F7F_8000,
        0x7F7F_7FFF,
        0x7F80_0000,
        0xFF80_0000,
        0x7FC0_0000,
        0x7F80_0001,
        0xFFC0_1234,
        0x8000_0000,
        0x0000_0000,
        0x8000_8000,
        0x8001_8000,
        0xFF7F_FFFF,
        0x4049_0FDB,
        0xC2F6_E979,
    ];
    let mut state = 0x2545_f491_u32;
    for _ in 0..4096 {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        bits.push(state);
    }
    bits.into_iter().map(f32::from_bits).collect()
}
