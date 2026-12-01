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
