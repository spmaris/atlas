use crate::quantization::bf16_round;
use atlas_backend::{IndexerNumerics, OverlappedCompressorPoolGeometry};

const FP4_MAX: f32 = 6.0;
const FP4_BLOCK: usize = 32;
const DOT_BLOCK: usize = 128;
const E2M1: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];

fn bf(numerics: IndexerNumerics, x: f32) -> f32 {
    match numerics {
        IndexerNumerics::F32 => x,
        IndexerNumerics::UpstreamQat => bf16_round(x),
    }
}

pub(crate) fn reference_overlapped_pool(
    g: OverlappedCompressorPoolGeometry,
    previous: Option<(&[f32], &[f32])>,
    values: &[f32],
    scores: &[f32],
    bias: &[f32],
) -> Vec<f32> {
    let ratio = g.ratio() as usize;
    let head_dim = g.head_dim() as usize;
    let width = 2 * head_dim;
    let mut out = Vec::with_capacity(head_dim);
    let mut terms: Vec<(f32, f32)> = Vec::with_capacity(2 * ratio);
    let mut exps: Vec<f32> = Vec::with_capacity(2 * ratio);
    for c in 0..head_dim {
        terms.clear();
        for r in 0..ratio {
            match previous {
                Some((pv, ps)) => {
                    terms.push((pv[r * width + c], ps[r * width + c] + bias[r * width + c]));
                }
                None => terms.push((0.0, f32::NEG_INFINITY)),
            }
        }
        for r in 0..ratio {
            let i = r * width + head_dim + c;
            terms.push((values[i], scores[i] + bias[i]));
        }
        let mut max = f32::NEG_INFINITY;
        for (_, score) in &terms {
            max = max.max(*score);
        }
        exps.clear();
        for (_, score) in &terms {
            exps.push((score - max).exp());
        }
        let mut total = 0.0_f32;
        for e in &exps {
            total += e;
        }
        let mut pooled = 0.0_f32;
        for ((value, _), e) in terms.iter().zip(exps.iter()) {
            pooled += value * (e / total);
        }
        out.push(pooled);
    }
    out
}

fn fp4_round_scale(amax: f32) -> f32 {
    let bits = (amax * (1.0_f32 / FP4_MAX)).to_bits();
    let exponent = ((bits >> 23) & 0xFF) as i32;
    let mantissa = bits & 0x007F_FFFF;
    let log2_ceil = exponent - 127 + i32::from(mantissa != 0);
    f32::from_bits(((log2_ceil + 127) as u32) << 23)
}

fn round_to_e2m1(value: f32) -> f32 {
    let magnitude = value.abs().min(FP4_MAX);
    let mut code = 7_usize;
    for k in 0..7_usize {
        let midpoint = (E2M1[k] + E2M1[k + 1]) * 0.5;
        if magnitude < midpoint {
            code = k;
            break;
        }
        if magnitude == midpoint {
            code = if k % 2 == 0 { k } else { k + 1 };
            break;
        }
    }
    E2M1[code].copysign(value)
}

pub(crate) fn reference_hadamard_fp4(
    x: &mut [f32],
    row_len: usize,
    scale: f32,
    numerics: IndexerNumerics,
) {
    for row in x.chunks_mut(row_len) {
        let mut half = 1;
        while half < row_len {
            for start in (0..row_len).step_by(2 * half) {
                for i in start..start + half {
                    let (a, b) = (row[i], row[i + half]);
                    row[i] = a + b;
                    row[i + half] = a - b;
                }
            }
            half *= 2;
        }
        for value in row.iter_mut() {
            *value = bf(numerics, *value * scale);
        }
        if numerics == IndexerNumerics::UpstreamQat {
            for block in row.chunks_mut(FP4_BLOCK) {
                let amax = block.iter().fold(0.0_f32, |acc, v| acc.max(v.abs()));
                let block_scale = fp4_round_scale(amax.max(FP4_MAX * f32::MIN_POSITIVE));
                for element in block.iter_mut() {
                    let clamped = (*element / block_scale).clamp(-FP4_MAX, FP4_MAX);
                    *element = bf16_round(round_to_e2m1(clamped) * block_scale);
                }
            }
        }
    }
}

fn dot_blocked(a: &[f32], b: &[f32]) -> f32 {
    let mut total = 0.0_f32;
    for (chunk_a, chunk_b) in a.chunks(DOT_BLOCK).zip(b.chunks(DOT_BLOCK)) {
        let mut partial = 0.0_f32;
        for (x, y) in chunk_a.iter().zip(chunk_b.iter()) {
            partial += x * y;
        }
        total += partial;
    }
    total
}

pub(crate) fn reference_indexer_score(
    head_dim: usize,
    numerics: IndexerNumerics,
    query: &[f32],
    weights: &[f32],
    rows: &[f32],
) -> Vec<f32> {
    rows.chunks_exact(head_dim)
        .map(|row| {
            let mut total = 0.0_f32;
            for (head, q_head) in query.chunks_exact(head_dim).enumerate() {
                let dot = bf(numerics, dot_blocked(q_head, row));
                total += bf(numerics, dot.max(0.0) * weights[head]);
            }
            bf(numerics, total)
        })
        .collect()
}
