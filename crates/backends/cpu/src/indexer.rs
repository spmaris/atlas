use crate::quantization::{bf16_round, fake_quantize_fp4_block, fp4_round_scale};
use atlas_backend::{IndexerNumerics, OverlappedCompressorPoolGeometry};

const FP4_BLOCK: usize = 32;
const DOT_BLOCK: usize = 128;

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
                fake_quantize_fp4_block(block, fp4_round_scale(block));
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
