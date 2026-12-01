//! In-test f64 references. They share with the code under test only the
//! checkpoint readers (`read_floats`, `load_fp8`), the E4M3 decoder and the
//! RoPE inverse frequencies; none of the compressor / indexer / rotation
//! functions are called.
use crate::config::ModelArgs;
use crate::formats::e4m3_decode;
use crate::model::{load_fp8, read_floats};
use crate::ops::Weight;
use crate::safetensors::Checkpoint;

pub(super) struct Pool {
    ratio: usize,
    d: usize,
    ape: Vec<f32>,
    wkv: Vec<f32>,
    wgate: Vec<f32>,
    norm: Vec<f32>,
}

pub(super) fn pool(ck: &Checkpoint, prefix: &str, ratio: usize, d: usize, dim: usize) -> Pool {
    let width = if ratio == 4 { 2 * d } else { d };
    let read = |name: &str, shape: &[usize]| {
        read_floats(ck, &format!("{prefix}.{name}"), shape).expect("compressor weight")
    };
    Pool {
        ratio,
        d,
        ape: read("ape", &[ratio, width]),
        wkv: read("wkv.weight", &[width, dim]),
        wgate: read("wgate.weight", &[width, dim]),
        norm: read("norm.weight", &[d]),
    }
}

fn matvec64(x: &[f32], w: &[f32]) -> Vec<f64> {
    w.chunks(x.len())
        .map(|row| {
            row.iter()
                .zip(x)
                .map(|(a, b)| f64::from(*a) * f64::from(*b))
                .sum()
        })
        .collect()
}

pub(super) fn rope64(x: &mut [f64], inv_freqs: &[f32], position: usize) {
    for (pair, inv) in inv_freqs.iter().enumerate() {
        let theta = position as f64 * f64::from(*inv);
        let (a, b) = (x[2 * pair], x[2 * pair + 1]);
        x[2 * pair] = a * theta.cos() - b * theta.sin();
        x[2 * pair + 1] = a * theta.sin() + b * theta.cos();
    }
}

/// Upstream's incremental decode branch (model.py:349-362), one token at a
/// time with `kv_state` / `score_state`, in f64, then `norm` and RoPE of the
/// finished row at `t + 1 - ratio` (model.py:363-372, interleaved pairs). The
/// rows are the pre-rotation rows: no Hadamard, no quantisation.
pub(super) fn decode_rows(
    p: &Pool,
    xs: &[&[f32]],
    inv_freqs: &[f32],
    eps: f64,
    rope_dim: usize,
) -> Vec<Vec<f64>> {
    let overlap = p.ratio == 4;
    let (r, d) = (p.ratio, p.d);
    let width = if overlap { 2 * d } else { d };
    let state_rows = if overlap { 2 * r } else { r };
    let mut kv_state = vec![vec![0.0_f64; width]; state_rows];
    let mut score_state = vec![vec![f64::NEG_INFINITY; width]; state_rows];
    let mut rows = Vec::new();
    for (t, x) in xs.iter().enumerate() {
        let kv = matvec64(x, &p.wkv);
        let score = matvec64(x, &p.wgate);
        let slot = if overlap { r + t % r } else { t % r };
        for c in 0..width {
            kv_state[slot][c] = kv[c];
            score_state[slot][c] = score[c] + f64::from(p.ape[(t % r) * width + c]);
        }
        if (t + 1) % r != 0 {
            continue;
        }
        let mut pooled = vec![0.0_f64; d];
        for (c, out) in pooled.iter_mut().enumerate() {
            let mut terms: Vec<(f64, f64)> = Vec::new();
            if overlap {
                for i in 0..r {
                    terms.push((kv_state[i][c], score_state[i][c]));
                }
                for i in 0..r {
                    terms.push((kv_state[r + i][d + c], score_state[r + i][d + c]));
                }
            } else {
                for i in 0..r {
                    terms.push((kv_state[i][c], score_state[i][c]));
                }
            }
            let max = terms.iter().fold(f64::NEG_INFINITY, |a, (_, s)| a.max(*s));
            let exps: Vec<f64> = terms.iter().map(|(_, s)| (s - max).exp()).collect();
            let total: f64 = exps.iter().sum();
            *out = terms
                .iter()
                .zip(&exps)
                .map(|((v, _), e)| v * e / total)
                .sum();
        }
        if overlap {
            for i in 0..r {
                kv_state[i] = kv_state[r + i].clone();
                score_state[i] = score_state[r + i].clone();
            }
        }
        let mean_square = pooled.iter().map(|v| v * v).sum::<f64>() / d as f64;
        let scale = 1.0 / (mean_square + eps).sqrt();
        let mut row: Vec<f64> = pooled
            .iter()
            .zip(&p.norm)
            .map(|(v, w)| f64::from(*w) * v * scale)
            .collect();
        rope64(&mut row[d - rope_dim..], inv_freqs, t + 1 - r);
        rows.push(row);
    }
    rows
}

/// `hadamard_transform(x, scale=n ** -0.5)` as the explicit Sylvester matrix
/// `H[i][j] = (-1)^popcount(i & j)`, in f64 (O(n^2), no butterfly).
pub(super) fn hadamard64(x: &[f64]) -> Vec<f64> {
    let scale = (x.len() as f64).powf(-0.5);
    (0..x.len())
        .map(|i| {
            let sum: f64 = x
                .iter()
                .enumerate()
                .map(|(j, v)| {
                    if (i & j).count_ones() % 2 == 0 {
                        *v
                    } else {
                        -*v
                    }
                })
                .sum();
            sum * scale
        })
        .collect()
}

fn dequant64(weight: &Weight) -> Vec<f64> {
    let Weight::Fp8 {
        out,
        inp,
        codes,
        scales,
    } = weight
    else {
        panic!("expected an FP8 weight");
    };
    let blocks_per_row = inp.div_ceil(128);
    let mut values = Vec::with_capacity(out * inp);
    for i in 0..*out {
        for j in 0..*inp {
            let scale = 2.0_f64.powi(i32::from(scales[(i / 128) * blocks_per_row + j / 128]) - 127);
            values.push(f64::from(e4m3_decode(codes[i * inp + j])) * scale);
        }
    }
    values
}

fn matvec_f64(x: &[f64], w: &[f64]) -> Vec<f64> {
    w.chunks(x.len())
        .map(|row| row.iter().zip(x).map(|(a, b)| a * b).sum())
        .collect()
}

pub(super) struct IndexerReference {
    wq_a: Vec<f64>,
    q_norm: Vec<f32>,
    wq_b: Vec<f64>,
    weights_proj: Vec<f32>,
    heads: usize,
    head_dim: usize,
    rope_dim: usize,
    eps: f64,
}

impl IndexerReference {
    pub(super) fn load(ck: &Checkpoint, args: &ModelArgs, layer: usize) -> Self {
        let attn = format!("layers.{layer}.attn");
        let wq_a = load_fp8(ck, &format!("{attn}.wq_a"), args.q_lora_rank, args.dim).expect("wq_a");
        let wq_b = load_fp8(
            ck,
            &format!("{attn}.indexer.wq_b"),
            args.index_n_heads * args.index_head_dim,
            args.q_lora_rank,
        )
        .expect("indexer wq_b");
        Self {
            wq_a: dequant64(&wq_a),
            q_norm: read_floats(ck, &format!("{attn}.q_norm.weight"), &[args.q_lora_rank])
                .expect("q_norm"),
            wq_b: dequant64(&wq_b),
            weights_proj: read_floats(
                ck,
                &format!("{attn}.indexer.weights_proj.weight"),
                &[args.index_n_heads, args.dim],
            )
            .expect("weights_proj"),
            heads: args.index_n_heads,
            head_dim: args.index_head_dim,
            rope_dim: args.rope_head_dim,
            eps: f64::from(args.norm_eps),
        }
    }

    /// model.py:417-427 in f64 for the token at `position` with attention
    /// input `x`, against `rows` (the Hadamard-rotated indexer rows, all of
    /// them; only those with `row < (position + 1) / 4` are scored). No FP4
    /// step: the oracle applies it only under UpstreamQat and this reference
    /// is compared against F32 runs. Returns one score per visible row.
    pub(super) fn scores(
        &self,
        x: &[f32],
        position: usize,
        inv_freqs: &[f32],
        rows: &[Vec<f64>],
    ) -> Vec<f64> {
        let x64: Vec<f64> = x.iter().map(|v| f64::from(*v)).collect();
        let latent = matvec_f64(&x64, &self.wq_a);
        let mean_square = latent.iter().map(|v| v * v).sum::<f64>() / latent.len() as f64;
        let inv_rms = 1.0 / (mean_square + self.eps).sqrt();
        let qr: Vec<f64> = latent
            .iter()
            .zip(&self.q_norm)
            .map(|(v, w)| f64::from(*w) * v * inv_rms)
            .collect();
        let q = matvec_f64(&qr, &self.wq_b);
        let q_heads: Vec<Vec<f64>> = q
            .chunks(self.head_dim)
            .map(|head| {
                let mut head = head.to_vec();
                let nope = self.head_dim - self.rope_dim;
                rope64(&mut head[nope..], inv_freqs, position);
                hadamard64(&head)
            })
            .collect();
        let scale = (self.head_dim as f64).powf(-0.5) * (self.heads as f64).powf(-0.5);
        let weights: Vec<f64> = matvec64(x, &self.weights_proj)
            .into_iter()
            .map(|w| w * scale)
            .collect();
        let visible = (position + 1) / 4;
        rows[..visible]
            .iter()
            .map(|row| {
                q_heads
                    .iter()
                    .zip(&weights)
                    .map(|(q_head, w)| {
                        let dot: f64 = q_head.iter().zip(row).map(|(a, b)| a * b).sum();
                        dot.max(0.0) * w
                    })
                    .sum()
            })
            .collect()
    }
}
