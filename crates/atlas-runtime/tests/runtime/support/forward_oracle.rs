fn cpu_oracle_rms_norm(input: &[f32], weight: &[f32], eps: f32) -> Vec<f32> {
    let sum_sq: f32 = input.iter().map(|&x| x * x).sum();
    let scale = 1.0_f32 / (sum_sq / (input.len() as f32) + eps).sqrt();
    input
        .iter()
        .zip(weight.iter())
        .map(|(&x, &w)| x * scale * w)
        .collect()
}

fn cpu_oracle_linear(input: &[f32], weight: &[f32], cols: usize, rows: usize) -> Vec<f32> {
    let mut out = vec![0.0_f32; rows];
    for (r, out_val) in out.iter_mut().enumerate() {
        let mut sum = 0.0_f32;
        for c in 0..cols {
            sum += input[c] * weight[r * cols + c];
        }
        *out_val = sum;
    }
    out
}

fn cpu_oracle_rotary(input: &[f32], rotary_dims: usize, base: f32, pos: u64) -> Vec<f32> {
    let mut out = input.to_vec();
    let half = rotary_dims / 2;
    for pair in 0..half {
        let exponent = (2 * pair) as f32 / (rotary_dims as f32);
        let theta = (pos as f32) * base.powf(-exponent);
        let (sin_t, cos_t) = theta.sin_cos();
        let x0 = input[2 * pair];
        let x1 = input[2 * pair + 1];
        out[2 * pair] = x0 * cos_t - x1 * sin_t;
        out[2 * pair + 1] = x0 * sin_t + x1 * cos_t;
    }
    out
}

fn cpu_oracle_silu(x: f32) -> f32 {
    x / (1.0_f32 + (-x).exp())
}

struct OracleTrace {
    embedding: Vec<f32>,
    layer_attention: [Vec<f32>; 2],
    layer_selected_experts: [Vec<(usize, f32, f32)>; 2],
    layer_expert_out: [Vec<f32>; 2],
    layer_residual: [Vec<f32>; 2],
    final_norm: Vec<f32>,
    logits: Vec<f32>,
    selected_token: TokenId,
}

fn run_independent_cpu_oracle(
    weights: &std::collections::BTreeMap<String, Vec<f32>>,
    token_id: u64,
    token_position: u64,
) -> OracleTrace {
    let mut past = [Vec::new(), Vec::new()];
    run_independent_cpu_oracle_with_past(weights, token_id, token_position, &mut past)
}

/// Independent reference selection: the first maximum wins (lower index);
/// non-finite logits are a bug in the reference run itself.
fn oracle_first_max(logits: &[f32]) -> TokenId {
    let mut best = 0_usize;
    for (index, value) in logits.iter().enumerate() {
        assert!(value.is_finite(), "non-finite oracle logit at {index}");
        if *value > logits[best] {
            best = index;
        }
    }
    TokenId::new(best as u64)
}

type OraclePast = [Vec<(Vec<f32>, Vec<f32>)>; 2];

fn run_independent_cpu_oracle_with_past(
    weights: &std::collections::BTreeMap<String, Vec<f32>>,
    token_id: u64,
    token_position: u64,
    past: &mut OraclePast,
) -> OracleTrace {
    let h = 8_usize;
    let v = 16_usize;
    let emb_table = &weights["token_embedding.weight"];
    let t = token_id as usize;
    let embedding = emb_table[t * h..(t + 1) * h].to_vec();
    let mut hidden = embedding.clone();
    let mut layer_attention = [Vec::new(), Vec::new()];
    let mut layer_selected_experts = [Vec::new(), Vec::new()];
    let mut layer_expert_out = [Vec::new(), Vec::new()];
    let mut layer_residual = [Vec::new(), Vec::new()];

    for layer in 0..2 {
        let norm_w = &weights[&format!("layers.{layer}.attention.norm.weight")];
        let q_w = &weights[&format!("layers.{layer}.attention.query.weight")];
        let k_w = &weights[&format!("layers.{layer}.attention.key.weight")];
        let v_w = &weights[&format!("layers.{layer}.attention.value.weight")];
        let o_w = &weights[&format!("layers.{layer}.attention.output.weight")];

        let normed = cpu_oracle_rms_norm(&hidden, norm_w, 1e-5);
        let q = cpu_oracle_linear(&normed, q_w, h, h);
        let k = cpu_oracle_linear(&normed, k_w, h, h);
        let val = cpu_oracle_linear(&normed, v_w, h, h);
        let rq = cpu_oracle_rotary(&q, 2, 10000.0, token_position);
        let rk = cpu_oracle_rotary(&k, 2, 10000.0, token_position);
        past[layer].push((rk, val));
        // One head: softmax over every cached row; with one row it is [1.0] and
        // the context is exactly the value.
        let divisor = (h as f32).sqrt();
        let scores: Vec<f32> = past[layer]
            .iter()
            .map(|(key, _)| {
                let mut score = 0.0_f32;
                for c in 0..h {
                    score += rq[c] * key[c];
                }
                score / divisor
            })
            .collect();
        let maximum = scores.iter().copied().fold(scores[0], f32::max);
        let numerators: Vec<f32> = scores.iter().map(|s| (s - maximum).exp()).collect();
        let denominator: f32 = numerators.iter().skip(1).fold(numerators[0], |a, n| a + n);
        let mut context: Vec<f32> = past[layer][0]
            .1
            .iter()
            .map(|v| numerators[0] / denominator * v)
            .collect();
        for (n, (_, value)) in numerators.iter().zip(&past[layer]).skip(1) {
            for (acc, v) in context.iter_mut().zip(value) {
                *acc += n / denominator * v;
            }
        }
        let projected = cpu_oracle_linear(&context, o_w, h, h);
        let attn_out: Vec<f32> = hidden
            .iter()
            .zip(projected.iter())
            .map(|(&l, &r)| l + r)
            .collect();
        layer_attention[layer] = attn_out.clone();

        let router_w = &weights[&format!("layers.{layer}.router.weight")];
        let scores = cpu_oracle_linear(&attn_out, router_w, h, 8);
        let mut ranked: Vec<(usize, f32)> = scores.into_iter().enumerate().collect();
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let top2 = &ranked[..2];
        let max_score = top2[0].1.max(top2[1].1);
        let e0 = (top2[0].1 - max_score).exp();
        let e1 = (top2[1].1 - max_score).exp();
        let sum = e0 + e1;
        let selected = vec![
            (top2[0].0, top2[0].1, e0 / sum),
            (top2[1].0, top2[1].1, e1 / sum),
        ];
        layer_selected_experts[layer] = selected.clone();

        let mut combined = vec![0.0_f32; h];
        for &(expert_idx, _raw, norm_weight) in &selected {
            let gate_w = &weights[&format!("layers.{layer}.experts.{expert_idx}.gate.weight")];
            let up_w = &weights[&format!("layers.{layer}.experts.{expert_idx}.up.weight")];
            let down_w = &weights[&format!("layers.{layer}.experts.{expert_idx}.down.weight")];

            let gate = cpu_oracle_linear(&attn_out, gate_w, h, h);
            let up = cpu_oracle_linear(&attn_out, up_w, h, h);
            let prod: Vec<f32> = gate
                .iter()
                .zip(up.iter())
                .map(|(&g, &u)| cpu_oracle_silu(g) * u)
                .collect();
            let down = cpu_oracle_linear(&prod, down_w, h, h);
            for (acc, &d) in combined.iter_mut().zip(down.iter()) {
                *acc += d * norm_weight;
            }
        }
        layer_expert_out[layer] = combined.clone();
        let residual: Vec<f32> = attn_out
            .iter()
            .zip(combined.iter())
            .map(|(&l, &r)| l + r)
            .collect();
        layer_residual[layer] = residual.clone();
        hidden = residual;
    }

    let final_norm_w = &weights["final_norm.weight"];
    let final_norm = cpu_oracle_rms_norm(&hidden, final_norm_w, 1e-5);
    let lm_head_w = &weights["lm_head.weight"];
    let logits = cpu_oracle_linear(&final_norm, lm_head_w, h, v);
    let selected_token = oracle_first_max(&logits);

    OracleTrace {
        embedding,
        layer_attention,
        layer_selected_experts,
        layer_expert_out,
        layer_residual,
        final_norm,
        logits,
        selected_token,
    }
}

// Independent scalar restatement of hc_pre / hc_post / hc_head for the synthetic
// two-stream model: 128-blocked dot products, `rsqrt` as `1 / sqrt`, ordered
// stream sums. Attention (norm + residual included) is an opaque sublayer of
// the mixed row.

#[allow(dead_code, reason = "the hyper-connection oracle is used by a subset of the including test targets")]
fn hc_oracle_dot(a: &[f32], b: &[f32]) -> f32 {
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

#[allow(dead_code, reason = "the hyper-connection oracle is used by a subset of the including test targets")]
fn hc_oracle_sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[allow(dead_code, reason = "the hyper-connection oracle is used by a subset of the including test targets")]
fn hc_oracle_factor(streams: &[f32], eps: f32) -> f32 {
    1.0 / (hc_oracle_dot(streams, streams) / streams.len() as f32 + eps).sqrt()
}

#[allow(dead_code, reason = "the hyper-connection oracle is used by a subset of the including test targets")]
fn hc_oracle_stream_sum(weights: &[f32], streams: &[f32], hidden: usize) -> Vec<f32> {
    (0..hidden)
        .map(|d| {
            let mut sum = 0.0_f32;
            for (h, weight) in weights.iter().enumerate() {
                sum += weight * streams[h * hidden + d];
            }
            sum
        })
        .collect()
}

#[allow(dead_code, reason = "the hyper-connection oracle is used by a subset of the including test targets")]
fn hc_oracle_columns(comb: &mut [f32], hc: usize, eps: f32) {
    for k in 0..hc {
        let mut col_sum = 0.0_f32;
        for j in 0..hc {
            col_sum += comb[j * hc + k];
        }
        for j in 0..hc {
            comb[j * hc + k] /= col_sum + eps;
        }
    }
}

#[allow(dead_code, reason = "the hyper-connection oracle is used by a subset of the including test targets")]
#[allow(
    clippy::too_many_arguments,
    reason = "every hyper-connection constant is explicit in the oracle"
)]
fn hc_oracle_pre(
    streams: &[f32],
    hc_fn: &[f32],
    base: &[f32],
    scale: &[f32],
    hc: usize,
    iterations: u32,
    norm_eps: f32,
    eps: f32,
) -> (Vec<f32>, Vec<f32>) {
    let flat = streams.len();
    let hidden = flat / hc;
    let factor = hc_oracle_factor(streams, norm_eps);
    let mixes: Vec<f32> = (0..(2 + hc) * hc)
        .map(|i| hc_oracle_dot(&hc_fn[i * flat..(i + 1) * flat], streams) * factor)
        .collect();
    let pre: Vec<f32> = (0..hc)
        .map(|j| hc_oracle_sigmoid(mixes[j] * scale[0] + base[j]) + eps)
        .collect();
    let post: Vec<f32> = (0..hc)
        .map(|j| 2.0 * hc_oracle_sigmoid(mixes[j + hc] * scale[1] + base[j + hc]))
        .collect();
    let mut comb = vec![0.0_f32; hc * hc];
    for j in 0..hc {
        for k in 0..hc {
            let index = j * hc + k + 2 * hc;
            comb[j * hc + k] = mixes[index] * scale[2] + base[index];
        }
    }
    for j in 0..hc {
        let row = &mut comb[j * hc..(j + 1) * hc];
        let row_max = row.iter().fold(f32::NEG_INFINITY, |acc, v| acc.max(*v));
        for value in row.iter_mut() {
            *value = (*value - row_max).exp();
        }
        let mut row_sum = 0.0_f32;
        for value in row.iter() {
            row_sum += *value;
        }
        for value in row.iter_mut() {
            *value = *value / row_sum + eps;
        }
    }
    hc_oracle_columns(&mut comb, hc, eps);
    for _ in 1..iterations {
        for j in 0..hc {
            let row = &mut comb[j * hc..(j + 1) * hc];
            let mut row_sum = 0.0_f32;
            for value in row.iter() {
                row_sum += *value;
            }
            for value in row.iter_mut() {
                *value /= row_sum + eps;
            }
        }
        hc_oracle_columns(&mut comb, hc, eps);
    }
    let mut coefficients = pre.clone();
    coefficients.extend_from_slice(&post);
    coefficients.extend_from_slice(&comb);
    (hc_oracle_stream_sum(&pre, streams, hidden), coefficients)
}

#[allow(dead_code, reason = "the hyper-connection oracle is used by a subset of the including test targets")]
fn hc_oracle_post(sublayer: &[f32], old: &[f32], coefficients: &[f32], hc: usize) -> Vec<f32> {
    let hidden = sublayer.len();
    let post = &coefficients[hc..2 * hc];
    let comb = &coefficients[2 * hc..];
    let mut out = vec![0.0_f32; hc * hidden];
    for k in 0..hc {
        for d in 0..hidden {
            let mut sum = 0.0_f32;
            for j in 0..hc {
                sum += comb[j * hc + k] * old[j * hidden + d];
            }
            out[k * hidden + d] = post[k] * sublayer[d] + sum;
        }
    }
    out
}

#[allow(dead_code, reason = "the hyper-connection oracle is used by a subset of the including test targets")]
fn hc_oracle_head(
    streams: &[f32],
    hc_fn: &[f32],
    base: &[f32],
    scale: &[f32],
    hc: usize,
    norm_eps: f32,
    eps: f32,
) -> Vec<f32> {
    let flat = streams.len();
    let factor = hc_oracle_factor(streams, norm_eps);
    let pre: Vec<f32> = (0..hc)
        .map(|h| {
            let mix = hc_oracle_dot(&hc_fn[h * flat..(h + 1) * flat], streams);
            hc_oracle_sigmoid(mix * factor * scale[0] + base[h]) + eps
        })
        .collect();
    hc_oracle_stream_sum(&pre, streams, flat / hc)
}

#[allow(dead_code, reason = "the hyper-connection oracle is used by a subset of the including test targets")]
fn hc_oracle_attention(
    weights: &std::collections::BTreeMap<String, Vec<f32>>,
    layer: usize,
    hidden: &[f32],
) -> Vec<f32> {
    let h = 8_usize;
    let norm_w = &weights[&format!("layers.{layer}.attention.norm.weight")];
    let v_w = &weights[&format!("layers.{layer}.attention.value.weight")];
    let o_w = &weights[&format!("layers.{layer}.attention.output.weight")];
    let normed = cpu_oracle_rms_norm(hidden, norm_w, 1e-5);
    // One head and one token: softmax([score]) == [1.0], so context == value.
    let context = cpu_oracle_linear(&normed, v_w, h, h);
    let projected = cpu_oracle_linear(&context, o_w, h, h);
    hidden.iter().zip(projected.iter()).map(|(&l, &r)| l + r).collect()
}

#[allow(dead_code, reason = "the hyper-connection oracle is used by a subset of the including test targets")]
fn hc_oracle_experts(
    weights: &std::collections::BTreeMap<String, Vec<f32>>,
    layer: usize,
    input: &[f32],
) -> (Vec<(usize, f32, f32)>, Vec<f32>) {
    let h = 8_usize;
    let router_w = &weights[&format!("layers.{layer}.router.weight")];
    let scores = cpu_oracle_linear(input, router_w, h, 8);
    let mut ranked: Vec<(usize, f32)> = scores.into_iter().enumerate().collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let top = &ranked[..2];
    let max_score = top[0].1.max(top[1].1);
    let e0 = (top[0].1 - max_score).exp();
    let e1 = (top[1].1 - max_score).exp();
    let sum = e0 + e1;
    let selected = vec![(top[0].0, top[0].1, e0 / sum), (top[1].0, top[1].1, e1 / sum)];
    let mut combined = vec![0.0_f32; h];
    for &(expert, _, weight) in &selected {
        let gate_w = &weights[&format!("layers.{layer}.experts.{expert}.gate.weight")];
        let up_w = &weights[&format!("layers.{layer}.experts.{expert}.up.weight")];
        let down_w = &weights[&format!("layers.{layer}.experts.{expert}.down.weight")];
        let gate = cpu_oracle_linear(input, gate_w, h, h);
        let up = cpu_oracle_linear(input, up_w, h, h);
        let prod: Vec<f32> = gate.iter().zip(up.iter()).map(|(&g, &u)| cpu_oracle_silu(g) * u).collect();
        let down = cpu_oracle_linear(&prod, down_w, h, h);
        for (acc, &d) in combined.iter_mut().zip(down.iter()) {
            *acc += d * weight;
        }
    }
    (selected, combined)
}

#[allow(dead_code, reason = "the hyper-connection oracle is used by a subset of the including test targets")]
struct HcOracleSite {
    mixed: Vec<f32>,
    normed: Vec<f32>,
    coefficients: Vec<f32>,
    sublayer: Vec<f32>,
    streams: Vec<f32>,
}

#[allow(dead_code, reason = "the hyper-connection oracle is used by a subset of the including test targets")]
struct HcOracleTrace {
    embedding: Vec<f32>,
    /// `[layer][0 = attention site, 1 = feed-forward site]`.
    sites: [[HcOracleSite; 2]; 2],
    selected: [Vec<(usize, f32, f32)>; 2],
    collapsed: Vec<f32>,
    final_norm: Vec<f32>,
    logits: Vec<f32>,
    selected_token: TokenId,
}

#[allow(dead_code, reason = "the hyper-connection oracle is used by a subset of the including test targets")]
fn run_independent_hc_cpu_oracle(
    weights: &std::collections::BTreeMap<String, Vec<f32>>,
    token_id: u64,
    iterations: u32,
    norm_eps: f32,
    eps: f32,
    site_norm_eps: f32,
) -> HcOracleTrace {
    let (h, v, hc) = (8_usize, 16_usize, 2_usize);
    let t = token_id as usize;
    let embedding = weights["token_embedding.weight"][t * h..(t + 1) * h].to_vec();
    let mut streams: Vec<f32> = Vec::new();
    for _ in 0..hc {
        streams.extend_from_slice(&embedding);
    }
    let mut layers: Vec<[HcOracleSite; 2]> = Vec::new();
    let mut selected_all: Vec<Vec<(usize, f32, f32)>> = Vec::new();
    for layer in 0..2 {
        let run_site = |label: &str, streams: &mut Vec<f32>, ffn: bool| -> (HcOracleSite, Vec<(usize, f32, f32)>) {
            let fn_w = &weights[&format!("layers.{layer}.hc_{label}_fn")];
            let base = &weights[&format!("layers.{layer}.hc_{label}_base")];
            let scale = &weights[&format!("layers.{layer}.hc_{label}_scale")];
            let norm = &weights[&format!("layers.{layer}.hc_{label}_norm.weight")];
            let (mixed, coefficients) =
                hc_oracle_pre(streams, fn_w, base, scale, hc, iterations, norm_eps, eps);
            let normed = cpu_oracle_rms_norm(&mixed, norm, site_norm_eps);
            let (sublayer, selected) = if ffn {
                let (chosen, output) = hc_oracle_experts(weights, layer, &normed);
                (output, chosen)
            } else {
                (hc_oracle_attention(weights, layer, &normed), Vec::new())
            };
            let next = hc_oracle_post(&sublayer, streams, &coefficients, hc);
            *streams = next.clone();
            (
                HcOracleSite { mixed, normed, coefficients, sublayer, streams: next },
                selected,
            )
        };
        let (attention, _) = run_site("attn", &mut streams, false);
        let (feed_forward, selected) = run_site("ffn", &mut streams, true);
        layers.push([attention, feed_forward]);
        selected_all.push(selected);
    }
    let collapsed = hc_oracle_head(
        &streams,
        &weights["hc_head_fn"],
        &weights["hc_head_base"],
        &weights["hc_head_scale"],
        hc,
        norm_eps,
        eps,
    );
    let final_norm = cpu_oracle_rms_norm(&collapsed, &weights["final_norm.weight"], 1e-5);
    let logits = cpu_oracle_linear(&final_norm, &weights["lm_head.weight"], h, v);
    let selected_token = oracle_first_max(&logits);
    let mut layer_iter = layers.into_iter();
    let (first, second) = (layer_iter.next(), layer_iter.next());
    let mut selected_iter = selected_all.into_iter();
    let (s0, s1) = (selected_iter.next(), selected_iter.next());
    HcOracleTrace {
        embedding,
        sites: [first.expect("layer 0"), second.expect("layer 1")],
        selected: [s0.expect("layer 0 routing"), s1.expect("layer 1 routing")],
        collapsed,
        final_norm,
        logits,
        selected_token,
    }
}
