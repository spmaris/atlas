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
        let _rq = cpu_oracle_rotary(&q, 2, 10000.0, token_position);
        let _rk = cpu_oracle_rotary(&k, 2, 10000.0, token_position);
        let context = val;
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
    let selected_token = ok(select_next_token(&logits));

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
