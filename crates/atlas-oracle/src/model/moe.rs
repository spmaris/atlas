use crate::config::NumericsMode;
use crate::error::OracleError;
use crate::ops::{self, GateParams, Weight};
use crate::summary::{Stage, StageValue};

use super::loading::load_fp4;
use super::{Run, load_fp8, read_floats};

fn expert_forward(
    x: &[f32],
    w1: &Weight,
    w3: &Weight,
    w2: &Weight,
    limit: f32,
    route_weight: Option<f32>,
    mode: NumericsMode,
) -> Result<Vec<f32>, OracleError> {
    let gate = ops::linear(x, w1, mode)?;
    let up = ops::linear(x, w3, mode)?;
    let hidden: Vec<f32> = gate
        .iter()
        .zip(up.iter())
        .map(|(g, u)| {
            let activated = ops::swiglu(*g, *u, limit);
            let weighted = match route_weight {
                Some(weight) => weight * activated,
                None => activated,
            };
            ops::bf(mode, weighted)
        })
        .collect();
    ops::linear(&hidden, w2, mode)
}

pub(crate) fn moe_pos0(
    run: &Run<'_>,
    layer: usize,
    x: &[f32],
    stages: &mut Vec<Stage>,
) -> Result<Vec<f32>, OracleError> {
    let (ck, args, mode) = (run.checkpoint, run.args, run.mode);
    let prefix = format!("layers.{layer}.ffn");
    let inter = args.moe_inter_dim;
    let gate_weight = read_floats(
        ck,
        &format!("{prefix}.gate.weight"),
        &[args.n_routed_experts, args.dim],
    )?;
    let logits = ops::matvec_dense(x, &gate_weight, args.n_routed_experts, args.dim)?;

    let hash_layer = layer < args.n_hash_layers;
    let mut bias = None;
    let mut forced: Option<Vec<usize>> = None;
    if hash_layer {
        let name = format!("{prefix}.gate.tid2eid");
        let info = ck.expect(
            &name,
            &["I64", "I32"],
            &[args.vocab_size, args.n_activated_experts],
        )?;
        let width = if info.dtype == "I64" { 8 } else { 4 };
        let row_bytes = args.n_activated_experts * width;
        let bytes = ck.read(&name, u64::from(run.token) * row_bytes as u64, row_bytes)?;
        let mut ids = Vec::with_capacity(args.n_activated_experts);
        for chunk in bytes.chunks_exact(width) {
            let raw = if width == 8 {
                i64::from_le_bytes([
                    chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
                ])
            } else {
                i64::from(i32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
            };
            match usize::try_from(raw) {
                Ok(id) => ids.push(id),
                Err(_) => {
                    return Err(OracleError::InvalidRouting {
                        reason: "tid2eid holds a negative expert id",
                    });
                }
            }
        }
        forced = Some(ids);
    } else {
        bias = Some(read_floats(
            ck,
            &format!("{prefix}.gate.bias"),
            &[args.n_routed_experts],
        )?);
    }
    if let Some(pinned) = run.pins.get(&layer) {
        forced = Some(pinned.clone());
    }
    let params = GateParams {
        topk: args.n_activated_experts,
        score_func: args.score_func,
        route_scale: args.route_scale,
    };
    let routed = ops::route(&logits, bias.as_deref(), forced.as_deref(), &params)?;
    stages.push(Stage {
        name: format!("layer_{layer}_routing"),
        value: StageValue::Routing {
            ids: routed.ids.clone(),
            scores: routed.scores.clone(),
            weights: routed.weights.clone(),
        },
    });

    // The reference loops experts in ascending id order and accumulates into
    // an f32 `y` (model.py:635-640).
    let mut selected: Vec<(usize, f32)> = routed
        .ids
        .iter()
        .copied()
        .zip(routed.weights.iter().copied())
        .collect();
    selected.sort_by_key(|(id, _)| *id);
    let mut y = vec![0.0_f32; args.dim];
    for (id, weight) in selected {
        let expert = format!("{prefix}.experts.{id}");
        let w1 = load_fp4(ck, &format!("{expert}.w1"), inter, args.dim)?;
        let w3 = load_fp4(ck, &format!("{expert}.w3"), inter, args.dim)?;
        let w2 = load_fp4(ck, &format!("{expert}.w2"), args.dim, inter)?;
        let out = expert_forward(x, &w1, &w3, &w2, args.swiglu_limit, Some(weight), mode)?;
        for (slot, value) in y.iter_mut().zip(out.iter()) {
            *slot += value;
        }
    }

    let shared = format!("{prefix}.shared_experts");
    let w1 = load_fp8(ck, &format!("{shared}.w1"), inter, args.dim)?;
    let w3 = load_fp8(ck, &format!("{shared}.w3"), inter, args.dim)?;
    let w2 = load_fp8(ck, &format!("{shared}.w2"), args.dim, inter)?;
    let shared_out = expert_forward(x, &w1, &w3, &w2, args.swiglu_limit, None, mode)?;
    stages.push(Stage::tensor(
        format!("layer_{layer}_shared"),
        vec![args.dim],
        shared_out.clone(),
    ));
    for (slot, value) in y.iter_mut().zip(shared_out.iter()) {
        *slot += value;
    }
    for slot in y.iter_mut() {
        *slot = ops::bf(mode, *slot);
    }
    stages.push(Stage::tensor(
        format!("layer_{layer}_ffn_out"),
        vec![args.dim],
        y.clone(),
    ));
    Ok(y)
}
