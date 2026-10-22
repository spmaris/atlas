use std::fs;
use std::sync::{Arc, Mutex};

static TEST_LOCK: Mutex<()> = Mutex::new(());

use atlas_backends::{
    DeviceMemoryOperation, NumericalExecutionOperation, NumericalPrimitive, ReferenceDeviceMemory,
    ReferenceFaultPlan, ReleaseKind,
};
use atlas_checkpoint::{CheckpointIndex, CheckpointSource};
use atlas_core::{
    ActivationId, ExecutionContext, ExecutionTraceId, ModelPlan, NormalizationPlan,
    NormalizationPlanError, Operation, OperationKind, PlanError, RmsNormalizationPlan, StoredDType,
    TensorId, TensorRole, TensorSpec, TokenId, TokenPosition, WeightGroup, WeightGroupId,
    WeightGroupKind, WeightGroupMember,
};
use atlas_models::{
    ModelAdapter,
    synthetic::{SyntheticMoeAdapter, SyntheticMoeConfig},
};
use atlas_runtime::{
    ActivationStoreCapacity, CleanupStatus, DeviceStoreCapacity, HostStoreCapacity, OperationInput,
    Runtime, RuntimeDeviceCapacity, RuntimeError, SchedulerAction, SchedulerActionOutcome,
    SchedulerError, select_next_token,
};

fn ok<T, E: std::fmt::Debug>(result: Result<T, E>) -> T {
    match result {
        Ok(value) => value,
        Err(error) => panic!("unexpected error: {error:?}"),
    }
}

fn synthetic_tensor_values(name: &str, shape: &[u64]) -> Vec<f32> {
    let count = shape.iter().product::<u64>() as usize;
    let mut values = Vec::with_capacity(count);
    if name == "token_embedding.weight" {
        for index in 0..count {
            let token = (index / 8) as f32;
            let dim = (index % 8) as f32;
            values.push((token + 1.0) * 0.125 + (dim - 3.5) * 0.25);
        }
    } else if name.ends_with(".attention.norm.weight") {
        for index in 0..count {
            let layer = if name.starts_with("layers.0.") {
                0.0_f32
            } else {
                1.0_f32
            };
            values.push(1.0 + 0.05 * (index as f32 + layer));
        }
    } else if name.contains(".attention.") {
        let proj_bias = if name.contains(".query.") {
            0.1_f32
        } else if name.contains(".key.") {
            -0.05_f32
        } else if name.contains(".value.") {
            0.15_f32
        } else {
            0.2_f32
        };
        let layer_scale = if name.starts_with("layers.0.") {
            1.0_f32
        } else {
            0.75_f32
        };
        for index in 0..count {
            let row = index / 8;
            let col = index % 8;
            let diag = if row == col { 0.5_f32 } else { 0.0_f32 };
            let off = (((row * 3 + col * 5) % 7) as f32 - 3.0) * 0.02;
            values.push(layer_scale * (diag + off + proj_bias * 0.05));
        }
    } else if name == "layers.0.router.weight" {
        // Make experts 5 and 2 clearly win on layer 0 for token 3 at position 4.
        for expert in 0..8 {
            let boost = match expert {
                5 => 3.0_f32,
                2 => 2.0_f32,
                7 => 0.5_f32,
                _ => -0.25_f32 * (expert as f32 + 1.0),
            };
            for col in 0..8 {
                values.push(if col == 0 {
                    boost
                } else {
                    0.01 * (col as f32) * (expert as f32 + 1.0)
                });
            }
        }
    } else if name == "layers.1.router.weight" {
        // Make experts 6 and 1 clearly win on layer 1.
        for expert in 0..8 {
            let boost = match expert {
                6 => 3.5_f32,
                1 => 1.75_f32,
                4 => 0.25_f32,
                _ => -0.3_f32 * (expert as f32 + 1.0),
            };
            for col in 0..8 {
                values.push(if col == 0 {
                    boost
                } else {
                    -0.01 * (col as f32) * (expert as f32 + 1.0)
                });
            }
        }
    } else if name.contains(".experts.") {
        let layer = if name.starts_with("layers.0.") {
            0_usize
        } else {
            1_usize
        };
        let expert = name
            .split(".experts.")
            .nth(1)
            .and_then(|rest| rest.split('.').next())
            .and_then(|digits| digits.parse::<usize>().ok())
            .unwrap_or(0);
        let proj = if name.ends_with(".gate.weight") {
            1.0_f32
        } else if name.ends_with(".up.weight") {
            1.25_f32
        } else {
            0.8_f32
        };
        for index in 0..count {
            let row = index / 8;
            let col = index % 8;
            let diag = if row == col {
                0.2_f32 * proj * (1.0 + 0.1 * expert as f32 + 0.05 * layer as f32)
            } else {
                0.01_f32 * (((row + col + expert + layer) % 5) as f32 - 2.0)
            };
            values.push(diag);
        }
    } else if name == "final_norm.weight" {
        for index in 0..count {
            values.push(1.0 + 0.1 * (index as f32));
        }
    } else if name == "lm_head.weight" {
        for vocab in 0..16 {
            for col in 0..8 {
                // Make vocabulary entry 11 have a strong positive alignment
                let scale = if vocab == 11 {
                    2.5_f32
                } else {
                    ((vocab as f32) - 8.0) * 0.15
                };
                values.push(scale * (1.0 + 0.05 * col as f32));
            }
        }
    } else {
        values.resize(count, 0.0);
    }
    values
}

fn synthetic_tensor_declarations(config: &SyntheticMoeConfig) -> Vec<(String, Vec<u64>)> {
    let h = u64::from(config.hidden_size());
    let v = u64::from(config.vocabulary_size());
    let e = u64::from(config.experts());
    let mut list = vec![("token_embedding.weight".to_owned(), vec![v, h])];
    for layer in 0..config.layers() {
        list.push((format!("layers.{layer}.attention.norm.weight"), vec![h]));
        for proj in ["query", "key", "value", "output"] {
            list.push((
                format!("layers.{layer}.attention.{proj}.weight"),
                vec![h, h],
            ));
        }
        list.push((format!("layers.{layer}.router.weight"), vec![e, h]));
        for expert in 0..config.experts() {
            for proj in ["gate", "up", "down"] {
                list.push((
                    format!("layers.{layer}.experts.{expert}.{proj}.weight"),
                    vec![h, h],
                ));
            }
        }
    }
    list.push(("final_norm.weight".to_owned(), vec![h]));
    list.push(("lm_head.weight".to_owned(), vec![v, h]));
    list
}

fn build_synthetic_checkpoint(
    config: &SyntheticMoeConfig,
) -> (
    tempfile::TempDir,
    CheckpointIndex,
    std::collections::BTreeMap<String, Vec<f32>>,
) {
    let dir = ok(tempfile::tempdir());
    let mut header = serde_json::Map::new();
    let mut payload = Vec::new();
    let mut weights = std::collections::BTreeMap::new();
    for (name, shape) in synthetic_tensor_declarations(config) {
        let values = synthetic_tensor_values(&name, &shape);
        let start = payload.len();
        for &value in &values {
            payload.extend_from_slice(&value.to_le_bytes());
        }
        let end = payload.len();
        header.insert(
            name.clone(),
            serde_json::json!({
                "dtype": "F32",
                "shape": shape,
                "data_offsets": [start, end]
            }),
        );
        weights.insert(name, values);
    }
    let header_bytes = ok(serde_json::to_vec(&header));
    let mut file_bytes = (header_bytes.len() as u64).to_le_bytes().to_vec();
    file_bytes.extend_from_slice(&header_bytes);
    file_bytes.extend_from_slice(&payload);
    let path = dir.path().join("synthetic.safetensors");
    ok(fs::write(&path, file_bytes));
    let index = ok(CheckpointIndex::open(CheckpointSource::SingleFile(path)));
    (dir, index, weights)
}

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

fn read_f32_activation(runtime: &Runtime<ReferenceDeviceMemory>, id: ActivationId) -> Vec<f32> {
    let activation = runtime
        .activation_store()
        .activation(id)
        .expect("committed activation");
    let span = activation.span();
    let bytes = ok(runtime.device_memory().read_allocation_bytes(
        activation.allocations()[span.allocation_index()].allocation(),
        span.offset(),
        span.length(),
    ));
    bytes
        .chunks_exact(4)
        .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
        .collect()
}

#[test]
fn select_next_token_breaks_ties_toward_lower_token_id_and_rejects_non_finite_logits() {
    let _guard = ok(TEST_LOCK.lock());
    assert!(matches!(
        select_next_token(&[]),
        Err(RuntimeError::EmptyLogitsSelection)
    ));
    assert_eq!(
        ok(select_next_token(&[-2.0, 3.5, 1.0, 3.5, 3.499])),
        TokenId::new(1)
    );
    assert_eq!(ok(select_next_token(&[-5.0, -5.0, -5.0])), TokenId::new(0));
    // A trailing NaN after a valid maximum must still be rejected before publishing a token.
    assert!(matches!(
        select_next_token(&[10.0, 20.0, f32::NAN]),
        Err(RuntimeError::NonFiniteLogit {
            vocabulary_index: 2,
            ..
        })
    ));
    assert!(matches!(
        select_next_token(&[1.0, f32::INFINITY, 2.0]),
        Err(RuntimeError::NonFiniteLogit {
            vocabulary_index: 1,
            ..
        })
    ));
    assert!(matches!(
        select_next_token(&[f32::NEG_INFINITY, 2.0]),
        Err(RuntimeError::NonFiniteLogit {
            vocabulary_index: 0,
            ..
        })
    ));
}

#[test]
fn normalization_plan_validates_geometry_epsilon_and_weight_contract() {
    let _guard = ok(TEST_LOCK.lock());
    assert!(matches!(
        RmsNormalizationPlan::new(0, 1e-5),
        Err(NormalizationPlanError::Geometry)
    ));
    assert!(matches!(
        RmsNormalizationPlan::new(u64::MAX, 1e-5),
        Err(NormalizationPlanError::Geometry)
    ));
    for bad_eps in [0.0_f32, -1e-5, f32::NAN, f32::INFINITY] {
        assert!(matches!(
            RmsNormalizationPlan::new(8, bad_eps),
            Err(NormalizationPlanError::Epsilon)
        ));
    }
    let norm_plan = ok(RmsNormalizationPlan::new(8, 1e-5));
    let tensor_id = TensorId::new(1);
    let group_id = WeightGroupId::new(1);
    let bad_shape_tensor = TensorSpec::new(
        tensor_id,
        "final_norm.weight",
        vec![4],
        StoredDType::F32,
        None,
    );
    let group = WeightGroup::new(
        group_id,
        WeightGroupKind::Normalization,
        vec![WeightGroupMember::new(tensor_id, TensorRole::Normalization)],
    );
    assert!(matches!(
        ModelPlan::new(
            "bad-norm",
            vec![bad_shape_tensor],
            vec![group],
            vec![Operation::with_normalization(
                group_id,
                NormalizationPlan::Rms(norm_plan),
            )],
        ),
        Err(PlanError::Normalization {
            operation: 0,
            source: NormalizationPlanError::Contract
        })
    ));
}

#[test]
fn scheduler_and_memory_only_runtime_enforce_residual_and_final_normalization_contracts() {
    let _guard = ok(TEST_LOCK.lock());
    let config = SyntheticMoeConfig::tiny();
    let (_dir, checkpoint, _) = build_synthetic_checkpoint(&config);
    let plan = ok(SyntheticMoeAdapter.build_plan(&config, &checkpoint));
    let mut runtime = ok(Runtime::new(
        plan,
        checkpoint,
        HostStoreCapacity::new(65536),
        ok(RuntimeDeviceCapacity::new(
            DeviceStoreCapacity::new(65536),
            ActivationStoreCapacity::new(1024),
        )),
        ReferenceDeviceMemory::with_reported_capacity(131_072),
    ));
    let execution = ExecutionContext::new(
        ExecutionTraceId::new(41),
        TokenId::new(2),
        TokenPosition::new(0),
    );

    assert!(matches!(
        runtime.next_actions(
            4,
            Some(OperationInput::Activation {
                execution,
                activation: ActivationId::new(0),
            }),
            None,
        ),
        Err(RuntimeError::Scheduler(
            SchedulerError::InappropriateOperationInput { operation: 4, .. }
        ))
    ));
    let residual_actions = ok(runtime.next_actions(
        4,
        Some(OperationInput::Residual {
            execution,
            left: ActivationId::new(0),
            right: ActivationId::new(1),
        }),
        None,
    ));
    assert_eq!(residual_actions.len(), 1);
    assert!(matches!(
        runtime.execute_scheduler_action(residual_actions[0].clone()),
        Err(RuntimeError::ResidualExecutionBackendRequired { operation: 4 })
    ));
    assert!(matches!(
        runtime.execute_scheduler_action(SchedulerAction::Execute {
            operation_index: 9,
            input: OperationInput::Activation {
                execution,
                activation: ActivationId::new(0),
            },
        }),
        Err(RuntimeError::NormalizationExecutionBackendRequired { operation: 9 })
    ));
}

#[test]
fn synthetic_forward_pass_matches_independent_cpu_oracle_at_every_stage_and_leaves_only_logits() {
    let _guard = ok(TEST_LOCK.lock());
    let config = SyntheticMoeConfig::tiny();
    assert_eq!(config.layers(), 2);
    assert_eq!(config.experts(), 8);
    assert_eq!(config.top_k(), 2);
    assert_eq!(config.hidden_size(), 8);
    assert_eq!(config.vocabulary_size(), 16);

    let (_dir, checkpoint, weights) = build_synthetic_checkpoint(&config);
    let plan = ok(SyntheticMoeAdapter.build_plan(&config, &checkpoint));
    assert_eq!(
        plan.operations()
            .iter()
            .map(Operation::kind)
            .cloned()
            .collect::<Vec<_>>(),
        vec![
            OperationKind::Embedding,
            OperationKind::Attention { layer: 0 },
            OperationKind::Routing { layer: 0 },
            OperationKind::SparseExperts { layer: 0 },
            OperationKind::Residual { layer: 0 },
            OperationKind::Attention { layer: 1 },
            OperationKind::Routing { layer: 1 },
            OperationKind::SparseExperts { layer: 1 },
            OperationKind::Residual { layer: 1 },
            OperationKind::FinalNormalization,
            OperationKind::LanguageModelHead,
        ]
    );

    let execution = ExecutionContext::new(
        ExecutionTraceId::new(5001),
        TokenId::new(3),
        TokenPosition::new(4),
    );
    let oracle = run_independent_cpu_oracle(&weights, 3, 4);

    {
        let (_dir2, checkpoint2, _) = build_synthetic_checkpoint(&config);
        let plan2 = ok(SyntheticMoeAdapter.build_plan(&config, &checkpoint2));
        let mut step_runtime = ok(Runtime::new(
            plan2,
            checkpoint2,
            HostStoreCapacity::new(65536),
            ok(RuntimeDeviceCapacity::new(
                DeviceStoreCapacity::new(65536),
                ActivationStoreCapacity::new(512),
            )),
            ReferenceDeviceMemory::with_reported_capacity(131_072),
        ));
        let mut emb_act = None;
        for action in
            ok(step_runtime.next_actions(0, Some(OperationInput::Token { execution }), None))
        {
            if let SchedulerActionOutcome::Executed { activation, .. } =
                ok(step_runtime.execute_embedding_scheduler_action(action))
            {
                emb_act = Some(activation);
            }
        }
        let emb_act = emb_act.expect("embedding activation");
        assert_eq!(
            read_f32_activation(&step_runtime, emb_act),
            oracle.embedding
        );

        let mut current = emb_act;
        for layer in 0..2_usize {
            let attn_op = 1 + layer * 4;
            let route_op = 2 + layer * 4;
            let expert_op = 3 + layer * 4;
            let residual_op = 4 + layer * 4;

            let mut attn_act = None;
            for action in ok(step_runtime.next_actions(
                attn_op,
                Some(OperationInput::Activation {
                    execution,
                    activation: current,
                }),
                None,
            )) {
                if let SchedulerActionOutcome::Executed { activation, .. } =
                    ok(step_runtime.execute_attention_scheduler_action(action))
                {
                    attn_act = Some(activation);
                }
            }
            let attn_act = attn_act.expect("attention activation");
            ok(step_runtime.evict_activation(current));
            for (a, b) in read_f32_activation(&step_runtime, attn_act)
                .iter()
                .zip(oracle.layer_attention[layer].iter())
            {
                assert!((a - b).abs() < 1e-6, "layer {layer} attention {a} vs {b}");
            }

            let mut token_exec = atlas_runtime::TokenExecution::new(execution);
            let (decision, expert_outcome) =
                ok(token_exec.route_and_execute(&mut step_runtime, route_op, expert_op, attn_act));
            let _ = token_exec.finish();
            let expert_act = match expert_outcome {
                SchedulerActionOutcome::Executed { activation, .. } => activation,
                _ => panic!("expected expert output"),
            };
            let candidates: Vec<_> = step_runtime.plan().operations()[expert_op]
                .routed_weight_groups()
                .expect("routed")
                .candidates()
                .collect();
            for (sel, &(expected_expert, expected_raw, expected_norm)) in decision
                .selections()
                .zip(oracle.layer_selected_experts[layer].iter())
            {
                assert_eq!(sel.group(), candidates[expected_expert]);
                assert!((sel.raw_score() - expected_raw).abs() < 1e-6);
                assert!((sel.normalized_weight().expect("norm") - expected_norm).abs() < 1e-6);
            }
            for (a, b) in read_f32_activation(&step_runtime, expert_act)
                .iter()
                .zip(oracle.layer_expert_out[layer].iter())
            {
                assert!((a - b).abs() < 1e-6, "layer {layer} expert {a} vs {b}");
            }

            let mut res_act = None;
            for action in ok(step_runtime.next_actions(
                residual_op,
                Some(OperationInput::Residual {
                    execution,
                    left: attn_act,
                    right: expert_act,
                }),
                None,
            )) {
                if let SchedulerActionOutcome::Executed { activation, .. } =
                    ok(step_runtime.execute_residual_scheduler_action(action))
                {
                    res_act = Some(activation);
                }
            }
            let res_act = res_act.expect("residual activation");
            ok(step_runtime.evict_activation(attn_act));
            ok(step_runtime.evict_activation(expert_act));
            for (a, b) in read_f32_activation(&step_runtime, res_act)
                .iter()
                .zip(oracle.layer_residual[layer].iter())
            {
                assert!((a - b).abs() < 1e-6, "layer {layer} residual {a} vs {b}");
            }
            current = res_act;
        }

        let mut norm_act = None;
        for action in ok(step_runtime.next_actions(
            9,
            Some(OperationInput::Activation {
                execution,
                activation: current,
            }),
            None,
        )) {
            if let SchedulerActionOutcome::Executed { activation, .. } =
                ok(step_runtime.execute_final_normalization_scheduler_action(action))
            {
                norm_act = Some(activation);
            }
        }
        let norm_act = norm_act.expect("final norm activation");
        ok(step_runtime.evict_activation(current));
        for (a, b) in read_f32_activation(&step_runtime, norm_act)
            .iter()
            .zip(oracle.final_norm.iter())
        {
            assert!((a - b).abs() < 1e-6, "final norm {a} vs {b}");
        }
    }

    // Now run the complete coordinator under a tight activation budget (256 bytes:
    // enough for attention/expert peak intermediates + 64-byte logits, far smaller
    // than retaining all operation outputs).
    let mut runtime = ok(Runtime::new(
        plan,
        checkpoint,
        HostStoreCapacity::new(65536),
        ok(RuntimeDeviceCapacity::new(
            DeviceStoreCapacity::new(65536),
            ActivationStoreCapacity::new(256),
        )),
        ReferenceDeviceMemory::with_reported_capacity(131_072),
    ));

    let outcome = ok(runtime.execute_single_token_forward(execution));
    assert_eq!(outcome.selected_token(), oracle.selected_token);
    assert_eq!(outcome.selected_token(), TokenId::new(11));

    assert_eq!(runtime.activation_store().resident_bytes(), 64);
    assert_eq!(runtime.activation_store().reserved_bytes(), 0);
    assert_eq!(runtime.activation_store().quarantined_bytes(), 0);
    assert!(
        runtime
            .activation_store()
            .activation(outcome.logits())
            .is_some()
    );
    let actual_logits = read_f32_activation(&runtime, outcome.logits());
    for (a, b) in actual_logits.iter().zip(oracle.logits.iter()) {
        assert!((a - b).abs() < 1e-5, "logit {a} vs {b}");
    }

    for layer in 0..2_u32 {
        let expert_op = 3 + (layer as usize) * 4;
        let candidates: Vec<_> = runtime.plan().operations()[expert_op]
            .routed_weight_groups()
            .expect("candidates")
            .candidates()
            .collect();
        let selected_indices: Vec<usize> = oracle.layer_selected_experts[layer as usize]
            .iter()
            .map(|&(idx, _, _)| idx)
            .collect();
        for (idx, &group) in candidates.iter().enumerate() {
            let state = runtime.residency_state(group).expect("residency state");
            if selected_indices.contains(&idx) {
                assert_eq!(state.host(), atlas_runtime::TierState::Resident);
                assert_eq!(state.device(), atlas_runtime::TierState::Resident);
            } else {
                assert_eq!(state.host(), atlas_runtime::TierState::Absent);
                assert_eq!(state.device(), atlas_runtime::TierState::Absent);
            }
        }
    }

    let summary = outcome.summary();
    assert_eq!(summary.execution, execution);
    assert!(summary.expert_execution_attempted);
    assert_eq!(summary.selected_expert_count, 4);
    assert_eq!(summary.executed_expert_count, 4);
    assert_eq!(summary.storage_hits, 4);
    assert_eq!(summary.ram_hits, 0);
    assert_eq!(summary.vram_hits, 0);
    assert_eq!(summary.score_readback_bytes, 64);
    assert_eq!(summary.quarantined_bytes, 0);
    assert_eq!(summary.cleanup, CleanupStatus::Released);
    assert!(!summary.failed);
    // Total bytes loaded on cold run:
    // embedding (512) + 2 * attn (2112) + 2 * router (512) + 4 * expert (3072) + final_norm (32) + lm_head (512) = 6752 bytes.
    assert_eq!(summary.checkpoint_bytes, 6752);
    assert_eq!(summary.h2d_bytes, 6752);

    ok(runtime.evict_activation(outcome.logits()));
    let layer0_candidates: Vec<_> = runtime.plan().operations()[3]
        .routed_weight_groups()
        .expect("candidates")
        .candidates()
        .collect();
    let layer0_first = layer0_candidates[oracle.layer_selected_experts[0][0].0];
    let layer0_second = layer0_candidates[oracle.layer_selected_experts[0][1].0];
    ok(runtime.evict_device_group(layer0_first));
    ok(runtime.evict_device_group(layer0_second));
    ok(runtime.evict_host_group(layer0_second));

    let execution2 = ExecutionContext::new(
        ExecutionTraceId::new(5002),
        TokenId::new(3),
        TokenPosition::new(4),
    );
    let outcome2 = ok(runtime.execute_single_token_forward(execution2));
    assert_eq!(outcome2.selected_token(), oracle.selected_token);
    let summary2 = outcome2.summary();
    assert_eq!(summary2.execution, execution2);
    assert_eq!(summary2.selected_expert_count, 4);
    assert_eq!(summary2.executed_expert_count, 4);
    assert_eq!(summary2.vram_hits, 2);
    assert_eq!(summary2.ram_hits, 1);
    assert_eq!(summary2.storage_hits, 1);
    assert_eq!(summary2.checkpoint_bytes, 768);
    assert_eq!(summary2.h2d_bytes, 1536);
}

#[test]
fn forward_pass_emits_correlated_structured_events_and_single_token_summary() {
    use tracing_subscriber::layer::SubscriberExt;

    let _guard = ok(TEST_LOCK.lock());
    #[derive(Default, Clone)]
    struct EventCapture {
        events: Arc<Mutex<Vec<(String, String)>>>,
    }
    struct FieldVisitor(Vec<(String, String)>, String);
    impl tracing::field::Visit for FieldVisitor {
        fn record_str(&mut self, field: &tracing::field::Field, value: &str) {
            if field.name() == "message" {
                self.1 = value.to_owned();
            } else {
                self.0.push((field.name().to_owned(), value.to_owned()));
            }
        }
        fn record_u64(&mut self, field: &tracing::field::Field, value: u64) {
            self.0.push((field.name().to_owned(), value.to_string()));
        }
        fn record_u128(&mut self, field: &tracing::field::Field, value: u128) {
            self.0.push((field.name().to_owned(), value.to_string()));
        }
        fn record_bool(&mut self, field: &tracing::field::Field, value: bool) {
            self.0.push((field.name().to_owned(), value.to_string()));
        }
        fn record_debug(&mut self, field: &tracing::field::Field, value: &dyn std::fmt::Debug) {
            if field.name() == "message" {
                self.1 = format!("{value:?}");
            } else {
                self.0.push((field.name().to_owned(), format!("{value:?}")));
            }
        }
    }
    impl<S: tracing::Subscriber> tracing_subscriber::Layer<S> for EventCapture {
        fn on_event(
            &self,
            event: &tracing::Event<'_>,
            _ctx: tracing_subscriber::layer::Context<'_, S>,
        ) {
            let mut visitor = FieldVisitor(Vec::new(), String::new());
            event.record(&mut visitor);
            let joined = visitor
                .0
                .into_iter()
                .map(|(k, v)| format!("{k}={v}"))
                .collect::<Vec<_>>()
                .join(" ");
            if let Ok(mut guard) = self.events.lock() {
                guard.push((visitor.1, joined));
            }
        }
    }

    let config = SyntheticMoeConfig::tiny();
    let (_dir, checkpoint, _) = build_synthetic_checkpoint(&config);
    let plan = ok(SyntheticMoeAdapter.build_plan(&config, &checkpoint));
    let mut runtime = ok(Runtime::new(
        plan,
        checkpoint,
        HostStoreCapacity::new(65536),
        ok(RuntimeDeviceCapacity::new(
            DeviceStoreCapacity::new(65536),
            ActivationStoreCapacity::new(256),
        )),
        ReferenceDeviceMemory::with_reported_capacity(131_072),
    ));
    let capture = EventCapture::default();
    let subscriber = tracing_subscriber::registry().with(capture.clone());
    let execution = ExecutionContext::new(
        ExecutionTraceId::new(8842),
        TokenId::new(3),
        TokenPosition::new(4),
    );
    let outcome = tracing::subscriber::with_default(subscriber, || {
        ok(runtime.execute_single_token_forward(execution))
    });
    assert_eq!(outcome.selected_token(), TokenId::new(11));

    let events = ok(capture.events.lock()).clone();
    let summary_events: Vec<_> = events
        .iter()
        .filter(|(msg, _)| msg == "token routing summary")
        .collect();
    assert_eq!(summary_events.len(), 1);
    assert!(summary_events[0].1.contains("execution_trace_id=8842"));
    assert!(summary_events[0].1.contains("token_position=4"));
    assert!(summary_events[0].1.contains("token_id=3"));
    assert!(summary_events[0].1.contains("selected_expert_count=4"));
    assert!(summary_events[0].1.contains("executed_expert_count=4"));
    assert!(
        summary_events[0]
            .1
            .contains("scope=routing_and_selected_experts")
    );

    let resolution_events: Vec<_> = events
        .iter()
        .filter(|(msg, _)| msg == "selected weight resolution")
        .collect();
    assert_eq!(resolution_events.len(), 4);
    for (_, fields) in &resolution_events {
        assert!(fields.contains("execution_trace_id=8842"));
        assert!(fields.contains("token_position=4"));
        assert!(fields.contains("initial_source=StorageLoad"));
        assert!(fields.contains("movement_path=StorageToHostToDevice"));
    }

    let expert_events: Vec<_> = events
        .iter()
        .filter(|(msg, _)| msg == "expert execution finished")
        .collect();
    assert_eq!(expert_events.len(), 4);
    for (_, fields) in &expert_events {
        assert!(fields.contains("execution_trace_id=8842"));
        assert!(fields.contains("token_position=4"));
        assert!(fields.contains("execution_source=device_resident"));
    }
}

#[test]
fn forward_pass_cleans_up_intermediate_activations_and_quarantines_uncertain_releases_on_faults() {
    let _guard = ok(TEST_LOCK.lock());
    let config = SyntheticMoeConfig::tiny();
    let execution = ExecutionContext::new(
        ExecutionTraceId::new(9900),
        TokenId::new(3),
        TokenPosition::new(4),
    );

    {
        let (_dir, checkpoint, _) = build_synthetic_checkpoint(&config);
        let plan = ok(SyntheticMoeAdapter.build_plan(&config, &checkpoint));
        // Layer 0 attention uses 1 ResidualAdd; layer 0 sparse experts (top-2) uses 1 ResidualAdd;
        // Layer 0 Residual operation is the 3rd ResidualAdd call!
        let faults = ReferenceFaultPlan::new().fail_numerical_on_call(
            NumericalPrimitive::Residual,
            NumericalExecutionOperation::Execute,
            3,
        );
        let mut runtime = ok(Runtime::new(
            plan,
            checkpoint,
            HostStoreCapacity::new(65536),
            ok(RuntimeDeviceCapacity::new(
                DeviceStoreCapacity::new(65536),
                ActivationStoreCapacity::new(256),
            )),
            ReferenceDeviceMemory::with_reported_capacity_and_fault_plan(131_072, faults),
        ));
        let err = runtime
            .execute_single_token_forward(execution)
            .expect_err("residual fault");
        assert!(matches!(
            err,
            RuntimeError::ResidualBackend {
                operation: 4,
                phase: NumericalExecutionOperation::Execute,
                ..
            }
        ));
        assert_eq!(runtime.activation_store().resident_bytes(), 0);
        assert_eq!(runtime.activation_store().reserved_bytes(), 0);
        assert_eq!(runtime.activation_store().quarantined_bytes(), 0);
    }

    {
        let (_dir, checkpoint, _) = build_synthetic_checkpoint(&config);
        let plan = ok(SyntheticMoeAdapter.build_plan(&config, &checkpoint));
        // Layer 0 and Layer 1 attention each run 1 RmsNormalization; FinalNormalization is call 3.
        let faults = ReferenceFaultPlan::new().fail_numerical_on_call(
            NumericalPrimitive::RmsNormalization,
            NumericalExecutionOperation::Synchronize,
            3,
        );
        let mut runtime = ok(Runtime::new(
            plan,
            checkpoint,
            HostStoreCapacity::new(65536),
            ok(RuntimeDeviceCapacity::new(
                DeviceStoreCapacity::new(65536),
                ActivationStoreCapacity::new(256),
            )),
            ReferenceDeviceMemory::with_reported_capacity_and_fault_plan(131_072, faults),
        ));
        let err = runtime
            .execute_single_token_forward(execution)
            .expect_err("final norm fault");
        assert!(matches!(
            err,
            RuntimeError::NormalizationBackend {
                operation: 9,
                phase: NumericalExecutionOperation::Synchronize,
                ..
            }
        ));
        assert_eq!(runtime.activation_store().resident_bytes(), 0);
        assert_eq!(runtime.activation_store().reserved_bytes(), 0);
        assert_eq!(runtime.activation_store().quarantined_bytes(), 0);
    }

    {
        let (_dir, checkpoint, _) = build_synthetic_checkpoint(&config);
        let plan = ok(SyntheticMoeAdapter.build_plan(&config, &checkpoint));
        // Router readback runs on call 1 (layer 0) and call 2 (layer 1); logits readback is call 3.
        // We first count how many release calls happen before logits cleanup by running only the readback fault.
        let count_faults = ReferenceFaultPlan::new().fail_router_readback_on_call(3);
        let mut count_runtime = ok(Runtime::new(
            plan,
            checkpoint,
            HostStoreCapacity::new(65536),
            ok(RuntimeDeviceCapacity::new(
                DeviceStoreCapacity::new(65536),
                ActivationStoreCapacity::new(256),
            )),
            ReferenceDeviceMemory::with_reported_capacity_and_fault_plan(131_072, count_faults),
        ));
        let probe = count_runtime.device_memory().probe();
        let err = count_runtime
            .execute_single_token_forward(execution)
            .expect_err("logits readback fault");
        assert!(matches!(
            err,
            RuntimeError::LogitsReadback { operation: 10, .. }
        ));
        assert_eq!(count_runtime.activation_store().resident_bytes(), 0);
        let release_calls = ok(probe.events())
            .iter()
            .filter(|e| e.operation() == DeviceMemoryOperation::Release)
            .count() as u64;

        let (_dir2, checkpoint2, _) = build_synthetic_checkpoint(&config);
        let plan2 = ok(SyntheticMoeAdapter.build_plan(&config, &checkpoint2));
        let combined_faults = ReferenceFaultPlan::new()
            .fail_router_readback_on_call(3)
            .fail_release_on_call(release_calls);
        let mut runtime = ok(Runtime::new(
            plan2,
            checkpoint2,
            HostStoreCapacity::new(65536),
            ok(RuntimeDeviceCapacity::new(
                DeviceStoreCapacity::new(65536),
                ActivationStoreCapacity::new(256),
            )),
            ReferenceDeviceMemory::with_reported_capacity_and_fault_plan(131_072, combined_faults),
        ));
        let probe2 = runtime.device_memory().probe();
        let combined_err = runtime
            .execute_single_token_forward(execution)
            .expect_err("primary + secondary cleanup error");
        assert!(matches!(
            combined_err,
            RuntimeError::ForwardCleanup {
                primary,
                secondary,
            } if matches!(*primary, RuntimeError::LogitsReadback { operation: 10, .. })
                && matches!(*secondary, RuntimeError::ActivationRelease { .. })
        ));
        assert_eq!(runtime.activation_store().resident_bytes(), 0);
        assert_eq!(runtime.activation_store().reserved_bytes(), 0);
        assert_eq!(runtime.activation_store().quarantined_bytes(), 64);
        assert!(
            ok(probe2.events())
                .iter()
                .any(|e| e.release_kind() == Some(ReleaseKind::DropFallback))
        );
    }

    for successful_commits in [0_usize, 1, 5, 10, 20, 35, 42, 43] {
        let (_dir, checkpoint, _) = build_synthetic_checkpoint(&config);
        let plan = ok(SyntheticMoeAdapter.build_plan(&config, &checkpoint));
        let mut runtime = ok(Runtime::new(
            plan,
            checkpoint,
            HostStoreCapacity::new(65536),
            ok(RuntimeDeviceCapacity::new(
                DeviceStoreCapacity::new(65536),
                ActivationStoreCapacity::new(256),
            )),
            ReferenceDeviceMemory::with_reported_capacity(131_072),
        ));
        if successful_commits == 0 {
            let bad_exec = ExecutionContext::new(
                ExecutionTraceId::new(1),
                TokenId::new(99),
                TokenPosition::new(0),
            );
            assert!(matches!(
                runtime.execute_single_token_forward(bad_exec),
                Err(RuntimeError::EmbeddingTokenOutOfBounds { .. })
            ));
            assert_eq!(runtime.activation_store().resident_bytes(), 0);
            assert_eq!(runtime.activation_store().reserved_bytes(), 0);
        } else {
            let alloc_fault =
                ReferenceFaultPlan::new().fail_allocate_on_call(successful_commits as u64);
            let (_dir3, checkpoint3, _) = build_synthetic_checkpoint(&config);
            let plan3 = ok(SyntheticMoeAdapter.build_plan(&config, &checkpoint3));
            let mut fault_runtime = ok(Runtime::new(
                plan3,
                checkpoint3,
                HostStoreCapacity::new(65536),
                ok(RuntimeDeviceCapacity::new(
                    DeviceStoreCapacity::new(65536),
                    ActivationStoreCapacity::new(256),
                )),
                ReferenceDeviceMemory::with_reported_capacity_and_fault_plan(131_072, alloc_fault),
            ));
            assert!(
                fault_runtime
                    .execute_single_token_forward(execution)
                    .is_err(),
                "allocate fault {successful_commits}"
            );
            assert_eq!(fault_runtime.activation_store().resident_bytes(), 0);
            assert_eq!(fault_runtime.activation_store().reserved_bytes(), 0);
        }
    }
}

#[test]
fn non_finite_lm_head_weights_fail_selection_and_clean_up_logits_activation() {
    let _guard = ok(TEST_LOCK.lock());
    let config = SyntheticMoeConfig::tiny();
    let (dir, _checkpoint, mut weights) = build_synthetic_checkpoint(&config);
    weights.get_mut("lm_head.weight").expect("lm_head")[7] = f32::NAN;

    let mut header = serde_json::Map::new();
    let mut payload = Vec::new();
    for (name, shape) in synthetic_tensor_declarations(&config) {
        let values = &weights[&name];
        let start = payload.len();
        for &value in values {
            payload.extend_from_slice(&value.to_le_bytes());
        }
        let end = payload.len();
        header.insert(
            name,
            serde_json::json!({
                "dtype": "F32",
                "shape": shape,
                "data_offsets": [start, end]
            }),
        );
    }
    let header_bytes = ok(serde_json::to_vec(&header));
    let mut file_bytes = (header_bytes.len() as u64).to_le_bytes().to_vec();
    file_bytes.extend_from_slice(&header_bytes);
    file_bytes.extend_from_slice(&payload);
    let path = dir.path().join("nan_head.safetensors");
    ok(fs::write(&path, file_bytes));
    let checkpoint = ok(CheckpointIndex::open(CheckpointSource::SingleFile(path)));
    let plan = ok(SyntheticMoeAdapter.build_plan(&config, &checkpoint));
    let mut runtime = ok(Runtime::new(
        plan,
        checkpoint,
        HostStoreCapacity::new(65536),
        ok(RuntimeDeviceCapacity::new(
            DeviceStoreCapacity::new(65536),
            ActivationStoreCapacity::new(256),
        )),
        ReferenceDeviceMemory::with_reported_capacity(131_072),
    ));
    let execution = ExecutionContext::new(
        ExecutionTraceId::new(777),
        TokenId::new(3),
        TokenPosition::new(4),
    );
    let err = runtime
        .execute_single_token_forward(execution)
        .expect_err("NaN logit must fail selection");
    assert!(matches!(
        err,
        RuntimeError::NonFiniteLogit {
            vocabulary_index: 0,
            ..
        }
    ));
    assert_eq!(runtime.activation_store().resident_bytes(), 0);
    assert_eq!(runtime.activation_store().reserved_bytes(), 0);
}
