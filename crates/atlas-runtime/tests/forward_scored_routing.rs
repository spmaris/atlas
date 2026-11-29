#![allow(
    dead_code,
    reason = "shared support files are included whole; this target uses a subset"
)]

use std::fs;

use atlas_backends::{
    DeviceMemoryOperation, NumericalExecutionOperation, NumericalPrimitive, ReferenceDeviceMemory,
    ReferenceFaultPlan,
};
use atlas_checkpoint::{CheckpointIndex, CheckpointSource};
use atlas_core::{
    ActivationId, ExecutionContext, ExecutionTraceId, ExpertPlan, HashedRoutingPlan, ModelPlan,
    Operation, OperationKind, RoutingPlan, RoutingScore, RoutingWeightNormalization,
    RoutingWeightPlacement, RoutingWeightSource, ScoredRoutingPlan, StoredDType, TensorId,
    TensorRole, TensorSpec, TokenId, TokenPosition, WeightGroup, WeightGroupMember,
};
use atlas_models::{
    ModelAdapter,
    synthetic::{SyntheticMoeAdapter, SyntheticMoeConfig},
};
use atlas_runtime::{
    ActivationStoreCapacity, DeviceStoreCapacity, HostStoreCapacity, OperationInput, Runtime,
    RuntimeDeviceCapacity, SchedulerActionOutcome, TierState, TokenExecution, select_next_token,
};

fn ok<T, E: std::fmt::Debug>(result: Result<T, E>) -> T {
    match result {
        Ok(value) => value,
        Err(error) => panic!("unexpected error: {error:?}"),
    }
}

mod fixtures {
    include!("support/forward_fixture.rs");
}
use fixtures::*;
include!("support/forward_oracle.rs");

const HIDDEN: usize = 8;
const EXPERTS: usize = 8;
const VOCABULARY: usize = 16;
const TOP_K: usize = 2;
const SCALE: f32 = 1.5;
const TOKEN: u64 = 3;

fn table_row(token: usize) -> [i64; TOP_K] {
    [((token * 3 + 1) % 8) as i64, ((token * 5 + 2) % 8) as i64]
}
fn table() -> Vec<i64> {
    (0..VOCABULARY).flat_map(table_row).collect()
}
const BIAS: [f32; EXPERTS] = [0.5, -0.25, 0.1, 2.5, -0.6, 0.3, 0.0, 3.0];

struct Model {
    _dir: tempfile::TempDir,
    plan: ModelPlan,
    checkpoint: CheckpointIndex,
    weights: std::collections::BTreeMap<String, Vec<f32>>,
}

fn write_model() -> Model {
    write_model_with(RoutingWeightPlacement::AfterDown)
}

fn write_model_with(placement: RoutingWeightPlacement) -> Model {
    let config = SyntheticMoeConfig::tiny();
    let dir = ok(tempfile::tempdir());
    let mut header = serde_json::Map::new();
    let mut payload = Vec::new();
    let mut weights = std::collections::BTreeMap::new();
    let mut append = |name: &str, shape: Vec<u64>, dtype: &str, bytes: Vec<u8>| {
        let start = payload.len();
        payload.extend(bytes);
        header.insert(
            name.to_owned(),
            serde_json::json!({
                "dtype": dtype,
                "shape": shape,
                "data_offsets": [start, payload.len()],
            }),
        );
    };
    for (name, shape) in synthetic_tensor_declarations(&config) {
        let values = synthetic_tensor_values(&name, &shape);
        append(
            &name,
            shape,
            "F32",
            values.iter().flat_map(|v| v.to_le_bytes()).collect(),
        );
        weights.insert(name, values);
    }
    append(
        "layers.0.router.table",
        vec![VOCABULARY as u64, TOP_K as u64],
        "I64",
        table().iter().flat_map(|v| v.to_le_bytes()).collect(),
    );
    append(
        "layers.1.router.bias",
        vec![EXPERTS as u64],
        "F32",
        BIAS.iter().flat_map(|v| v.to_le_bytes()).collect(),
    );
    let header_bytes = ok(serde_json::to_vec(&header));
    let mut file = (header_bytes.len() as u64).to_le_bytes().to_vec();
    file.extend(header_bytes);
    file.extend(payload);
    let path = dir.path().join("scored.safetensors");
    ok(fs::write(&path, file));
    let checkpoint = ok(CheckpointIndex::open(CheckpointSource::SingleFile(path)));
    let base = ok(SyntheticMoeAdapter.build_plan(&config, &checkpoint));

    let mut tensors: Vec<TensorSpec> = base.tensors().cloned().collect();
    for (name, shape, dtype) in [
        (
            "layers.0.router.table",
            vec![VOCABULARY as u64, TOP_K as u64],
            StoredDType::I64,
        ),
        (
            "layers.1.router.bias",
            vec![EXPERTS as u64],
            StoredDType::F32,
        ),
    ] {
        tensors.push(TensorSpec::new(
            TensorId::from_name(name),
            name,
            shape,
            dtype,
            None,
        ));
    }
    let router_groups: Vec<_> = base
        .operations()
        .iter()
        .filter(|o| matches!(o.kind(), OperationKind::Routing { .. }))
        .map(|o| ok(o.required_weight_groups().next().ok_or("router group")))
        .collect();
    let groups: Vec<WeightGroup> = base
        .weight_groups()
        .map(|g| {
            let mut members: Vec<WeightGroupMember> = g.members().copied().collect();
            if g.id() == router_groups[0] {
                members.push(WeightGroupMember::new(
                    TensorId::from_name("layers.0.router.table"),
                    TensorRole::RouterHashTable,
                ));
            } else if g.id() == router_groups[1] {
                members.push(WeightGroupMember::new(
                    TensorId::from_name("layers.1.router.bias"),
                    TensorRole::RouterSelectionBias,
                ));
            }
            WeightGroup::new(g.id(), g.kind().clone(), members)
        })
        .collect();
    let operations: Vec<Operation> = base
        .operations()
        .iter()
        .map(|o| match o.kind() {
            OperationKind::Routing { layer } => {
                let candidates = match o.routing() {
                    Some(RoutingPlan::Dense(d)) => d.candidates().to_vec(),
                    _ => panic!("the synthetic router is dense"),
                };
                let routing = if *layer == 0 {
                    RoutingPlan::Hashed(ok(HashedRoutingPlan::new(
                        HIDDEN as u64,
                        candidates,
                        TOP_K,
                        VOCABULARY as u64,
                        RoutingScore::SqrtSoftplus,
                        RoutingWeightNormalization::Sum,
                        SCALE,
                    )))
                } else {
                    RoutingPlan::Scored(ok(ScoredRoutingPlan::new(
                        HIDDEN as u64,
                        candidates,
                        TOP_K,
                        RoutingScore::SqrtSoftplus,
                        true,
                        RoutingWeightNormalization::Sum,
                        SCALE,
                    )))
                };
                Operation::with_routing(
                    *layer,
                    ok(o.required_weight_groups().next().ok_or("router group")),
                    routing,
                )
            }
            OperationKind::SparseExperts { .. } => {
                let candidates: Vec<_> = match o.routed_weight_groups() {
                    Some(r) => r.candidates().collect(),
                    None => panic!("routed candidates"),
                };
                Operation::with_routed_weights(o.kind().clone(), Vec::new(), candidates, TOP_K)
                    .with_expert_execution(ok(ExpertPlan::new(
                        HIDDEN as u64,
                        HIDDEN as u64,
                        0.,
                        RoutingWeightSource::Normalized,
                        placement,
                    )))
            }
            _ => o.clone(),
        })
        .collect();
    let plan = ok(ModelPlan::new(
        "synthetic-scored-routing",
        tensors,
        groups,
        operations,
    ));
    Model {
        _dir: dir,
        plan,
        checkpoint,
        weights,
    }
}

fn runtime(
    model: Model,
    faults: ReferenceFaultPlan,
) -> (tempfile::TempDir, Runtime<ReferenceDeviceMemory>) {
    let Model {
        _dir,
        plan,
        checkpoint,
        ..
    } = model;
    let rt = ok(Runtime::new(
        plan,
        checkpoint,
        HostStoreCapacity::new(1 << 20),
        ok(RuntimeDeviceCapacity::new(
            DeviceStoreCapacity::new(1 << 20),
            ActivationStoreCapacity::new(512),
        )),
        ReferenceDeviceMemory::with_reported_capacity_and_fault_plan(1 << 21, faults),
    ));
    (_dir, rt)
}

fn execution() -> ExecutionContext {
    ExecutionContext::new(
        ExecutionTraceId::new(6260),
        TokenId::new(TOKEN),
        TokenPosition::new(4),
    )
}

fn oracle_score(x: f32) -> f32 {
    let softplus = if x > 20.0 { x } else { x.exp().ln_1p() };
    softplus.sqrt()
}

struct Routed {
    ids: Vec<usize>,
    raw: Vec<f32>,
    weights: Vec<f32>,
}

/// `layer 0`: the table row of `token`; `layer 1`: top-2 of `score + bias`
/// with ties to the lower index. Weights: sequential-sum normalize, then scale.
fn oracle_route(layer: usize, logits: &[f32], token: usize, biased: bool) -> Routed {
    let scores: Vec<f32> = logits.iter().map(|x| oracle_score(*x)).collect();
    let ids: Vec<usize> = if layer == 0 {
        table_row(token).iter().map(|id| *id as usize).collect()
    } else {
        let key = |e: usize| scores[e] + if biased { BIAS[e] } else { 0. };
        let mut order: Vec<usize> = (0..EXPERTS).collect();
        order.sort_by(|a, b| key(*b).total_cmp(&key(*a)).then(a.cmp(b)));
        order.truncate(TOP_K);
        order
    };
    let raw: Vec<f32> = ids.iter().map(|id| scores[*id]).collect();
    let mut total = 0.0_f32;
    for r in &raw {
        total += r;
    }
    let weights = raw.iter().map(|r| (r / total) * SCALE).collect();
    Routed { ids, raw, weights }
}

fn oracle_experts(
    weights: &std::collections::BTreeMap<String, Vec<f32>>,
    layer: usize,
    input: &[f32],
    routed: &Routed,
    placement: RoutingWeightPlacement,
) -> Vec<f32> {
    let h = HIDDEN;
    let mut combined = vec![0.0_f32; h];
    for (id, weight) in routed.ids.iter().zip(&routed.weights) {
        let gate = cpu_oracle_linear(
            input,
            &weights[&format!("layers.{layer}.experts.{id}.gate.weight")],
            h,
            h,
        );
        let up = cpu_oracle_linear(
            input,
            &weights[&format!("layers.{layer}.experts.{id}.up.weight")],
            h,
            h,
        );
        let before_down = placement == RoutingWeightPlacement::BeforeDown;
        let product: Vec<f32> = gate
            .iter()
            .zip(&up)
            .map(|(g, u)| {
                let activated = cpu_oracle_silu(*g) * u;
                if before_down {
                    activated * weight
                } else {
                    activated
                }
            })
            .collect();
        let down = cpu_oracle_linear(
            &product,
            &weights[&format!("layers.{layer}.experts.{id}.down.weight")],
            h,
            h,
        );
        for (acc, d) in combined.iter_mut().zip(&down) {
            *acc += if before_down { *d } else { d * weight };
        }
    }
    combined
}

struct Oracle {
    routed: [Routed; 2],
    logits: Vec<f32>,
}

fn oracle_forward(
    weights: &std::collections::BTreeMap<String, Vec<f32>>,
    token: usize,
    position: u64,
) -> Oracle {
    let h = HIDDEN;
    let mut hidden = weights["token_embedding.weight"][token * h..(token + 1) * h].to_vec();
    let mut routed = Vec::new();
    for layer in 0..2 {
        let norm = &weights[&format!("layers.{layer}.attention.norm.weight")];
        let proj = |name: &str, input: &[f32]| {
            cpu_oracle_linear(
                input,
                &weights[&format!("layers.{layer}.attention.{name}.weight")],
                h,
                h,
            )
        };
        let normed = cpu_oracle_rms_norm(&hidden, norm, 1e-5);
        // One head, one token: softmax([score]) == [1], so the context is the value.
        let value = proj("value", &normed);
        let projected = proj("output", &value);
        let _ = position;
        let attn_out: Vec<f32> = hidden.iter().zip(&projected).map(|(l, r)| l + r).collect();
        let logits = cpu_oracle_linear(
            &attn_out,
            &weights[&format!("layers.{layer}.router.weight")],
            h,
            EXPERTS,
        );
        let selected = oracle_route(layer, &logits, token, true);
        let experts = oracle_experts(
            weights,
            layer,
            &attn_out,
            &selected,
            RoutingWeightPlacement::AfterDown,
        );
        hidden = attn_out.iter().zip(&experts).map(|(l, r)| l + r).collect();
        routed.push(selected);
    }
    let normed = cpu_oracle_rms_norm(&hidden, &weights["final_norm.weight"], 1e-5);
    let logits = cpu_oracle_linear(&normed, &weights["lm_head.weight"], h, VOCABULARY);
    let second = routed.pop().expect("layer 1");
    let first = routed.pop().expect("layer 0");
    Oracle {
        routed: [first, second],
        logits,
    }
}

fn read_f32(rt: &Runtime<ReferenceDeviceMemory>, id: ActivationId) -> Vec<f32> {
    let activation = rt.activation_store().activation(id).expect("activation");
    let span = activation.span();
    ok(rt.device_memory().read_allocation_bytes(
        activation.allocations()[span.allocation_index()].allocation(),
        span.offset(),
        span.length(),
    ))
    .chunks_exact(4)
    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
    .collect()
}

#[test]
fn the_bias_and_the_table_really_change_the_synthetic_selection() {
    let model = write_model();
    let oracle = oracle_forward(&model.weights, TOKEN as usize, 4);
    assert_eq!(
        oracle.routed[0].ids,
        vec![(TOKEN as usize * 3 + 1) % 8, (TOKEN as usize * 5 + 2) % 8]
    );
    // Layer 1 would pick the router's favourites (experts 6 and 1) without the bias.
    assert_ne!(oracle.routed[1].ids, vec![6, 1]);
    assert!(oracle.routed[1].ids.iter().all(|id| *id == 3 || *id == 7));
}

#[test]
fn forward_pass_with_hashed_and_scored_routing_matches_the_scalar_oracle() {
    let model = write_model();
    let oracle = oracle_forward(&model.weights, TOKEN as usize, 4);
    let (_dir, mut rt) = runtime(model, ReferenceFaultPlan::new());
    let outcome = ok(rt.execute_single_token_forward(execution()));
    let logits = read_f32(&rt, outcome.logits());
    for (a, b) in logits.iter().zip(&oracle.logits) {
        assert!((a - b).abs() < 1e-5, "logit {a} vs {b}");
    }
    assert_eq!(
        outcome.selected_token(),
        ok(select_next_token(&oracle.logits))
    );
    for layer in 0..2_usize {
        let candidates: Vec<_> = rt.plan().operations()[3 + layer * 4]
            .routed_weight_groups()
            .expect("candidates")
            .candidates()
            .collect();
        for (index, group) in candidates.iter().enumerate() {
            let state = rt.residency_state(*group).expect("state");
            let expected = if oracle.routed[layer].ids.contains(&index) {
                TierState::Resident
            } else {
                TierState::Absent
            };
            assert_eq!(state.host(), expected, "layer {layer} expert {index}");
            assert_eq!(state.device(), expected, "layer {layer} expert {index}");
        }
    }
    let summary = outcome.summary();
    assert!(!summary.failed);
    assert_eq!(summary.selected_expert_count, 4);
    assert_eq!(summary.executed_expert_count, 4);
    assert_eq!(summary.storage_hits, 4);
    assert_eq!(summary.score_readback_bytes, 64);
    assert_eq!(summary.quarantined_bytes, 0);
    // embedding 512, the two attention groups 2112 together, the router groups (weight
    // 256 each, plus the 256-byte table and the 32-byte bias), four experts of
    // 768 bytes, the final norm 32 and the head 512.
    assert_eq!(
        summary.checkpoint_bytes,
        512 + 2112 + (256 + 256) + (256 + 32) + 4 * 768 + 32 + 512
    );
    assert_eq!(rt.activation_store().resident_bytes(), 64);
    assert_eq!(rt.activation_store().reserved_bytes(), 0);
}

#[test]
fn route_and_execute_publishes_oracle_exact_decisions_and_expert_output() {
    for (layer, placement) in [
        (0, RoutingWeightPlacement::AfterDown),
        (1, RoutingWeightPlacement::AfterDown),
        (0, RoutingWeightPlacement::BeforeDown),
        (1, RoutingWeightPlacement::BeforeDown),
    ] {
        let model = write_model_with(placement);
        let weights = model.weights.clone();
        let (_dir, mut rt) = runtime(model, ReferenceFaultPlan::new());
        let exec = execution();
        let mut embedding = None;
        for action in ok(rt.next_actions(0, Some(OperationInput::Token { execution: exec }), None))
        {
            if let SchedulerActionOutcome::Executed { activation, .. } =
                ok(rt.execute_embedding_scheduler_action(action))
            {
                embedding = Some(activation);
            }
        }
        let input = embedding.expect("embedding");
        let x = read_f32(&rt, input);
        let logits = cpu_oracle_linear(
            &x,
            &weights[&format!("layers.{layer}.router.weight")],
            HIDDEN,
            EXPERTS,
        );
        let expected = oracle_route(layer, &logits, TOKEN as usize, true);
        let expected_out = oracle_experts(&weights, layer, &x, &expected, placement);
        let mut token = TokenExecution::new(exec);
        let (decision, outcome) =
            ok(token.route_and_execute(&mut rt, 2 + layer * 4, 3 + layer * 4, input));
        let picked: Vec<_> = decision.selections().collect();
        assert_eq!(picked.len(), TOP_K);
        for (rank, entry) in picked.iter().enumerate() {
            let candidates: Vec<_> = rt.plan().operations()[3 + layer * 4]
                .routed_weight_groups()
                .expect("candidates")
                .candidates()
                .collect();
            assert_eq!(
                entry.group(),
                candidates[expected.ids[rank]],
                "layer {layer}"
            );
            assert_eq!(entry.rank(), rank);
            assert_eq!(entry.raw_score().to_bits(), expected.raw[rank].to_bits());
            assert_eq!(
                entry.normalized_weight().map(f32::to_bits),
                Some(expected.weights[rank].to_bits())
            );
        }
        let output = match outcome {
            SchedulerActionOutcome::Executed { activation, .. } => read_f32(&rt, activation),
            other => panic!("{other:?}"),
        };
        for (a, b) in output.iter().zip(&expected_out) {
            assert!((a - b).abs() < 1e-5, "layer {layer}: {a} vs {b}");
        }
        let summary = token.finish();
        assert_eq!(summary.selected_expert_count, 2);
        assert_eq!(summary.executed_expert_count, 2);
        assert!(!summary.failed);
    }
}

#[test]
fn a_token_outside_the_hash_table_fails_the_forward_before_any_activation_is_left() {
    let model = write_model();
    let (_dir, mut rt) = runtime(model, ReferenceFaultPlan::new());
    // The embedding table has 16 rows, so the first out-of-range token the
    // embedding accepts is also the first the table rejects; use a plan whose
    // embedding is larger by routing a direct token instead.
    let embedding_token = ExecutionContext::new(
        ExecutionTraceId::new(1),
        TokenId::new(0),
        TokenPosition::new(0),
    );
    let mut input = None;
    for action in ok(rt.next_actions(
        0,
        Some(OperationInput::Token {
            execution: embedding_token,
        }),
        None,
    )) {
        if let SchedulerActionOutcome::Executed { activation, .. } =
            ok(rt.execute_embedding_scheduler_action(action))
        {
            input = Some(activation);
        }
    }
    let input = input.expect("embedding");
    let mut token = TokenExecution::new(ExecutionContext::new(
        ExecutionTraceId::new(2),
        TokenId::new(VOCABULARY as u64),
        TokenPosition::new(0),
    ));
    let result = token.route_and_execute(&mut rt, 2, 3, input);
    assert!(
        matches!(
            result,
            Err(atlas_runtime::RuntimeError::RoutingSelection {
                operation: 2,
                source: atlas_core::RoutingError::TokenOutOfVocabulary {
                    token: 16,
                    vocabulary: 16
                },
            })
        ),
        "{result:?}"
    );
    assert!(token.finish().failed);
    assert_eq!(rt.activation_store().resident_bytes(), 32);
    assert_eq!(rt.activation_store().reserved_bytes(), 0);
}

#[test]
fn every_forward_fault_of_the_scored_and_hashed_plan_leaves_no_activation_behind() {
    let oracle = oracle_forward(&write_model().weights, TOKEN as usize, 4);
    type Fault = fn(u64) -> ReferenceFaultPlan;
    let faults: [(&str, Fault); 4] = [
        ("allocate", |n| {
            ReferenceFaultPlan::new().fail_allocate_on_call(n)
        }),
        ("release", |n| {
            ReferenceFaultPlan::new().fail_release_on_call(n)
        }),
        ("router readback", |n| {
            ReferenceFaultPlan::new().fail_router_readback_on_call(n)
        }),
        ("linear execute", |n| {
            ReferenceFaultPlan::new().fail_execute_linear_on_call(n)
        }),
    ];
    for (label, fault) in faults {
        let mut failures = 0;
        let mut last_failure = 0;
        for n in 1..=400_u64 {
            let (_dir, mut rt) = runtime(write_model(), fault(n));
            let probe = rt.device_memory().probe();
            match rt.execute_single_token_forward(execution()) {
                Ok(outcome) => {
                    let logits = read_f32(&rt, outcome.logits());
                    for (a, b) in logits.iter().zip(&oracle.logits) {
                        assert!((a - b).abs() < 1e-5, "{label} {n}");
                    }
                }
                Err(_) => {
                    failures += 1;
                    last_failure = n;
                    assert_eq!(rt.activation_store().resident_bytes(), 0, "{label} {n}");
                    assert_eq!(rt.activation_store().reserved_bytes(), 0, "{label} {n}");
                    let releases_failed = ok(probe.events())
                        .iter()
                        .any(|e| e.operation() == DeviceMemoryOperation::Release);
                    if label != "release" || !releases_failed {
                        assert_eq!(rt.activation_store().quarantined_bytes(), 0, "{label} {n}");
                    }
                }
            }
        }
        println!(
            "scored forward fault enumeration: {label} failures={failures} last={last_failure}"
        );
        assert!(failures > 0, "{label}: no fault ever fired");
        assert!(last_failure < 400, "{label}: every index failed");
    }
}

#[test]
fn a_numerical_fault_in_the_expert_path_of_a_hashed_layer_cleans_up() {
    let (_dir, mut rt) = runtime(
        write_model(),
        ReferenceFaultPlan::new().fail_numerical_on_call(
            NumericalPrimitive::Residual,
            NumericalExecutionOperation::Execute,
            1,
        ),
    );
    assert!(rt.execute_single_token_forward(execution()).is_err());
    assert_eq!(rt.activation_store().resident_bytes(), 0);
    assert_eq!(rt.activation_store().reserved_bytes(), 0);
}
