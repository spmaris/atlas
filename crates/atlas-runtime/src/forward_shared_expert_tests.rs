use super::*;
use crate::{
    ActivationStoreCapacity, DeviceStoreCapacity, HostStoreCapacity, RuntimeDeviceCapacity,
    TokenExecution,
};
use atlas_backends::{
    DeviceMemoryEvent, DeviceMemoryOperation, NumericalExecutionOperation as Stage,
    NumericalPrimitive, ReferenceDeviceMemory, ReferenceFaultPlan, ReleaseKind,
};
use atlas_checkpoint::{CheckpointIndex, CheckpointSource};
use atlas_core::{
    ExecutionTraceId, ExpertPlan, ModelPlan, Operation, QuantizationMetadata, RoutingPlan,
    RoutingScore, RoutingWeightNormalization, RoutingWeightPlacement, RoutingWeightSource,
    ScoredRoutingPlan, TensorSpec, TokenPosition, WeightGroup, WeightGroupKind, WeightGroupMember,
};
use atlas_models::{
    ModelAdapter,
    synthetic::{SyntheticMoeAdapter, SyntheticMoeConfig},
};
use std::collections::BTreeSet;
use std::fs;

mod fixtures {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/support/forward_fixture.rs"
    ));
}
use fixtures::*;
include!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/support/forward_oracle.rs"
));

fn ok<T, E: std::fmt::Debug>(result: Result<T, E>) -> T {
    match result {
        Ok(value) => value,
        Err(error) => panic!("unexpected error: {error:?}"),
    }
}

const HIDDEN: usize = 8;
const EXPERTS: usize = 8;
const VOCABULARY: usize = 16;
const TOP_K: usize = 3;
const SCALE: f32 = 1.5;
const CLAMP: f32 = 0.9;
const TOKEN: u64 = 3;
const PUBLICATIONS: u64 = 79;

fn fp8_code(index: usize, salt: usize) -> u8 {
    let code = 0x28 + ((index * 7 + salt * 5 + 3) % 24) as u8;
    if (index + salt).is_multiple_of(4) {
        code | 0x80
    } else {
        code
    }
}
fn f32_value(index: usize, salt: usize) -> f32 {
    ((index * 5 + salt * 3 + 2) % 9) as f32 * 0.04 - 0.16
}
const FP8_SCALES: [u8; 3] = [125, 126, 124];

struct Model {
    _dir: tempfile::TempDir,
    plan: ModelPlan,
    checkpoint: CheckpointIndex,
    weights: std::collections::BTreeMap<String, Vec<f32>>,
    shared_fp8: [Vec<u8>; 3],
}

fn shared_names(layer: usize) -> [String; 3] {
    ["w1", "w3", "w2"].map(|name| format!("layers.{layer}.shared.{name}"))
}

fn write_model() -> Model {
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
    let mut shared_fp8: [Vec<u8>; 3] = [vec![], vec![], vec![]];
    for (position, name) in shared_names(0).iter().enumerate() {
        let codes: Vec<u8> = (0..HIDDEN * HIDDEN)
            .map(|i| fp8_code(i, position))
            .collect();
        append(
            &format!("{name}.weight"),
            vec![HIDDEN as u64, HIDDEN as u64],
            "F8_E4M3",
            codes.clone(),
        );
        append(
            &format!("{name}.scale"),
            vec![1, 1],
            "F8_E8M0",
            vec![FP8_SCALES[position]],
        );
        shared_fp8[position] = codes;
    }
    for (position, name) in shared_names(1).iter().enumerate() {
        let values: Vec<f32> = (0..HIDDEN * HIDDEN)
            .map(|i| f32_value(i, position))
            .collect();
        append(
            &format!("{name}.weight"),
            vec![HIDDEN as u64, HIDDEN as u64],
            "F32",
            values.iter().flat_map(|v| v.to_le_bytes()).collect(),
        );
        weights.insert(format!("{name}.weight"), values);
    }
    let header_bytes = ok(serde_json::to_vec(&header));
    let mut file = (header_bytes.len() as u64).to_le_bytes().to_vec();
    file.extend(header_bytes);
    file.extend(payload);
    let path = dir.path().join("shared.safetensors");
    ok(fs::write(&path, file));
    let checkpoint = ok(CheckpointIndex::open(CheckpointSource::SingleFile(path)));
    let base = ok(SyntheticMoeAdapter.build_plan(&config, &checkpoint));

    let mut tensors: Vec<TensorSpec> = base.tensors().cloned().collect();
    let mut groups: Vec<WeightGroup> = base.weight_groups().cloned().collect();
    let first_group = 1 + groups.iter().map(|g| g.id().value()).max().unwrap_or(0);
    let mut shared_groups = vec![];
    let roles = [
        (TensorRole::ExpertGateWeight, TensorRole::ExpertGateScale),
        (TensorRole::ExpertUpWeight, TensorRole::ExpertUpScale),
        (TensorRole::ExpertDownWeight, TensorRole::ExpertDownScale),
    ];
    for (layer, next_group) in (0..2_usize).zip(first_group..) {
        let mut members = vec![];
        for (position, name) in shared_names(layer).iter().enumerate() {
            let weight_name = format!("{name}.weight");
            let weight = TensorId::from_name(&weight_name);
            let shape = vec![HIDDEN as u64, HIDDEN as u64];
            if layer == 0 {
                let scale_name = format!("{name}.scale");
                let scale = TensorId::from_name(&scale_name);
                tensors.push(TensorSpec::new(
                    weight,
                    weight_name,
                    shape,
                    StoredDType::F8E4M3,
                    Some(QuantizationMetadata::new_block([128, 128], Some(scale))),
                ));
                tensors.push(TensorSpec::new(
                    scale,
                    scale_name,
                    vec![1, 1],
                    StoredDType::F8E8M0,
                    None,
                ));
                members.push(WeightGroupMember::new(weight, roles[position].0));
                members.push(WeightGroupMember::new(scale, roles[position].1));
            } else {
                tensors.push(TensorSpec::new(
                    weight,
                    weight_name,
                    shape,
                    StoredDType::F32,
                    None,
                ));
                members.push(WeightGroupMember::new(weight, roles[position].0));
            }
        }
        let id = WeightGroupId::new(next_group);
        groups.push(WeightGroup::new(
            id,
            WeightGroupKind::SharedExpert {
                layer: layer as u32,
            },
            members,
        ));
        shared_groups.push(id);
    }
    let operations: Vec<Operation> = base
        .operations()
        .iter()
        .map(|o| match o.kind() {
            OperationKind::Routing { layer } => {
                let candidates = match o.routing() {
                    Some(RoutingPlan::Dense(d)) => d.candidates().to_vec(),
                    _ => panic!("the synthetic router is dense"),
                };
                Operation::with_routing(
                    *layer,
                    ok(o.required_weight_groups().next().ok_or("router group")),
                    RoutingPlan::Scored(ok(ScoredRoutingPlan::new(
                        HIDDEN as u64,
                        candidates,
                        TOP_K,
                        RoutingScore::SqrtSoftplus,
                        false,
                        RoutingWeightNormalization::Sum,
                        SCALE,
                    ))),
                )
            }
            OperationKind::SparseExperts { layer } => {
                let candidates: Vec<_> = match o.routed_weight_groups() {
                    Some(r) => r.candidates().collect(),
                    None => panic!("routed candidates"),
                };
                let shared = shared_groups[*layer as usize];
                Operation::with_routed_weights(o.kind().clone(), vec![shared], candidates, TOP_K)
                    .with_expert_execution(
                        ok(ExpertPlan::new(
                            HIDDEN as u64,
                            HIDDEN as u64,
                            CLAMP,
                            RoutingWeightSource::Normalized,
                            RoutingWeightPlacement::AfterDown,
                        ))
                        .with_shared_group(shared),
                    )
            }
            _ => o.clone(),
        })
        .collect();
    let plan = ok(ModelPlan::new(
        "synthetic-shared-expert",
        tensors,
        groups,
        operations,
    ));
    Model {
        _dir: dir,
        plan,
        checkpoint,
        weights,
        shared_fp8,
    }
}

fn runtime(
    model: Model,
    faults: ReferenceFaultPlan,
) -> (tempfile::TempDir, Runtime<ReferenceDeviceMemory>, Model2) {
    let Model {
        _dir,
        plan,
        checkpoint,
        weights,
        shared_fp8,
    } = model;
    let rt = ok(Runtime::new(
        plan,
        checkpoint,
        HostStoreCapacity::new(1 << 20),
        ok(RuntimeDeviceCapacity::new(
            DeviceStoreCapacity::new(1 << 20),
            ActivationStoreCapacity::new(1024),
        )),
        ReferenceDeviceMemory::with_reported_capacity_and_fault_plan(1 << 21, faults),
    ));
    (
        _dir,
        rt,
        Model2 {
            weights,
            shared_fp8,
        },
    )
}
struct Model2 {
    weights: std::collections::BTreeMap<String, Vec<f32>>,
    shared_fp8: [Vec<u8>; 3],
}

fn execution() -> ExecutionContext {
    ExecutionContext::new(
        ExecutionTraceId::new(6270),
        TokenId::new(TOKEN),
        TokenPosition::new(4),
    )
}

fn e4m3(code: u8) -> f32 {
    let exponent = i32::from((code >> 3) & 15);
    let mantissa = f32::from(code & 7);
    let magnitude = if exponent == 0 {
        mantissa / 8. * 2_f32.powi(-6)
    } else {
        (1. + mantissa / 8.) * 2_f32.powi(exponent - 7)
    };
    if code & 0x80 != 0 {
        -magnitude
    } else {
        magnitude
    }
}
fn e8m0(code: u8) -> f32 {
    2_f32.powi(i32::from(code) - 127)
}
fn oracle_swiglu(gate: f32, up: f32) -> f32 {
    cpu_oracle_silu(gate.min(CLAMP)) * up.clamp(-CLAMP, CLAMP)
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
fn oracle_route(logits: &[f32]) -> Routed {
    let scores: Vec<f32> = logits.iter().map(|x| oracle_score(*x)).collect();
    let mut order: Vec<usize> = (0..EXPERTS).collect();
    order.sort_by(|a, b| scores[*b].total_cmp(&scores[*a]).then(a.cmp(b)));
    order.truncate(TOP_K);
    let raw: Vec<f32> = order.iter().map(|id| scores[*id]).collect();
    let mut total = 0.0_f32;
    for r in &raw {
        total += r;
    }
    let weights = raw.iter().map(|r| (r / total) * SCALE).collect();
    Routed {
        ids: order,
        raw,
        weights,
    }
}

fn oracle_routed(model: &Model2, layer: usize, id: usize, input: &[f32], weight: f32) -> Vec<f32> {
    let w = |proj: &str| &model.weights[&format!("layers.{layer}.experts.{id}.{proj}.weight")];
    let gate = cpu_oracle_linear(input, w("gate"), HIDDEN, HIDDEN);
    let up = cpu_oracle_linear(input, w("up"), HIDDEN, HIDDEN);
    let hidden: Vec<f32> = gate
        .iter()
        .zip(&up)
        .map(|(g, u)| oracle_swiglu(*g, *u))
        .collect();
    cpu_oracle_linear(&hidden, w("down"), HIDDEN, HIDDEN)
        .into_iter()
        .map(|d| d * weight)
        .collect()
}
fn oracle_block_scaled(x: &[f32], codes: &[u8], scale: u8) -> Vec<f32> {
    codes
        .chunks(HIDDEN)
        .map(|row| {
            let mut partial = 0_f32;
            for (a, code) in x.iter().zip(row) {
                partial += a * e4m3(*code);
            }
            let mut accumulator = 0_f32;
            accumulator += partial * e8m0(scale);
            accumulator
        })
        .collect()
}
fn oracle_shared(model: &Model2, layer: usize, input: &[f32]) -> Vec<f32> {
    let (gate, up, down) = if layer == 0 {
        let [w1, w3, w2] = &model.shared_fp8;
        let gate = oracle_block_scaled(input, w1, FP8_SCALES[0]);
        let up = oracle_block_scaled(input, w3, FP8_SCALES[1]);
        let hidden: Vec<f32> = gate
            .iter()
            .zip(&up)
            .map(|(g, u)| oracle_swiglu(*g, *u))
            .collect();
        return oracle_block_scaled(&hidden, w2, FP8_SCALES[2]);
    } else {
        let names = shared_names(layer);
        let w = |position: usize| &model.weights[&format!("{}.weight", names[position])];
        (
            cpu_oracle_linear(input, w(0), HIDDEN, HIDDEN),
            cpu_oracle_linear(input, w(1), HIDDEN, HIDDEN),
            w(2),
        )
    };
    let hidden: Vec<f32> = gate
        .iter()
        .zip(&up)
        .map(|(g, u)| oracle_swiglu(*g, *u))
        .collect();
    cpu_oracle_linear(&hidden, down, HIDDEN, HIDDEN)
}
fn oracle_experts(
    model: &Model2,
    layer: usize,
    input: &[f32],
    routed: &Routed,
) -> (Vec<f32>, Vec<f32>) {
    let mut by_rank: Vec<(usize, Vec<f32>)> = routed
        .ids
        .iter()
        .zip(&routed.weights)
        .map(|(id, weight)| (*id, oracle_routed(model, layer, *id, input, *weight)))
        .collect();
    let shared = oracle_shared(model, layer, input);
    let sum = |parts: &[(usize, Vec<f32>)]| {
        let mut y = vec![0_f32; HIDDEN];
        for (_, part) in parts {
            for (slot, value) in y.iter_mut().zip(part) {
                *slot += value;
            }
        }
        for (slot, value) in y.iter_mut().zip(&shared) {
            *slot += value;
        }
        y
    };
    let rank_order = sum(&by_rank);
    by_rank.sort_by_key(|(id, _)| *id);
    (sum(&by_rank), rank_order)
}

struct Oracle {
    routed: [Routed; 2],
    experts: [Vec<f32>; 2],
    rank_order: [Vec<f32>; 2],
    logits: Vec<f32>,
}

fn oracle_forward(model: &Model2, token: usize) -> Oracle {
    let h = HIDDEN;
    let mut hidden = model.weights["token_embedding.weight"][token * h..(token + 1) * h].to_vec();
    let mut routed = vec![];
    let mut experts = vec![];
    let mut rank_order = vec![];
    for layer in 0..2 {
        let attn_out = hc_oracle_attention(&model.weights, layer, &hidden);
        let logits = cpu_oracle_linear(
            &attn_out,
            &model.weights[&format!("layers.{layer}.router.weight")],
            h,
            EXPERTS,
        );
        let selected = oracle_route(&logits);
        let (combined, by_rank) = oracle_experts(model, layer, &attn_out, &selected);
        hidden = attn_out.iter().zip(&combined).map(|(l, r)| l + r).collect();
        routed.push(selected);
        experts.push(combined);
        rank_order.push(by_rank);
    }
    let normed = cpu_oracle_rms_norm(&hidden, &model.weights["final_norm.weight"], 1e-5);
    let logits = cpu_oracle_linear(&normed, &model.weights["lm_head.weight"], h, VOCABULARY);
    let (second, first) = (routed.pop(), routed.remove(0));
    Oracle {
        routed: [first, ok(second.ok_or("layer 1"))],
        experts: [experts.remove(0), experts.remove(0)],
        rank_order: [rank_order.remove(0), rank_order.remove(0)],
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
fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|v| v.to_bits()).collect()
}

#[test]
fn route_and_execute_adds_the_ascending_routed_sum_and_the_shared_expert_bit_exactly() {
    for layer in 0..2_usize {
        let (_dir, mut rt, oracle_model) = runtime(write_model(), ReferenceFaultPlan::new());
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
            &oracle_model.weights[&format!("layers.{layer}.router.weight")],
            HIDDEN,
            EXPERTS,
        );
        let expected = oracle_route(&logits);
        let (ascending, rank_order) = oracle_experts(&oracle_model, layer, &x, &expected);
        println!(
            "layer {layer}: rank-order sum differs from ascending in {} of {HIDDEN} elements",
            bits(&ascending)
                .iter()
                .zip(bits(&rank_order))
                .filter(|(a, b)| **a != *b)
                .count()
        );
        let mut token = TokenExecution::new(exec);
        let (decision, outcome) =
            ok(token.route_and_execute(&mut rt, 2 + layer * 4, 3 + layer * 4, input));
        let picked: Vec<_> = decision.selections().collect();
        assert_eq!(picked.len(), TOP_K);
        let candidates: Vec<_> = rt.plan().operations()[3 + layer * 4]
            .routed_weight_groups()
            .expect("candidates")
            .candidates()
            .collect();
        for (rank, entry) in picked.iter().enumerate() {
            assert_eq!(
                entry.group(),
                candidates[expected.ids[rank]],
                "layer {layer}"
            );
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
        assert_eq!(bits(&output), bits(&ascending), "layer {layer}");
        let summary = token.finish();
        assert_eq!(summary.selected_expert_count, TOP_K as u64);
        assert_eq!(summary.executed_expert_count, TOP_K as u64);
        assert!(!summary.failed);
    }
}

#[test]
fn forward_pass_with_top_three_routing_and_shared_experts_matches_the_scalar_oracle() {
    let (_dir, mut rt, oracle_model) = runtime(write_model(), ReferenceFaultPlan::new());
    let oracle = oracle_forward(&oracle_model, TOKEN as usize);
    let outcome = ok(rt.execute_single_token_forward(execution()));
    let logits = read_f32(&rt, outcome.logits());
    for (a, b) in logits.iter().zip(&oracle.logits) {
        assert!((a - b).abs() <= 1e-5 * (1.0 + b.abs()), "logit {a} vs {b}");
    }
    assert_eq!(
        outcome.selected_token(),
        ok(select_next_token(&oracle.logits))
    );
    let summary = outcome.summary();
    assert!(!summary.failed);
    assert_eq!(summary.selected_expert_count, 2 * TOP_K as u64);
    assert_eq!(summary.executed_expert_count, 2 * TOP_K as u64);
    assert_eq!(summary.quarantined_bytes, 0);
    assert_eq!(
        rt.activation_store().resident_bytes(),
        (VOCABULARY * 4) as u64
    );
    assert_eq!(rt.activation_store().reserved_bytes(), 0);
    for operation in rt.plan().operations() {
        if let Some(shared) = operation.expert_execution().and_then(|p| p.shared_group()) {
            let state = ok(rt.residency_state(shared).ok_or("shared state"));
            assert_eq!(state.device(), crate::TierState::Resident);
        }
    }
    println!(
        "oracle_experts_differ_rank_vs_ascending layer0={} layer1={}",
        bits(&oracle.experts[0]) != bits(&oracle.rank_order[0]),
        bits(&oracle.experts[1]) != bits(&oracle.rank_order[1])
    );
}

fn release_failures(error: &RuntimeError, found: &mut Vec<u64>) {
    match error {
        RuntimeError::ActivationRelease {
            source: atlas_backends::BackendError::ReferenceMemoryFault { call, .. },
            ..
        } => found.push(*call),
        RuntimeError::ForwardCleanup { primary, secondary }
        | RuntimeError::ExpertCleanup { primary, secondary } => {
            release_failures(primary, found);
            release_failures(secondary, found);
        }
        RuntimeError::ActivationCleanup {
            primary, release, ..
        } => {
            release_failures(primary, found);
            if let Some(atlas_backends::BackendError::ReferenceMemoryFault { call, .. }) =
                release.as_deref()
            {
                found.push(*call);
            }
        }
        _ => {}
    }
}
fn explicit_releases(events: Vec<DeviceMemoryEvent>) -> Vec<DeviceMemoryEvent> {
    events
        .into_iter()
        .filter(|e| {
            e.operation() == DeviceMemoryOperation::Release
                && e.release_kind() != Some(ReleaseKind::DropFallback)
        })
        .collect()
}
fn assert_unique_releases(events: Vec<DeviceMemoryEvent>, label: &str) {
    let explicit = explicit_releases(events);
    let unique: BTreeSet<_> = explicit.iter().filter_map(|e| e.allocation()).collect();
    assert_eq!(
        unique.len(),
        explicit.len(),
        "{label}: one explicit release each"
    );
}
fn assert_nothing_left(rt: &Runtime<ReferenceDeviceMemory>, label: &str) {
    assert_eq!(rt.activation_store().resident_bytes(), 0, "{label}");
    assert_eq!(rt.activation_store().reserved_bytes(), 0, "{label}");
}

fn clean_pass() -> (u64, Vec<DeviceMemoryEvent>, Vec<f32>) {
    let (_dir, mut rt, _) = runtime(write_model(), ReferenceFaultPlan::new());
    let probe = rt.device_memory().probe();
    let outcome = ok(rt.execute_single_token_forward(execution()));
    let logits = read_f32(&rt, outcome.logits());
    (outcome.logits().value(), ok(probe.events()), logits)
}

#[test]
fn every_publication_commit_failure_of_the_forward_leaves_no_output_or_leak() {
    let (publications, _, _) = clean_pass();
    assert_eq!(publications, PUBLICATIONS);
    for successful_commits in 0..publications {
        let (_dir, mut rt, _) = runtime(write_model(), ReferenceFaultPlan::new());
        let probe = rt.device_memory().probe();
        rt.activation_store
            .fail_commit_after_for_test(successful_commits);
        let error = match rt.execute_single_token_forward(execution()) {
            Err(e) => e,
            Ok(_) => panic!("commit {successful_commits} must fail"),
        };
        let label = format!("commit {successful_commits}: {error:?}");
        assert_nothing_left(&rt, &label);
        assert_eq!(rt.activation_store().quarantined_bytes(), 0, "{label}");
        let events = ok(probe.events());
        let releases = explicit_releases(events.clone()).len();
        let activation_allocations = events
            .iter()
            .filter(|e| e.operation() == DeviceMemoryOperation::Allocate)
            .count();
        assert!(releases <= activation_allocations, "{label}");
        assert_unique_releases(events, &label);
    }
    let (_dir, mut rt, _) = runtime(write_model(), ReferenceFaultPlan::new());
    rt.activation_store.fail_commit_after_for_test(publications);
    assert!(rt.execute_single_token_forward(execution()).is_ok());
}

#[test]
fn every_release_failure_of_the_forward_is_reported_once_and_quarantines_exactly_those_bytes() {
    let (publications, events, _) = clean_pass();
    let releases = explicit_releases(events);
    assert_eq!(releases.len() as u64, PUBLICATIONS - 1);
    assert_eq!(publications, PUBLICATIONS);
    for call in 1..=releases.len() as u64 {
        let expected = &releases[call as usize - 1];
        let (_dir, mut rt, _) = runtime(
            write_model(),
            ReferenceFaultPlan::new().fail_release_on_call(call),
        );
        let probe = rt.device_memory().probe();
        let error = match rt.execute_single_token_forward(execution()) {
            Err(e) => e,
            Ok(_) => panic!("release {call} must fail"),
        };
        let mut found = vec![];
        release_failures(&error, &mut found);
        assert_eq!(
            found,
            vec![call],
            "release {call}: exactly the injected failure, none fabricated or dropped: {error:?}"
        );
        assert_nothing_left(&rt, &format!("release {call}"));
        assert_eq!(
            rt.activation_store().quarantined_bytes(),
            expected.byte_len(),
            "release {call}"
        );
        assert_unique_releases(ok(probe.events()), &format!("release {call}"));
    }
}

#[test]
fn every_backend_and_allocation_fault_of_the_forward_leaves_no_activation_behind() {
    let (_, _, clean_logits) = clean_pass();
    type Fault = Box<dyn Fn(u64) -> ReferenceFaultPlan>;
    let mut faults: Vec<(String, Fault)> = vec![
        (
            "allocate".into(),
            Box::new(|n| ReferenceFaultPlan::new().fail_allocate_on_call(n)),
        ),
        (
            "linear execute".into(),
            Box::new(|n| ReferenceFaultPlan::new().fail_execute_linear_on_call(n)),
        ),
        (
            "linear synchronize".into(),
            Box::new(|n| ReferenceFaultPlan::new().fail_synchronize_linear_on_call(n)),
        ),
        (
            "router readback".into(),
            Box::new(|n| ReferenceFaultPlan::new().fail_router_readback_on_call(n)),
        ),
    ];
    for primitive in [
        NumericalPrimitive::BlockScaledFp8Linear,
        NumericalPrimitive::Silu,
        NumericalPrimitive::Multiply,
        NumericalPrimitive::Scale,
        NumericalPrimitive::Residual,
    ] {
        for phase in [Stage::Execute, Stage::Synchronize] {
            faults.push((
                format!("{primitive:?} {phase:?}"),
                Box::new(move |n| {
                    ReferenceFaultPlan::new().fail_numerical_on_call(primitive, phase, n)
                }),
            ));
        }
    }
    for (label, fault) in &faults {
        let mut failures = 0_u64;
        let mut last_failure = 0_u64;
        for n in 1..=300_u64 {
            let (_dir, mut rt, _) = runtime(write_model(), fault(n));
            let probe = rt.device_memory().probe();
            match rt.execute_single_token_forward(execution()) {
                Ok(outcome) => {
                    let logits = read_f32(&rt, outcome.logits());
                    assert_eq!(bits(&logits), bits(&clean_logits), "{label} {n}");
                }
                Err(error) => {
                    failures += 1;
                    last_failure = n;
                    assert_nothing_left(&rt, &format!("{label} {n}: {error:?}"));
                    assert_eq!(
                        rt.activation_store().quarantined_bytes(),
                        0,
                        "{label} {n}: {error:?}"
                    );
                    assert_unique_releases(ok(probe.events()), &format!("{label} {n}"));
                }
            }
        }
        println!(
            "shared-expert forward fault enumeration: {label} failures={failures} last={last_failure}"
        );
        assert!(failures > 0, "{label}: no fault ever fired");
        assert!(last_failure < 300, "{label}: every index failed");
    }
}
