//! What only the crate can see of rows in pinned host memory: the kind of every
//! allocation of a state and of the reservation, and that a parked conversation
//! does not depend on where its rows were: the same bytes from either place, and
//! it returns into the other.

use std::path::Path;

use atlas_backend::{AllocationPlacement, DeviceAllocation, DeviceMemoryOperation};
use atlas_backend_cpu::{
    DeviceMemoryOutcome, ReferenceAllocation, ReferenceDeviceMemory, ReferenceFaultPlan,
    ReferenceMemoryProbe, ReleaseKind,
};
use atlas_checkpoint::{CheckpointIndex, CheckpointSource};
use atlas_core::{AttentionPlan, ExecutionTraceId, TokenId};
use atlas_models::{ModelAdapter, qwen4::Qwen4Adapter, qwen4::Qwen4Config};
use atlas_testkit::ok;
use atlas_testkit::qwen4_fixture::{tiny_config_json, write_qwen4_checkpoint};

use super::host_reservation::ReturnedRows;
use super::kernels::Kernels;
use super::state::{LayerState, Scratch};
use crate::runtime::forward::{RowsPlace, rows_place};
use crate::{
    ActivationStoreCapacity, DeviceStoreCapacity, GenerationOutcome, GenerationRequest,
    HostStoreCapacity, KvCacheStoreCapacity, Runtime, RuntimeDeviceCapacity, RuntimeError,
    WeightEvictionPolicy,
};

const BIG: u64 = 1 << 24;
const ROWS: u64 = 64;
const DEVICE: AllocationPlacement = AllocationPlacement::Device;

type Rt = Runtime<ReferenceDeviceMemory>;

/// The tiny model with two attention layers.
fn checkpoint() -> tempfile::TempDir {
    let mut json = tiny_config_json();
    json["text_config"]["layer_types"] = serde_json::json!([
        "linear_attention",
        "linear_attention",
        "full_attention",
        "full_attention"
    ]);
    let directory = ok(tempfile::tempdir());
    ok(write_qwen4_checkpoint(directory.path(), &json));
    directory
}

fn runtime(root: &Path, layers: u64) -> Rt {
    faulted(root, layers, ReferenceFaultPlan::new()).0
}

fn faulted(root: &Path, layers: u64, faults: ReferenceFaultPlan) -> (Rt, ReferenceMemoryProbe) {
    let config: Qwen4Config = ok(serde_json::from_slice(&ok(std::fs::read(
        root.join("config.json"),
    ))));
    let checkpoint = ok(CheckpointIndex::open(CheckpointSource::Manifest(
        root.join("model.safetensors.index.json"),
    )));
    let plan = ok(Qwen4Adapter.build_plan(&config, &checkpoint));
    let capacity = ok(ok(RuntimeDeviceCapacity::new(
        DeviceStoreCapacity::new(BIG),
        ActivationStoreCapacity::new(0),
    ))
    .with_kv_caches(KvCacheStoreCapacity::new(1 << 22)));
    let memory = ReferenceDeviceMemory::with_reported_capacity_and_fault_plan(4 * BIG, faults);
    let probe = memory.probe();
    let rt = ok(Runtime::new(
        plan,
        checkpoint,
        HostStoreCapacity::new(BIG),
        capacity,
        memory,
    ))
    .with_weight_eviction(WeightEvictionPolicy::DecayedFrequency)
    .with_sequence_reuse(ROWS)
    .with_conversation_parking(Some(1 << 30));
    (ok(rt.with_host_attention_layers(layers)), probe)
}

fn prompt(seed: u64, length: usize) -> Vec<u64> {
    (0..length as u64)
        .map(|at| (seed * 7 + at * 5 + 3) % 15)
        .collect()
}

fn generate(rt: &mut Rt, ids: &[u64]) -> GenerationOutcome {
    let request = GenerationRequest::from_prompt(
        ExecutionTraceId::new(0),
        ids.iter().map(|id| TokenId::new(*id)).collect(),
        4,
    )
    .with_logits_digests(true);
    ok(rt.generate(request))
}

/// A runtime that has parked the first conversation for a second one.
fn parked(root: &Path, layers: u64) -> Rt {
    let mut rt = runtime(root, layers);
    generate(&mut rt, &prompt(1, 33));
    generate(&mut rt, &prompt(2, 17));
    assert_eq!(rt.parked_conversation_tokens(), [36]);
    rt
}

fn bytes(rt: &Rt) -> &[u8] {
    let parking = rt.retained.parking.as_ref().expect("parking");
    &parking.parked[0].bytes
}

#[test]
fn the_parked_bytes_are_the_same_from_either_place() {
    let directory = checkpoint();
    let device = parked(directory.path(), 0);
    for layers in [1, 2] {
        let host = parked(directory.path(), layers);
        assert!(bytes(&device) == bytes(&host), "{layers} layers");
    }
}

/// Both ways of going on: after every token read, and from the mark, where
/// another reply than the parked one follows the first prompt.
#[test]
fn a_conversation_returns_into_rows_in_the_other_place() {
    let directory = checkpoint();
    let first = prompt(1, 33);
    let mut alone = runtime(directory.path(), 0);
    let reply = generate(&mut alone, &first);
    let mut whole = first.clone();
    whole.extend(reply.tokens().iter().map(|token| token.value()));
    whole.extend([2, 9]);
    let marked = [&first[..], &[(reply.tokens()[0].value() + 1) % 15, 8]].concat();
    for longer in [whole, marked] {
        let mut alone = runtime(directory.path(), 0);
        generate(&mut alone, &first);
        let want = generate(&mut alone, &longer);
        assert!(want.reused_prompt_tokens() > 0);
        for (from, to) in [(0, 2), (2, 0), (1, 2), (2, 1)] {
            let mut rt = parked(directory.path(), from);
            // The live conversation goes without the parked one, which frees
            // the runtime for another number of layers.
            let held = rt.retained.held.take().expect("a live conversation");
            ok(rt.release_held(held));
            let mut rt = ok(rt.with_host_attention_layers(to));
            let got = generate(&mut rt, &longer);
            assert_eq!(
                got.reused_prompt_tokens(),
                want.reused_prompt_tokens(),
                "{from} to {to}"
            );
            assert_eq!(got.tokens(), want.tokens(), "{from} to {to}");
            for (a, b) in got.steps().iter().zip(want.steps()) {
                assert_eq!(a.logits_digest(), b.logits_digest(), "{from} to {to}");
            }
        }
    }
}

fn assert_kind<'a>(
    allocations: impl IntoIterator<Item = &'a ReferenceAllocation>,
    kind: AllocationPlacement,
    what: &str,
) {
    for allocation in allocations {
        assert_eq!(allocation.placement(), kind, "{what}");
    }
}

/// The reference journal records both kinds of allocation alike, so only the
/// allocations themselves show which one was made.
#[test]
fn keys_and_values_are_pinned_exactly_where_their_place_is_host_memory() {
    let directory = checkpoint();
    for layers in [0, 1, 2] {
        for reserve in [false, true] {
            let case = format!("{layers} layers, reserved {reserve}");
            let mut rt = runtime(directory.path(), layers);
            if reserve {
                rt = ok(rt.reserve_host_rows(ROWS));
            }
            let mut pinned = 0;
            for operation in 0..rt.plan().operations().len() {
                let host = rows_place(rt.plan(), operation, layers) == RowsPlace::HostMemory;
                let Some(reserved) = rt.host_rows.as_mut() else {
                    break;
                };
                let rows = reserved.lend(operation);
                assert_eq!(rows.is_some(), host, "{case}: operation {operation}");
                if let Some(rows) = rows {
                    assert_kind(&rows, AllocationPlacement::PinnedHost, &case);
                    reserved.put_back(operation, rows);
                    pinned += 1;
                }
            }
            assert_eq!(pinned, if reserve { layers } else { 0 }, "{case}");
            let state = ok(rt.new_qwen4_state(ROWS));
            let mut attention = 0;
            for (operation, layer) in state.layers.iter().enumerate() {
                match layer {
                    LayerState::None => {}
                    LayerState::TokenMix { conv, recurrent } => {
                        assert_kind([conv, recurrent], DEVICE, &case);
                    }
                    LayerState::Attention {
                        keys,
                        values,
                        place,
                        index,
                    } => {
                        attention += 1;
                        let want = rows_place(rt.plan(), operation, layers);
                        assert_eq!(*place, want, "{case}: operation {operation}");
                        let kind = match want {
                            RowsPlace::Device => DEVICE,
                            RowsPlace::HostMemory => AllocationPlacement::PinnedHost,
                        };
                        assert_kind([keys, values], kind, &case);
                        assert!(!index.is_empty());
                        assert_kind(index, DEVICE, &case);
                    }
                    LayerState::Ngram { history, .. } => assert_kind([history], DEVICE, &case),
                }
            }
            assert_eq!(attention, 2, "{case}");
            assert_kind(state.scratch.free.values().flatten(), DEVICE, &case);
            ok(rt.release_qwen4_state(state));
        }
    }
}

/// Journal entries of `operation` that completed.
fn completed(probe: &ReferenceMemoryProbe, operation: DeviceMemoryOperation) -> usize {
    ok(probe.events())
        .iter()
        .filter(|event| event.operation() == operation)
        .filter(|event| event.outcome() == DeviceMemoryOutcome::Completed)
        .count()
}

/// Rows that came back unsettled are lent only after a wait that succeeds.
#[test]
fn unsettled_rows_are_not_lent_while_the_wait_for_them_fails() {
    let directory = checkpoint();
    let faults = ReferenceFaultPlan::new().fail_wait_on_call(1);
    let (rt, probe) = faulted(directory.path(), 2, faults);
    let mut rt = ok(rt.reserve_host_rows(ROWS));
    assert_eq!(completed(&probe, DeviceMemoryOperation::Synchronize), 0);
    rt.host_rows.as_mut().expect("a reservation").returned = ReturnedRows::MayBeInUse;
    let allocations = completed(&probe, DeviceMemoryOperation::Allocate);
    match rt.new_qwen4_state(ROWS) {
        Err(RuntimeError::StreamBackend { .. }) => {}
        Err(other) => panic!("{other:?}"),
        Ok(_) => panic!("lent unsettled rows"),
    }
    assert_eq!(
        completed(&probe, DeviceMemoryOperation::Allocate),
        allocations
    );
    let reserved = rt.host_rows.as_ref().expect("a reservation");
    assert_eq!(reserved.returned, ReturnedRows::MayBeInUse);
    assert!(reserved.check(ROWS).is_ok(), "rows were lent");
    let state = ok(rt.new_qwen4_state(ROWS));
    assert_eq!(completed(&probe, DeviceMemoryOperation::Synchronize), 1);
    let reserved = rt.host_rows.as_ref().expect("a reservation");
    assert_eq!(reserved.returned, ReturnedRows::Settled);
    ok(rt.release_qwen4_state(state));
}

/// Fails allocation `call` of the first pinned layer's state, built into a pool
/// of the test's own, and looks what the pool was left with. Calls 1 and 2 are
/// the keys and values, the later ones the indexer pieces.
fn pool_after_a_failed_allocation(call: u64) {
    let directory = checkpoint();
    let faults = ReferenceFaultPlan::new().fail_allocate_on_call(call);
    let (mut rt, probe) = faulted(directory.path(), 2, faults);
    let precision = rt.plan.activation_precision();
    let (operation, plan) = rt
        .plan
        .operations()
        .iter()
        .enumerate()
        .find_map(|(index, operation)| match operation.attention() {
            Some(AttentionPlan::Grouped(grouped)) => Some((index, grouped)),
            _ => None,
        })
        .expect("an attention layer");
    let mut pool = Scratch::default();
    let mut kernels = Kernels::<ReferenceDeviceMemory> {
        plan: &rt.plan,
        store: &rt.weights.device_store,
        memory: &mut rt.device_memory,
        pool: &mut pool,
        op: operation,
        precision,
        prompt_chunk: rt.prompt_chunk,
    };
    let built = kernels.attention_state(plan, RowsPlace::HostMemory, ROWS, precision, None);
    assert!(built.is_err(), "call {call}");
    let pooled = pool.free.values().flatten();
    assert_kind(pooled, DEVICE, &format!("pool after call {call}"));
    // Every pinned allocation made is released, not merely forgotten.
    let events = ok(probe.events());
    let made = events
        .iter()
        .filter(|event| event.operation() == DeviceMemoryOperation::Allocate)
        .take(usize::try_from((call - 1).min(2)).expect("a small count"));
    for one in made {
        assert!(
            events.iter().any(|event| {
                event.release_kind() == Some(ReleaseKind::Explicit)
                    && event.allocation() == one.allocation()
            }),
            "call {call}"
        );
    }
}

#[test]
fn pinned_keys_never_enter_the_pool_when_the_values_fail() {
    pool_after_a_failed_allocation(2);
}

#[test]
fn pinned_rows_never_enter_the_pool_when_an_indexer_piece_fails() {
    for call in 3..=5 {
        pool_after_a_failed_allocation(call);
    }
}
