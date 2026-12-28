use crate::TEST_LOCK;
use atlas_backend::{DeviceMemoryOperation, NumericalExecutionOperation, NumericalPrimitive};
use atlas_backend_cpu::{ReferenceDeviceMemory, ReferenceFaultPlan, ReferenceOperation};
use atlas_core::{ExecutionContext, ExecutionTraceId, TokenId, TokenPosition};
use atlas_models::{
    ModelAdapter,
    synthetic::{SyntheticMoeAdapter, SyntheticMoeConfig},
};
use atlas_runtime::*;
use atlas_testkit::forward_fixture::*;
use atlas_testkit::ok;
use std::mem::discriminant;

type Rt = Runtime<ReferenceDeviceMemory>;

const STAGE_B: StageSynchronization = StageSynchronization::Deferred {
    experts: true,
    rest: true,
};

fn runtime(policy: StageSynchronization, activation: u64, faults: ReferenceFaultPlan) -> Rt {
    let config = SyntheticMoeConfig::tiny();
    let (_dir, checkpoint, _) = build_synthetic_checkpoint(&config);
    let plan = ok(SyntheticMoeAdapter.build_plan(&config, &checkpoint));
    let runtime = ok(Runtime::new(
        plan,
        checkpoint,
        HostStoreCapacity::new(65536),
        ok(RuntimeDeviceCapacity::new(
            DeviceStoreCapacity::new(65536),
            ActivationStoreCapacity::new(activation),
        )),
        ReferenceDeviceMemory::with_reported_capacity_and_fault_plan(131_072, faults),
    ));
    runtime.with_stage_synchronization(policy)
}

fn context() -> ExecutionContext {
    ExecutionContext::new(
        ExecutionTraceId::new(1),
        TokenId::new(3),
        TokenPosition::new(0),
    )
}

fn timeline(r: &Rt) -> Vec<ReferenceOperation> {
    ok(r.device_memory().probe().timeline())
        .iter()
        .map(|e| e.operation())
        .collect()
}

fn is_wait(op: &ReferenceOperation) -> bool {
    matches!(
        op,
        ReferenceOperation::Memory(DeviceMemoryOperation::Synchronize)
    )
}

fn count(r: &Rt, operation: DeviceMemoryOperation) -> usize {
    timeline(r)
        .iter()
        .filter(|op| **op == ReferenceOperation::Memory(operation))
        .count()
}

#[test]
fn a_deferred_token_gives_the_same_result_with_fewer_waits_and_nothing_left_retiring() {
    let _guard = ok(TEST_LOCK.lock());
    let mut base = runtime(
        StageSynchronization::PerStage,
        256,
        ReferenceFaultPlan::new(),
    );
    let expected = ok(base.execute_single_token_forward(context()));
    let mut deferred = runtime(STAGE_B, 256, ReferenceFaultPlan::new());
    let actual = ok(deferred.execute_single_token_forward(context()));
    assert_eq!(actual.selected_token(), expected.selected_token());
    assert_eq!(actual.selected_logit(), expected.selected_logit());
    assert_eq!(actual.logits_digest(), expected.logits_digest());
    assert_eq!(deferred.activation_store().retiring_bytes(), 0);
    assert_eq!(
        deferred.activation_store().resident_bytes(),
        base.activation_store().resident_bytes()
    );
    let waits = |r: &Rt| timeline(r).iter().filter(|op| is_wait(op)).count();
    assert!(waits(&deferred) < waits(&base));
    assert!(waits(&deferred) < launches(&deferred));
    assert_eq!(
        count(&deferred, DeviceMemoryOperation::Release),
        count(&base, DeviceMemoryOperation::Release)
    );
    ok(deferred.evict_activation(actual.logits()));
    assert_eq!(deferred.activation_store().resident_bytes(), 0);
}

#[test]
fn per_stage_accounting_returns_after_the_token() {
    let _guard = ok(TEST_LOCK.lock());
    let mut r = runtime(STAGE_B, 256, ReferenceFaultPlan::new());
    let first = ok(r.execute_single_token_forward(context()));
    ok(r.evict_activation(first.logits()));
    let second = ok(r.execute_single_token_forward(context()));
    assert_eq!(second.selected_token(), first.selected_token());
    assert_eq!(r.activation_store().retiring_bytes(), 0);
    assert_eq!(r.stage_synchronization(), STAGE_B);
}

#[test]
fn a_tight_activation_capacity_flushes_and_retries_instead_of_failing() {
    let _guard = ok(TEST_LOCK.lock());
    let mut tightest = 0;
    for capacity in 1..=256_u64 {
        let mut r = runtime(
            StageSynchronization::PerStage,
            capacity,
            ReferenceFaultPlan::new(),
        );
        if r.execute_single_token_forward(context()).is_ok() {
            tightest = capacity;
            break;
        }
    }
    assert!(tightest > 0);
    let mut r = runtime(STAGE_B, tightest, ReferenceFaultPlan::new());
    let mut base = runtime(
        StageSynchronization::PerStage,
        tightest,
        ReferenceFaultPlan::new(),
    );
    let expected = ok(base.execute_single_token_forward(context()));
    let actual = ok(r.execute_single_token_forward(context()));
    assert_eq!(actual.logits_digest(), expected.logits_digest());
    assert_eq!(r.activation_store().retiring_bytes(), 0);
}

#[test]
fn weights_staged_beside_launches_are_ordered_before_the_next_launch() {
    let _guard = ok(TEST_LOCK.lock());
    let mut r = runtime(STAGE_B, 256, ReferenceFaultPlan::new());
    ok(r.execute_single_token_forward(context()));
    // On this backend ordering the launches after the copies is a wait.
    let (mut launched, mut unordered, mut beside) = (false, false, false);
    for op in timeline(&r) {
        match op {
            ReferenceOperation::Numerical {
                operation: NumericalExecutionOperation::Execute,
                ..
            }
            | ReferenceOperation::ExecuteEmbedding
            | ReferenceOperation::ExecuteLinear => {
                assert!(!unordered, "a launch may overtake a weight copy");
                launched = true;
            }
            ReferenceOperation::Memory(DeviceMemoryOperation::Synchronize) => {
                (launched, unordered) = (false, false);
            }
            ReferenceOperation::Memory(DeviceMemoryOperation::PopulateFromHost) => {
                beside |= launched;
                unordered = true;
            }
            _ => {}
        }
    }
    assert!(beside, "no weights were staged beside launched work");
}

#[test]
fn a_mid_token_error_under_deferral_leaks_nothing_and_matches_per_stage() {
    let _guard = ok(TEST_LOCK.lock());
    let plans: Vec<Box<dyn Fn() -> ReferenceFaultPlan>> = vec![
        Box::new(|| {
            ReferenceFaultPlan::new().fail_numerical_on_call(NumericalPrimitive::Residual, 1)
        }),
        Box::new(|| {
            ReferenceFaultPlan::new().fail_numerical_on_call(NumericalPrimitive::Residual, 3)
        }),
        Box::new(|| ReferenceFaultPlan::new().fail_execute_linear_on_call(2)),
        Box::new(|| ReferenceFaultPlan::new().fail_router_readback_on_call(2)),
        Box::new(|| ReferenceFaultPlan::new().fail_router_readback_on_call(3)),
    ];
    for (index, plan) in plans.iter().enumerate() {
        let mut base = runtime(StageSynchronization::PerStage, 256, plan());
        let mut deferred = runtime(STAGE_B, 256, plan());
        let expected = base.execute_single_token_forward(context());
        let actual = deferred.execute_single_token_forward(context());
        assert!(expected.is_err() && actual.is_err(), "plan {index}");
        let (Err(expected), Err(actual)) = (expected, actual) else {
            continue;
        };
        assert_eq!(expected.to_string(), actual.to_string(), "plan {index}");
        let store = |r: &Rt| {
            let s = r.activation_store();
            (
                s.resident_bytes(),
                s.reserved_bytes(),
                s.quarantined_bytes(),
                s.retiring_bytes(),
            )
        };
        assert_eq!(store(&deferred), store(&base), "plan {index}");
        assert_eq!(
            count(&deferred, DeviceMemoryOperation::Release),
            count(&base, DeviceMemoryOperation::Release),
            "plan {index}"
        );
        assert_eq!(
            count(&deferred, DeviceMemoryOperation::Allocate),
            count(&base, DeviceMemoryOperation::Allocate),
            "plan {index}"
        );
    }
}

const REST_ONLY: StageSynchronization = StageSynchronization::Deferred {
    experts: false,
    rest: true,
};

const ROOMY: u64 = 1024;

fn store(r: &Rt) -> (u64, u64, u64, u64) {
    let s = r.activation_store();
    (
        s.resident_bytes(),
        s.reserved_bytes(),
        s.quarantined_bytes(),
        s.retiring_bytes(),
    )
}

fn launches(r: &Rt) -> usize {
    timeline(r)
        .iter()
        .filter(|op| {
            matches!(
                op,
                ReferenceOperation::Numerical {
                    operation: NumericalExecutionOperation::Execute,
                    ..
                } | ReferenceOperation::ExecuteEmbedding
                    | ReferenceOperation::ExecuteLinear
            )
        })
        .count()
}

#[test]
fn a_fault_on_a_deferrable_synchronize_never_fires_under_full_deferral() {
    let _guard = ok(TEST_LOCK.lock());
    let mut clean = runtime(
        StageSynchronization::PerStage,
        256,
        ReferenceFaultPlan::new(),
    );
    let expected = ok(clean.execute_single_token_forward(context()));
    let waits = |policy: StageSynchronization| {
        let mut r = runtime(policy, 256, ReferenceFaultPlan::new());
        ok(r.execute_single_token_forward(context()));
        count(&r, DeviceMemoryOperation::Synchronize) as u64
    };
    let per_stage_waits = waits(StageSynchronization::PerStage);
    let deferred_waits = waits(STAGE_B);
    assert!(
        deferred_waits < per_stage_waits,
        "deferred {deferred_waits} waits, per-stage {per_stage_waits}"
    );
    // A wait fault past the deferred token's last wait is reached per stage only.
    for call in deferred_waits + 1..=per_stage_waits {
        let plan = ReferenceFaultPlan::new().fail_wait_on_call(call);
        let mut per_stage = runtime(StageSynchronization::PerStage, 256, plan);
        assert!(
            per_stage.execute_single_token_forward(context()).is_err(),
            "wait {call}: PerStage must hit the fault"
        );
        let mut deferred = runtime(STAGE_B, 256, plan);
        let actual = ok(deferred.execute_single_token_forward(context()));
        assert_eq!(
            actual.selected_token(),
            expected.selected_token(),
            "wait {call}"
        );
        assert_eq!(
            actual.selected_logit().to_bits(),
            expected.selected_logit().to_bits(),
            "wait {call}"
        );
        assert_eq!(
            actual.logits_digest(),
            expected.logits_digest(),
            "wait {call}"
        );
        assert_eq!(store(&deferred).3, 0, "wait {call}");
    }
}

#[test]
fn a_fault_on_a_host_readback_still_fails_there_and_leaks_nothing() {
    let _guard = ok(TEST_LOCK.lock());
    // The tiny model reads the router scores of each of its two layers back,
    // then the logits: three readbacks, each a real wait.
    for call in 1..=3 {
        let plan =
            |_: StageSynchronization| ReferenceFaultPlan::new().fail_router_readback_on_call(call);
        check_readback_fault("copy", call, plan);
    }
    // The wait after a router readback is a generic wait; its index among all
    // waits differs per policy, so it is found from a clean run of each.
    let mut found = 0;
    for call in 1..=3 {
        let plan = |policy: StageSynchronization| {
            ReferenceFaultPlan::new().fail_wait_on_call(readback_wait(policy, call))
        };
        check_readback_fault("synchronize", call, plan);
        found += 1;
    }
    assert_eq!(found, 3);
}

fn readback_wait(policy: StageSynchronization, readback: u64) -> u64 {
    let mut clean = runtime(policy, 256, ReferenceFaultPlan::new());
    ok(clean.execute_single_token_forward(context()));
    let (mut readbacks, mut waits) = (0, 0);
    for op in timeline(&clean) {
        match op {
            ReferenceOperation::RouterReadback(_) => readbacks += 1,
            ReferenceOperation::Memory(DeviceMemoryOperation::Synchronize) => {
                waits += 1;
                if readbacks == readback {
                    return waits;
                }
            }
            _ => {}
        }
    }
    panic!("no wait follows router readback {readback}");
}

fn check_readback_fault(
    kind: &str,
    call: u64,
    plan: impl Fn(StageSynchronization) -> ReferenceFaultPlan,
) {
    let mut base = runtime(
        StageSynchronization::PerStage,
        256,
        plan(StageSynchronization::PerStage),
    );
    let mut deferred = runtime(STAGE_B, 256, plan(STAGE_B));
    let (Err(expected), Err(actual)) = (
        base.execute_single_token_forward(context()),
        deferred.execute_single_token_forward(context()),
    ) else {
        panic!("{kind} readback {call}: both policies must fail");
    };
    assert_eq!(
        discriminant(&expected),
        discriminant(&actual),
        "{kind} readback {call}"
    );
    // A wait fault names its index among all waits, which differs per policy.
    if kind == "copy" {
        assert_eq!(expected.to_string(), actual.to_string(), "{kind} {call}");
    }
    assert_eq!(launches(&deferred), launches(&base), "{kind} {call}");
    assert_eq!(store(&deferred), (0, 0, 0, 0), "{kind} readback {call}");
    for operation in [
        DeviceMemoryOperation::Allocate,
        DeviceMemoryOperation::Release,
    ] {
        assert_eq!(
            count(&deferred, operation),
            count(&base, operation),
            "{kind} readback {call}"
        );
    }
}

fn barrier_count(activation: u64) -> u64 {
    let mut clean = runtime(STAGE_B, activation, ReferenceFaultPlan::new());
    ok(clean.execute_single_token_forward(context()));
    count(&clean, DeviceMemoryOperation::Synchronize) as u64
}

#[test]
fn a_fault_on_a_deferred_barrier_withholds_the_retiring_bytes_and_the_next_token_recovers() {
    let _guard = ok(TEST_LOCK.lock());
    let mut clean = runtime(
        StageSynchronization::PerStage,
        ROOMY,
        ReferenceFaultPlan::new(),
    );
    let expected = ok(clean.execute_single_token_forward(context()));
    let mut barriers_hit = 0;
    let mut withheld_somewhere = false;
    for call in 1..=barrier_count(ROOMY) {
        let mut r = runtime(
            STAGE_B,
            ROOMY,
            ReferenceFaultPlan::new().fail_wait_on_call(call),
        );
        // Some synchronisations belong to weight staging and fail with their
        // own error; only the flush barriers are under test here.
        let Err(RuntimeError::DeferredSynchronize(failure)) =
            r.execute_single_token_forward(context())
        else {
            continue;
        };
        barriers_hit += 1;
        assert!(
            failure.first_operation <= failure.last_operation,
            "call {call}"
        );
        withheld_somewhere |= failure.retiring_bytes > 0;
        // The token's cleanup retired more behind the failed barrier; all of it
        // is still withheld.
        let (resident, reserved, quarantined, retiring) = store(&r);
        assert!(retiring >= failure.retiring_bytes, "call {call}");
        assert_eq!((resident, reserved, quarantined), (0, 0, 0), "call {call}");
        assert_eq!(
            r.activation_store().available_bytes(),
            ROOMY - retiring,
            "call {call}"
        );
        let next = ok(r.execute_single_token_forward(context()));
        assert_eq!(next.selected_token(), expected.selected_token(), "{call}");
        assert_eq!(
            next.logits_digest(),
            expected.logits_digest(),
            "call {call}"
        );
        assert_eq!(store(&r).3, 0, "call {call}");
        ok(r.evict_activation(next.logits()));
        assert_eq!(store(&r), (0, 0, 0, 0), "call {call}");
    }
    assert!(barriers_hit > 0, "no fault reached a flush barrier");
    // A barrier early in the token has nothing retiring yet; a later one does.
    assert!(withheld_somewhere, "no barrier failed with bytes retiring");
}

const EMBEDDING_BYTES: u64 = 32;

/// At the tight capacity the bytes a failed barrier withholds can leave less
/// than the next token's first reservation needs; that token's embedding must
/// run the barrier itself before reserving, not fail for lack of room.
#[test]
fn a_tight_capacity_next_token_releases_withheld_bytes_before_its_first_reservation() {
    let _guard = ok(TEST_LOCK.lock());
    const TIGHT: u64 = 256;
    let mut clean = runtime(
        StageSynchronization::PerStage,
        TIGHT,
        ReferenceFaultPlan::new(),
    );
    let expected = ok(clean.execute_single_token_forward(context()));
    let mut starved = 0;
    for call in 1..=barrier_count(TIGHT) {
        let mut r = runtime(
            STAGE_B,
            TIGHT,
            ReferenceFaultPlan::new().fail_wait_on_call(call),
        );
        let Err(RuntimeError::DeferredSynchronize(failure)) =
            r.execute_single_token_forward(context())
        else {
            continue;
        };
        if failure.retiring_bytes == 0 {
            continue;
        }
        if r.activation_store().available_bytes() < EMBEDDING_BYTES {
            starved += 1;
        }
        let next = ok(r.execute_single_token_forward(context()));
        assert_eq!(next.selected_token(), expected.selected_token(), "{call}");
        assert_eq!(
            next.logits_digest(),
            expected.logits_digest(),
            "call {call}"
        );
        assert_eq!(store(&r).3, 0, "call {call}");
        ok(r.evict_activation(next.logits()));
        assert_eq!(store(&r), (0, 0, 0, 0), "call {call}");
    }
    assert!(starved > 0, "no barrier left less room than the embedding");
}

#[test]
fn deferring_only_the_rest_matches_per_stage_and_leaves_nothing_retiring() {
    let _guard = ok(TEST_LOCK.lock());
    let mut base = runtime(
        StageSynchronization::PerStage,
        256,
        ReferenceFaultPlan::new(),
    );
    let expected = ok(base.execute_single_token_forward(context()));
    let mut rest = runtime(REST_ONLY, 256, ReferenceFaultPlan::new());
    let actual = ok(rest.execute_single_token_forward(context()));
    assert_eq!(rest.stage_synchronization(), REST_ONLY);
    assert_eq!(actual.selected_token(), expected.selected_token());
    assert_eq!(
        actual.selected_logit().to_bits(),
        expected.selected_logit().to_bits()
    );
    assert_eq!(actual.logits_digest(), expected.logits_digest());
    assert_eq!(store(&rest).3, 0);
    assert_eq!(
        store(&rest).0,
        base.activation_store().resident_bytes(),
        "only the logits stay resident"
    );
    ok(rest.evict_activation(actual.logits()));
    assert_eq!(store(&rest), (0, 0, 0, 0));
}

#[test]
fn consecutive_deferred_tokens_over_a_kv_cache_match_per_stage() {
    let _guard = ok(TEST_LOCK.lock());
    let generate = |policy: StageSynchronization| {
        let config = SyntheticMoeConfig::tiny();
        let (_dir, checkpoint, _) = build_synthetic_checkpoint(&config);
        let plan = ok(SyntheticMoeAdapter.build_plan(&config, &checkpoint));
        let capacity = ok(ok(RuntimeDeviceCapacity::new(
            DeviceStoreCapacity::new(65536),
            ActivationStoreCapacity::new(1024),
        ))
        .with_kv_caches(KvCacheStoreCapacity::new(4 * 128)));
        let backend = ReferenceDeviceMemory::with_reported_capacity_and_fault_plan(
            131_072,
            ReferenceFaultPlan::new(),
        );
        let mut r = ok(Runtime::new(
            plan,
            checkpoint,
            HostStoreCapacity::new(65536),
            capacity,
            backend,
        ))
        .with_stage_synchronization(policy);
        let outcome = ok(r.generate(
            GenerationRequest::new(
                ExecutionTraceId::new(7302),
                TokenId::new(3),
                TokenPosition::new(0),
                4,
            )
            .with_logits_digests(true),
        ));
        assert_eq!(r.activation_store().retiring_bytes(), 0);
        assert_eq!(r.activation_store().resident_bytes(), 0);
        outcome
    };
    let expected = generate(StageSynchronization::PerStage);
    assert_eq!(expected.tokens().len(), 4);
    for policy in [STAGE_B, REST_ONLY] {
        let actual = generate(policy);
        assert_eq!(actual.tokens(), expected.tokens(), "{policy:?}");
        let key = |o: &GenerationOutcome| {
            o.steps()
                .iter()
                .map(|s| (s.selected_logit().to_bits(), s.logits_digest()))
                .collect::<Vec<_>>()
        };
        assert_eq!(key(&actual), key(&expected), "{policy:?}");
    }
}
