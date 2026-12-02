use atlas_testkit::deepseek_adapter_fixture as adapter_fixture;
use atlas_testkit::latent_fixture as fixture;

use std::collections::BTreeMap;

use atlas_backend::NumericalExecutionOperation as Stage;
use atlas_backend_cpu::{ReferenceDeviceMemory, ReferenceFaultPlan, ReferenceOperation};
use atlas_core::{
    ActivationId, AttentionCompression, CompressorGeometry, ExecutionContext, ExecutionTraceId,
    KvCacheId, LatentSinkAttentionPlan, StoredDType, TokenId, TokenPosition, WeightGroupId,
};
use atlas_runtime::{
    ActivationStoreCapacity, CompressorCaches, DeviceStoreCapacity, HostStoreCapacity,
    KvAttentionError, KvCacheGeometry, KvCacheRole, KvCacheStoreCapacity, OperationInput, Runtime,
    RuntimeDeviceCapacity, RuntimeError, SchedulerAction, SchedulerActionOutcome,
};
use fixture::ok;

const SEED: u64 = 0x5eed_adab;
const RATIO: u64 = 8;
const ROWS: u64 = 16;

type Reference = Runtime<ReferenceDeviceMemory>;

struct Set {
    r: Reference,
    input: ActivationId,
    window: KvCacheId,
    pre_pool: KvCacheId,
    compressed: KvCacheId,
    width: u64,
}

fn context(position: u64) -> ExecutionContext {
    ExecutionContext::new(
        ExecutionTraceId::new(6330),
        TokenId::new(0),
        TokenPosition::new(position),
    )
}

fn setup(layer: usize, faults: ReferenceFaultPlan, compressed_rows: u64) -> Set {
    setup_with(layer, faults, compressed_rows, None)
}

fn setup_with(
    layer: usize,
    faults: ReferenceFaultPlan,
    compressed_rows: u64,
    compressor: Option<CompressorGeometry>,
) -> Set {
    let t = match compressor {
        Some(geometry) => adapter_fixture::adapter_tiny_compressor_geometry(
            SEED,
            geometry.coefficient() as usize,
            geometry.head_dim() as usize,
        ),
        None => adapter_fixture::adapter_tiny_compressor_only(SEED),
    };
    let index = t.index();
    let (tensors, group, latent) =
        fixture::latent_group(&index, &t.args, layer, WeightGroupId::new(1));
    let latent = match (compressor, latent.compression()) {
        (Some(geometry), AttentionCompression::Compressed { ratio, indexer, .. }) => {
            ok(LatentSinkAttentionPlan::new(
                latent.hidden_size(),
                latent.heads(),
                latent.head_dimension(),
                latent.rotary_dimensions(),
                latent.query_rank(),
                latent.output_groups(),
                latent.output_rank(),
                latent.epsilon(),
                latent.window(),
                latent.rope(),
                ok(AttentionCompression::compressed(ratio, geometry, indexer)),
            ))
        }
        _ => latent,
    };
    let plan = fixture::attention_model_from(
        (tensors, group, latent),
        fixture::spec_of(&index, "embed.weight", None),
        layer,
    );
    let mut r = ok(Runtime::new(
        plan,
        index,
        HostStoreCapacity::new(1 << 22),
        ok(ok(RuntimeDeviceCapacity::new(
            DeviceStoreCapacity::new(1 << 22),
            ActivationStoreCapacity::new(1 << 18),
        ))
        .with_kv_caches(KvCacheStoreCapacity::new(1 << 16))),
        ReferenceDeviceMemory::with_reported_capacity_and_fault_plan(1 << 24, faults),
    ));
    let mut input = None;
    for action in ok(r.next_actions(
        0,
        Some(OperationInput::Token {
            execution: context(0),
        }),
        None,
    )) {
        if let SchedulerActionOutcome::Executed { activation, .. } =
            ok(r.execute_embedding_scheduler_action(action))
        {
            input = Some(activation);
        }
    }
    let input = match input {
        Some(v) => v,
        None => panic!("the embedding produced no activation"),
    };
    for action in ok(r.next_actions(
        1,
        Some(OperationInput::Activation {
            execution: context(0),
            activation: input,
        }),
        None,
    )) {
        if !matches!(action, SchedulerAction::Execute { .. }) {
            ok(r.execute_attention_scheduler_action(action));
        }
    }
    let width = t.args.head_dim as u64;
    let layer = layer as u32;
    let mut make = |role, rows| {
        ok(r.create_kv_cache(KvCacheGeometry::new(
            layer,
            role,
            rows,
            1,
            width,
            StoredDType::F32,
        )))
    };
    let window = make(KvCacheRole::KeyValue, ROWS);
    let pre_pool = make(KvCacheRole::KeyAndValuePlanes, ROWS);
    let compressed = make(KvCacheRole::KeyValue, compressed_rows);
    Set {
        r,
        input,
        window,
        pre_pool,
        compressed,
        width,
    }
}

fn step_with(
    position: u64,
    (window, pre_pool, compressed): (KvCacheId, KvCacheId, Option<KvCacheId>),
    s: &mut Set,
) -> Result<SchedulerActionOutcome, RuntimeError> {
    s.r.execute_attention_scheduler_action(SchedulerAction::Execute {
        operation_index: 1,
        input: OperationInput::ActivationWithKvCaches {
            execution: context(position),
            activation: s.input,
            window,
            main: CompressorCaches {
                pre_pool,
                compressed,
            },
            indexer: None,
        },
    })
}

fn step(s: &mut Set, position: u64) -> Result<SchedulerActionOutcome, RuntimeError> {
    let caches = (s.window, s.pre_pool, Some(s.compressed));
    step_with(position, caches, s)
}

fn rows(s: &Set) -> [u64; 3] {
    [s.window, s.pre_pool, s.compressed].map(|id| match s.r.kv_cache_store().cache(id) {
        Some(cache) => cache.committed_rows(),
        None => panic!("cache {id:?} is gone"),
    })
}

fn counts(r: &Reference) -> BTreeMap<String, u64> {
    let mut all = BTreeMap::new();
    for event in ok(r.device_memory().probe().timeline()) {
        let kind = match event.operation() {
            ReferenceOperation::Numerical { .. }
            | ReferenceOperation::ExecuteLinear
            | ReferenceOperation::SynchronizeLinear => format!("{:?}", event.operation()),
            _ => continue,
        };
        *all.entry(kind).or_insert(0) += 1;
    }
    all
}

fn events(r: &Reference) -> usize {
    ok(r.device_memory().probe().timeline()).len()
}

fn refusal(result: Result<SchedulerActionOutcome, RuntimeError>) -> KvAttentionError {
    match result {
        Err(RuntimeError::KvAttention(error)) => *error,
        other => panic!("expected a KV attention refusal, got {other:?}"),
    }
}

fn before_the_group(s: &mut Set) {
    for position in 0..RATIO - 1 {
        ok(step(s, position));
    }
}

fn plan_fault(faults: ReferenceFaultPlan, kind: &str, call: u64) -> ReferenceFaultPlan {
    match kind {
        "ExecuteLinear" => faults.fail_execute_linear_on_call(call),
        "SynchronizeLinear" => faults.fail_synchronize_linear_on_call(call),
        other => {
            let (primitive, phase) = numerical(other);
            faults.fail_numerical_on_call(primitive, phase, call)
        }
    }
}

fn numerical(kind: &str) -> (atlas_backend::NumericalPrimitive, Stage) {
    use atlas_backend::NumericalPrimitive as P;
    const ALL: [P; 8] = [
        P::BlockScaledFp8Linear,
        P::RmsNormalization,
        P::UnweightedRmsNormalization,
        P::TailRotary,
        P::SinkAttention,
        P::CompressorPool,
        P::DeviceCopy,
        P::Bf16Rounding,
    ];
    for primitive in ALL
        .into_iter()
        .chain([P::ActivationQuantization, P::KvFakeQuantization])
    {
        for phase in [Stage::Execute, Stage::Synchronize] {
            if kind
                == format!(
                    "{:?}",
                    ReferenceOperation::Numerical {
                        primitive,
                        operation: phase
                    }
                )
            {
                return (primitive, phase);
            }
        }
    }
    panic!("unknown backend call kind {kind}");
}

#[test]
fn the_first_group_commits_a_row_in_each_of_the_three_caches() {
    let mut s = setup(1, ReferenceFaultPlan::new(), 1);
    before_the_group(&mut s);
    assert_eq!(rows(&s), [7, 7, 0]);
    ok(step(&mut s, RATIO - 1));
    assert_eq!(rows(&s), [8, 8, 1]);
}

#[test]
fn a_backend_failure_at_any_call_of_the_group_completing_step_leaves_nothing_pending() {
    let mut clean = setup(1, ReferenceFaultPlan::new(), 1);
    before_the_group(&mut clean);
    let before = counts(&clean.r);
    ok(step(&mut clean, RATIO - 1));
    let after = counts(&clean.r);
    let mut injected = 0;
    for (kind, total) in &after {
        let delta = total - before.get(kind).copied().unwrap_or(0);
        for call in 1..=delta {
            let faults = plan_fault(
                ReferenceFaultPlan::new(),
                kind,
                before.get(kind).copied().unwrap_or(0) + call,
            );
            let mut s = setup(1, faults, 1);
            before_the_group(&mut s);
            let resident = s.r.activation_store().resident_bytes();
            let error = step(&mut s, RATIO - 1);
            assert!(error.is_err(), "{kind} call {call}: the fault did not fire");
            injected += 1;
            assert_eq!(rows(&s), [7, 7, 0], "{kind} call {call}");
            assert_eq!(
                s.r.activation_store().resident_bytes(),
                resident,
                "{kind} {call}"
            );
            assert_eq!(s.r.activation_store().reserved_bytes(), 0, "{kind} {call}");
            ok(step(&mut s, RATIO - 1));
            assert_eq!(rows(&s), [8, 8, 1], "{kind} call {call} retry");
        }
    }
    assert!(injected >= 20, "only {injected} faults injected");
    assert!(after.contains_key("ExecuteLinear"));
    assert!(after.keys().any(|k| k.contains("CompressorPool")));
    assert!(after.keys().any(|k| k.contains("DeviceCopy")));
}

#[test]
fn a_cache_set_on_a_window_only_layer_is_refused_without_backend_events() {
    let mut s = setup(0, ReferenceFaultPlan::new(), 1);
    let seen = events(&s.r);
    let error = refusal(step(&mut s, 0));
    assert!(
        matches!(error, KvAttentionError::CacheSetUnsupported { .. }),
        "{error:?}"
    );
    assert_eq!(events(&s.r), seen);
    assert_eq!(rows(&s), [0, 0, 0]);
}

#[test]
fn aliased_caches_are_refused_without_backend_events() {
    let mut s = setup(1, ReferenceFaultPlan::new(), 1);
    let seen = events(&s.r);
    let window = s.window;
    let error = refusal(step_with(0, (window, window, Some(s.compressed)), &mut s));
    assert!(
        matches!(error, KvAttentionError::CachesAliased { .. }),
        "{error:?}"
    );
    assert_eq!(events(&s.r), seen);
}

#[test]
fn a_missing_compressed_cache_is_refused_when_the_group_completes() {
    let mut s = setup(1, ReferenceFaultPlan::new(), 1);
    before_the_group(&mut s);
    let seen = events(&s.r);
    let error = refusal(step_with(7, (s.window, s.pre_pool, None), &mut s));
    assert!(
        matches!(error, KvAttentionError::CompressedCacheRequired { .. }),
        "{error:?}"
    );
    assert_eq!(events(&s.r), seen);
    assert_eq!(rows(&s), [7, 7, 0]);
}

#[test]
fn a_compressed_cache_with_the_wrong_row_count_is_refused() {
    let mut s = setup(1, ReferenceFaultPlan::new(), 2);
    for position in 0..RATIO {
        ok(step(&mut s, position));
    }
    assert_eq!(rows(&s), [8, 8, 1]);
    let layer = 1;
    let fresh = ok(s.r.create_kv_cache(KvCacheGeometry::new(
        layer,
        KvCacheRole::KeyValue,
        2,
        1,
        s.width,
        StoredDType::F32,
    )));
    let seen = events(&s.r);
    let error = refusal(step_with(8, (s.window, s.pre_pool, Some(fresh)), &mut s));
    assert!(
        matches!(
            error,
            KvAttentionError::CompressedRowsMismatch {
                expected_rows: 1,
                committed_rows: 0,
                ..
            }
        ),
        "{error:?}"
    );
    assert_eq!(events(&s.r), seen);
    assert_eq!(rows(&s), [8, 8, 1]);
}

#[test]
fn a_pre_pool_cache_that_does_not_hold_the_earlier_rows_is_refused() {
    let mut s = setup(1, ReferenceFaultPlan::new(), 1);
    for position in 0..3 {
        ok(step(&mut s, position));
    }
    let fresh = ok(s.r.create_kv_cache(KvCacheGeometry::new(
        1,
        KvCacheRole::KeyAndValuePlanes,
        ROWS,
        1,
        s.width,
        StoredDType::F32,
    )));
    let seen = events(&s.r);
    let error = refusal(step_with(3, (s.window, fresh, Some(s.compressed)), &mut s));
    assert!(
        matches!(
            error,
            KvAttentionError::PositionMismatch {
                token_position: 3,
                committed_rows: 0,
                ..
            }
        ),
        "{error:?}"
    );
    assert_eq!(events(&s.r), seen);
    assert_eq!(rows(&s), [3, 3, 0]);
}

#[test]
fn a_full_pre_pool_cache_is_refused() {
    let mut s = setup(1, ReferenceFaultPlan::new(), 1);
    let short = ok(s.r.create_kv_cache(KvCacheGeometry::new(
        1,
        KvCacheRole::KeyAndValuePlanes,
        2,
        1,
        s.width,
        StoredDType::F32,
    )));
    for position in 0..2 {
        ok(step_with(
            position,
            (s.window, short, Some(s.compressed)),
            &mut s,
        ));
    }
    let seen = events(&s.r);
    let error = refusal(step_with(2, (s.window, short, Some(s.compressed)), &mut s));
    assert!(
        matches!(
            error,
            KvAttentionError::CapacityExhausted { capacity: 2, .. }
        ),
        "{error:?}"
    );
    assert_eq!(events(&s.r), seen);
}

#[test]
fn a_full_compressed_cache_is_refused_when_the_group_completes() {
    let mut s = setup(1, ReferenceFaultPlan::new(), 1);
    for position in 0..2 * RATIO - 1 {
        ok(step(&mut s, position));
    }
    assert_eq!(rows(&s), [15, 15, 1]);
    let seen = events(&s.r);
    let error = refusal(step(&mut s, 2 * RATIO - 1));
    assert!(
        matches!(
            error,
            KvAttentionError::CapacityExhausted { capacity: 1, .. }
        ),
        "{error:?}"
    );
    assert_eq!(events(&s.r), seen);
    assert_eq!(rows(&s), [15, 15, 1]);
}

#[test]
fn a_pre_pool_cache_with_the_wrong_role_or_shape_is_refused() {
    let mut s = setup(1, ReferenceFaultPlan::new(), 1);
    let make = |s: &mut Set, role, width| {
        ok(s.r.create_kv_cache(KvCacheGeometry::new(
            1,
            role,
            ROWS,
            1,
            width,
            StoredDType::F32,
        )))
    };
    let width = s.width;
    let wrong_role = make(&mut s, KvCacheRole::KeyValue, width);
    let wrong_shape = make(&mut s, KvCacheRole::KeyAndValuePlanes, width / 2);
    let seen = events(&s.r);
    let error = refusal(step_with(
        0,
        (s.window, wrong_role, Some(s.compressed)),
        &mut s,
    ));
    assert!(
        matches!(error, KvAttentionError::RoleMismatch { .. }),
        "{error:?}"
    );
    let error = refusal(step_with(
        0,
        (s.window, wrong_shape, Some(s.compressed)),
        &mut s,
    ));
    assert!(
        matches!(error, KvAttentionError::ShapeMismatch { .. }),
        "{error:?}"
    );
    assert_eq!(events(&s.r), seen);
    assert_eq!(rows(&s), [0, 0, 0]);
}

#[test]
fn a_compressor_of_coefficient_two_is_refused_without_backend_events() {
    let head_dim = adapter_fixture::adapter_tiny_compressor_only(SEED)
        .args
        .head_dim as u64;
    let geometry = ok(CompressorGeometry::new(head_dim, 2));
    let mut s = setup_with(1, ReferenceFaultPlan::new(), 1, Some(geometry));
    let seen = events(&s.r);
    let error = refusal(step(&mut s, 0));
    assert!(
        matches!(
            error,
            KvAttentionError::CompressorGeometryUnsupported { coefficient: 2, .. }
        ),
        "{error:?}"
    );
    assert_eq!(events(&s.r), seen);
    assert_eq!(rows(&s), [0, 0, 0]);
}

#[test]
fn a_compressor_of_another_head_dimension_cannot_be_planned() {
    let t = adapter_fixture::adapter_tiny_compressor_only(SEED);
    let index = t.index();
    let (_, _, latent) = fixture::latent_group(&index, &t.args, 1, WeightGroupId::new(1));
    let other = ok(CompressorGeometry::new(t.args.head_dim as u64 / 2, 1));
    let rebuilt = LatentSinkAttentionPlan::new(
        latent.hidden_size(),
        latent.heads(),
        latent.head_dimension(),
        latent.rotary_dimensions(),
        latent.query_rank(),
        latent.output_groups(),
        latent.output_rank(),
        latent.epsilon(),
        latent.window(),
        latent.rope(),
        ok(AttentionCompression::compressed(8, other, None)),
    );
    assert!(rebuilt.is_err());
}
