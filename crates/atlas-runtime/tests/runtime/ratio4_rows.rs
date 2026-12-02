use atlas_testkit::deepseek_adapter_fixture as adapter_fixture;
use atlas_testkit::latent_fixture as fixture;

use std::collections::BTreeMap;

use atlas_backend::NumericalExecutionOperation as Stage;
use atlas_backend::NumericalPrimitive as Primitive;
use atlas_backend_cpu::{ReferenceDeviceMemory, ReferenceFaultPlan, ReferenceOperation};
use atlas_core::{
    ActivationId, DynamicBlockFp8Ue8m0Policy, ExecutionContext, ExecutionTraceId, KvCacheId,
    OutputRounding, QuantizedInputPolicy, StoredDType, TokenId, TokenPosition, WeightGroupId,
};
use atlas_oracle::compressor::{CompressorWeights, compress_rows};
use atlas_oracle::config::NumericsMode;
use atlas_oracle::ops;
use atlas_runtime::{
    ActivationStoreCapacity, CompressorCaches, DeviceStoreCapacity, HostStoreCapacity,
    KvAttentionError, KvCacheGeometry, KvCacheRole, KvCacheStoreCapacity, OperationInput, Runtime,
    RuntimeDeviceCapacity, RuntimeError, SchedulerAction, SchedulerActionOutcome,
};
use fixture::ok;

const SEED: u64 = 0x5eed_adab;
const RATIO: u64 = 4;
const POSITIONS: u64 = 12;
const ROWS: u64 = 16;

type Reference = Runtime<ReferenceDeviceMemory>;

fn qat_policy() -> QuantizedInputPolicy {
    QuantizedInputPolicy::DynamicBlockFp8Ue8m0(ok(DynamicBlockFp8Ue8m0Policy::new(
        128,
        64,
        OutputRounding::Bf16,
    )))
}

fn context(position: u64, token: u64) -> ExecutionContext {
    ExecutionContext::new(
        ExecutionTraceId::new(6340),
        TokenId::new(token),
        TokenPosition::new(position),
    )
}

struct Set {
    t: adapter_fixture::AdapterTiny,
    r: Reference,
    inputs: Vec<ActivationId>,
    window: KvCacheId,
    main: CompressorCaches,
    indexer: CompressorCaches,
    xs: Vec<Vec<f32>>,
}

fn setup(mode: NumericsMode, faults: ReferenceFaultPlan) -> Set {
    let t = adapter_fixture::adapter_tiny(SEED);
    let index = t.index();
    let (tensors, group, latent) = fixture::latent_group(&index, &t.args, 1, WeightGroupId::new(1));
    let mut plan = fixture::attention_model_from(
        (tensors, group, latent),
        fixture::spec_of(&index, "embed.weight", None),
        1,
    );
    if mode == NumericsMode::UpstreamQat {
        plan = plan.with_quantized_input_policy(qat_policy());
    }
    let mut r = ok(Runtime::new(
        plan,
        index,
        HostStoreCapacity::new(1 << 22),
        ok(ok(RuntimeDeviceCapacity::new(
            DeviceStoreCapacity::new(1 << 22),
            ActivationStoreCapacity::new(1 << 20),
        ))
        .with_kv_caches(KvCacheStoreCapacity::new(1 << 20))),
        ReferenceDeviceMemory::with_reported_capacity_and_fault_plan(1 << 24, faults),
    ));
    let mut inputs = Vec::new();
    for position in 0..POSITIONS {
        // A different token per position, so every pre-pool row differs.
        let token = (position * 5 + 3) % 16;
        let mut input = None;
        for action in ok(r.next_actions(
            0,
            Some(OperationInput::Token {
                execution: context(0, token),
            }),
            None,
        )) {
            if let SchedulerActionOutcome::Executed { activation, .. } =
                ok(r.execute_embedding_scheduler_action(action))
            {
                input = Some(activation);
            }
        }
        inputs.push(match input {
            Some(v) => v,
            None => panic!("the embedding produced no activation"),
        });
    }
    for action in ok(r.next_actions(
        1,
        Some(OperationInput::Activation {
            execution: context(0, 0),
            activation: inputs[0],
        }),
        None,
    )) {
        if !matches!(action, SchedulerAction::Execute { .. }) {
            ok(r.execute_attention_scheduler_action(action));
        }
    }
    let xs = inputs
        .iter()
        .map(|id| {
            let a = match r.activation_store().activation(*id) {
                Some(v) => v,
                None => panic!("activation {id:?} is gone"),
            };
            fixture::f32_values(&ok(r.device_memory().read_allocation_bytes(
                a.allocations()[a.span().allocation_index()].allocation(),
                a.span().offset(),
                a.span().length(),
            )))
        })
        .collect();
    let head = t.args.head_dim as u64;
    let index_head = t.args.index_head_dim as u64;
    let mut make = |role, rows, width| {
        ok(r.create_kv_cache(KvCacheGeometry::new(
            1,
            role,
            rows,
            1,
            width,
            StoredDType::F32,
        )))
    };
    let window = make(KvCacheRole::KeyValue, ROWS, head);
    let main = CompressorCaches {
        pre_pool: make(KvCacheRole::KeyAndValuePlanes, ROWS, 2 * head),
        compressed: Some(make(KvCacheRole::KeyValue, ROWS / RATIO, head)),
    };
    let indexer = CompressorCaches {
        pre_pool: make(KvCacheRole::KeyAndValuePlanes, ROWS, 2 * index_head),
        compressed: Some(make(KvCacheRole::KeyValue, ROWS / RATIO, index_head)),
    };
    Set {
        t,
        r,
        inputs,
        window,
        main,
        indexer,
        xs,
    }
}

fn step_with(
    s: &mut Set,
    position: u64,
    (window, main, indexer): (KvCacheId, CompressorCaches, Option<CompressorCaches>),
) -> Result<SchedulerActionOutcome, RuntimeError> {
    let input = s.inputs[position as usize];
    s.r.execute_attention_scheduler_action(SchedulerAction::Execute {
        operation_index: 1,
        input: OperationInput::ActivationWithKvCaches {
            execution: context(position, 0),
            activation: input,
            window,
            main,
            indexer,
        },
    })
}

fn step(s: &mut Set, position: u64) -> Result<SchedulerActionOutcome, RuntimeError> {
    let caches = (s.window, s.main, Some(s.indexer));
    step_with(s, position, caches)
}

fn rows(s: &Set) -> [u64; 5] {
    [
        s.window,
        s.main.pre_pool,
        s.main.compressed.unwrap_or(s.window),
        s.indexer.pre_pool,
        s.indexer.compressed.unwrap_or(s.window),
    ]
    .map(|id| match s.r.kv_cache_store().cache(id) {
        Some(cache) => cache.committed_rows(),
        None => panic!("cache {id:?} is gone"),
    })
}

fn read_rows(s: &Set, id: KvCacheId) -> Vec<f32> {
    let rows = ok(s.r.kv_cache_store().committed_rows_view(id));
    let view = rows.view();
    fixture::f32_values(&ok(s.r.device_memory().read_allocation_bytes(
        view.allocation(),
        view.offset(),
        view.length(),
    )))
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

fn oracle_rows(s: &Set, mode: NumericsMode, indexer: bool, count: usize) -> Vec<Vec<f32>> {
    let args = &s.t.args;
    let (prefix, head_dim) = if indexer {
        ("layers.1.attn.indexer.compressor", args.index_head_dim)
    } else {
        ("layers.1.attn.compressor", args.head_dim)
    };
    let weights = ok(CompressorWeights::load(
        &s.t.oracle,
        args,
        prefix,
        RATIO as usize,
        head_dim,
    ));
    let inv_freqs = ops::rope_inv_freqs(
        args.rope_head_dim,
        args.original_seq_len,
        args.compress_rope_theta,
        args.rope_factor,
        args.beta_fast,
        args.beta_slow,
    );
    ok(compress_rows(
        &weights,
        args,
        &s.xs[..count * RATIO as usize],
        &inv_freqs,
        indexer,
        mode,
    ))
}

fn assert_bits(actual: &[f32], expected: &[Vec<f32>], name: &str) {
    let expected: Vec<f32> = expected.iter().flatten().copied().collect();
    fixture::same_bits(actual, &expected, name);
}

fn assert_matches_oracle(mode: NumericsMode) {
    let mut s = setup(mode, ReferenceFaultPlan::new());
    for position in 0..POSITIONS {
        ok(step(&mut s, position));
        let groups = (position + 1) / RATIO;
        assert_eq!(
            rows(&s),
            [position + 1, position + 1, groups, position + 1, groups],
            "position {position}"
        );
        if (position + 1) % RATIO == 0 {
            let count = groups as usize;
            let main = s.main.compressed.unwrap_or(s.window);
            let index = s.indexer.compressed.unwrap_or(s.window);
            assert_bits(
                &read_rows(&s, main),
                &oracle_rows(&s, mode, false, count),
                &format!("main rows {mode:?} group {groups}"),
            );
            assert_bits(
                &read_rows(&s, index),
                &oracle_rows(&s, mode, true, count),
                &format!("indexer rows {mode:?} group {groups}"),
            );
        }
    }
}

#[test]
fn both_compressed_caches_match_the_oracle_in_f32_mode() {
    assert_matches_oracle(NumericsMode::F32);
}

#[test]
fn both_compressed_caches_match_the_oracle_in_upstream_qat_mode() {
    assert_matches_oracle(NumericsMode::UpstreamQat);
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

fn plan_fault(faults: ReferenceFaultPlan, kind: &str, call: u64) -> ReferenceFaultPlan {
    match kind {
        "ExecuteLinear" => faults.fail_execute_linear_on_call(call),
        "SynchronizeLinear" => faults.fail_synchronize_linear_on_call(call),
        other => {
            use Primitive as P;
            for primitive in [
                P::BlockScaledFp8Linear,
                P::RmsNormalization,
                P::UnweightedRmsNormalization,
                P::TailRotary,
                P::SinkAttention,
                P::CompressorPool,
                P::OverlappedCompressorPool,
                P::HadamardFp4,
                P::DeviceCopy,
                P::Scale,
                P::IndexerScore,
                P::RowGather,
                P::Bf16Rounding,
                P::ActivationQuantization,
                P::KvFakeQuantization,
            ] {
                for phase in [Stage::Execute, Stage::Synchronize] {
                    let name = format!(
                        "{:?}",
                        ReferenceOperation::Numerical {
                            primitive,
                            operation: phase
                        }
                    );
                    if name == other {
                        return faults.fail_numerical_on_call(primitive, phase, call);
                    }
                }
            }
            panic!("unknown backend call kind {other}");
        }
    }
}

fn before_the_second_group(s: &mut Set) {
    for position in 0..2 * RATIO - 1 {
        ok(step(s, position));
    }
}

#[test]
fn a_failure_in_the_step_that_completes_a_group_leaves_all_five_caches_committed() {
    for mode in [NumericsMode::F32, NumericsMode::UpstreamQat] {
        let mut clean = setup(mode, ReferenceFaultPlan::new());
        before_the_second_group(&mut clean);
        let before = counts(&clean.r);
        ok(step(&mut clean, 2 * RATIO - 1));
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
                let mut s = setup(mode, faults);
                before_the_second_group(&mut s);
                let resident = s.r.activation_store().resident_bytes();
                let result = step(&mut s, 2 * RATIO - 1);
                assert!(
                    result.is_err(),
                    "{kind} call {call}: the fault did not fire"
                );
                injected += 1;
                assert_eq!(rows(&s), [7, 7, 1, 7, 1], "{kind} call {call}");
                assert_eq!(
                    s.r.activation_store().resident_bytes(),
                    resident,
                    "{kind} {call}"
                );
                assert_eq!(s.r.activation_store().reserved_bytes(), 0, "{kind} {call}");
                ok(step(&mut s, 2 * RATIO - 1));
                assert_eq!(rows(&s), [8, 8, 2, 8, 2], "{kind} call {call} retry");
            }
        }
        assert!(injected >= 40, "only {injected} faults injected");
        assert!(after.keys().any(|k| k.contains("OverlappedCompressorPool")));
        assert!(after.keys().any(|k| k.contains("HadamardFp4")));
    }
}

#[test]
fn a_completed_group_commits_all_five_caches_together() {
    // A commit failure cannot be injected from here; the store's own tests
    // cover the all-or-nothing rule of `commit_extensions`.
    let mut s = setup(NumericsMode::F32, ReferenceFaultPlan::new());
    for position in 0..RATIO {
        ok(step(&mut s, position));
    }
    assert_eq!(rows(&s), [4, 4, 1, 4, 1]);
}

#[test]
fn a_ratio_4_layer_without_indexer_caches_is_refused_without_backend_events() {
    let mut s = setup(NumericsMode::F32, ReferenceFaultPlan::new());
    let seen = events(&s.r);
    let caches = (s.window, s.main, None);
    let error = refusal(step_with(&mut s, 0, caches));
    assert!(
        matches!(error, KvAttentionError::IndexerCachesRequired { .. }),
        "{error:?}"
    );
    assert_eq!(events(&s.r), seen);
    assert_eq!(rows(&s), [0; 5]);
}

#[test]
fn an_indexer_cache_aliasing_a_main_cache_is_refused_without_backend_events() {
    let mut s = setup(NumericsMode::F32, ReferenceFaultPlan::new());
    let seen = events(&s.r);
    let indexer = CompressorCaches {
        pre_pool: s.indexer.pre_pool,
        compressed: s.main.compressed,
    };
    let caches = (s.window, s.main, Some(indexer));
    let error = refusal(step_with(&mut s, 0, caches));
    assert!(
        matches!(error, KvAttentionError::CachesAliased { .. }),
        "{error:?}"
    );
    assert_eq!(events(&s.r), seen);
}

fn another_cache(s: &mut Set, role: KvCacheRole, rows: u64, width: u64) -> KvCacheId {
    ok(s.r.create_kv_cache(KvCacheGeometry::new(
        1,
        role,
        rows,
        1,
        width,
        StoredDType::F32,
    )))
}

fn assert_indexer_refused(
    s: &mut Set,
    position: u64,
    indexer: CompressorCaches,
    matches: fn(&KvAttentionError) -> bool,
) {
    let seen = events(&s.r);
    let before = rows(s);
    let caches = (s.window, s.main, Some(indexer));
    let error = refusal(step_with(s, position, caches));
    assert!(matches(&error), "{error:?}");
    assert_eq!(events(&s.r), seen);
    assert_eq!(rows(s), before);
}

#[test]
fn an_indexer_pre_pool_cache_of_the_wrong_role_or_width_is_refused() {
    let mut s = setup(NumericsMode::F32, ReferenceFaultPlan::new());
    let index_head = s.t.args.index_head_dim as u64;
    for (role, width, role_error) in [
        (KvCacheRole::KeyValue, 2 * index_head, true),
        (KvCacheRole::KeyAndValuePlanes, index_head, false),
    ] {
        let pre_pool = another_cache(&mut s, role, ROWS, width);
        let indexer = CompressorCaches {
            pre_pool,
            compressed: s.indexer.compressed,
        };
        assert_indexer_refused(
            &mut s,
            0,
            indexer,
            if role_error {
                |e| matches!(e, KvAttentionError::RoleMismatch { .. })
            } else {
                |e| matches!(e, KvAttentionError::ShapeMismatch { .. })
            },
        );
    }
}

#[test]
fn an_indexer_compressed_cache_of_the_wrong_width_is_refused() {
    let mut s = setup(NumericsMode::F32, ReferenceFaultPlan::new());
    let head = s.t.args.head_dim as u64;
    let compressed = another_cache(&mut s, KvCacheRole::KeyValue, ROWS / RATIO, head + 1);
    let indexer = CompressorCaches {
        pre_pool: s.indexer.pre_pool,
        compressed: Some(compressed),
    };
    assert_indexer_refused(&mut s, 0, indexer, |e| {
        matches!(e, KvAttentionError::ShapeMismatch { .. })
    });
}

#[test]
fn an_indexer_pre_pool_cache_that_does_not_hold_the_earlier_rows_is_refused() {
    let mut s = setup(NumericsMode::F32, ReferenceFaultPlan::new());
    for position in 0..2 {
        ok(step(&mut s, position));
    }
    let index_head = s.t.args.index_head_dim as u64;
    let fresh = another_cache(&mut s, KvCacheRole::KeyAndValuePlanes, ROWS, 2 * index_head);
    let indexer = CompressorCaches {
        pre_pool: fresh,
        compressed: s.indexer.compressed,
    };
    assert_indexer_refused(&mut s, 2, indexer, |e| {
        matches!(e, KvAttentionError::PositionMismatch { .. })
    });
}

#[test]
fn an_indexer_compressed_cache_with_the_wrong_row_count_is_refused() {
    let mut s = setup(NumericsMode::F32, ReferenceFaultPlan::new());
    for position in 0..RATIO {
        ok(step(&mut s, position));
    }
    let index_head = s.t.args.index_head_dim as u64;
    let fresh = another_cache(&mut s, KvCacheRole::KeyValue, ROWS / RATIO, index_head);
    let indexer = CompressorCaches {
        pre_pool: s.indexer.pre_pool,
        compressed: Some(fresh),
    };
    assert_indexer_refused(&mut s, RATIO, indexer, |e| {
        matches!(e, KvAttentionError::CompressedRowsMismatch { .. })
    });
}

#[test]
fn a_missing_indexer_compressed_cache_is_refused_when_the_group_completes() {
    let mut s = setup(NumericsMode::F32, ReferenceFaultPlan::new());
    for position in 0..RATIO - 1 {
        ok(step(&mut s, position));
    }
    let indexer = CompressorCaches {
        pre_pool: s.indexer.pre_pool,
        compressed: None,
    };
    assert_indexer_refused(&mut s, RATIO - 1, indexer, |e| {
        matches!(e, KvAttentionError::CompressedCacheRequired { .. })
    });
}

#[test]
fn a_full_indexer_compressed_cache_is_refused_when_the_group_completes() {
    let mut s = setup(NumericsMode::F32, ReferenceFaultPlan::new());
    // A one-row cache that already holds a row is full at the second group.
    let index_head = s.t.args.index_head_dim as u64;
    let one = another_cache(&mut s, KvCacheRole::KeyValue, 1, index_head);
    let indexer = CompressorCaches {
        pre_pool: s.indexer.pre_pool,
        compressed: Some(one),
    };
    for position in 0..2 * RATIO - 1 {
        let caches = (s.window, s.main, Some(indexer));
        ok(step_with(&mut s, position, caches));
    }
    assert_indexer_refused(&mut s, 2 * RATIO - 1, indexer, |e| {
        matches!(e, KvAttentionError::CapacityExhausted { .. })
    });
}
