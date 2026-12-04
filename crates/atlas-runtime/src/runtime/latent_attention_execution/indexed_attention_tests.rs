use super::*;
use crate::{
    ActivationStoreCapacity, CompressorCaches, DeviceStoreCapacity, HostStoreCapacity,
    KvCacheGeometry, KvCacheRole, KvCacheStoreCapacity, RuntimeDeviceCapacity,
};
use atlas_backend::{
    DeviceMemoryBackend, DeviceMemoryOperation, NumericalExecutionOperation as Phase,
    NumericalPrimitive,
};
use atlas_backend_cpu::{ReferenceDeviceMemory, ReferenceFaultPlan, ReferenceOperation};
use atlas_core::{
    DynamicBlockFp8Ue8m0Policy, ExecutionTraceId, OutputRounding, QuantizedInputPolicy,
    StoredDType, TokenId, TokenPosition, WeightGroupId,
};
use atlas_oracle::config::NumericsMode;
use atlas_oracle::sequence::{ForwardSequenceOptions, forward_sequence};
use atlas_oracle::summary::StageValue;
use atlas_testkit::deepseek_adapter_fixture as adapter_fixture;
use std::collections::BTreeMap;

use crate::fixture::{self, ok};

const SEED: u64 = 0x5eed_adab;
pub(super) const RATIO: u64 = 4;
pub(super) const POSITIONS: usize = 24;
const ROWS: u64 = 32;
const TOP_K: usize = 4;

type Reference = Runtime<ReferenceDeviceMemory>;

pub(super) struct Oracle {
    xs: Vec<Vec<f32>>,
    expected: Vec<Vec<f32>>,
    selected: Vec<usize>,
    pub(super) scores: Vec<Vec<f32>>,
    pub(super) indices: Vec<Vec<usize>>,
}

pub(super) struct Set {
    r: Reference,
    inputs: Vec<ActivationId>,
    window: KvCacheId,
    main: CompressorCaches,
    indexer: CompressorCaches,
}

fn context(position: u64) -> ExecutionContext {
    ExecutionContext::new(
        ExecutionTraceId::new(6341),
        TokenId::new(0),
        TokenPosition::new(position),
    )
}

fn tensor(stages: &[atlas_oracle::summary::Stage], name: &str) -> Vec<f32> {
    for stage in stages {
        if let (true, StageValue::Tensor { values, .. }) = (stage.name == name, &stage.value) {
            return values.clone();
        }
    }
    panic!("the oracle recorded no stage {name}");
}

pub(super) fn oracle(mode: NumericsMode) -> Oracle {
    let t = adapter_fixture::adapter_tiny(SEED);
    let tokens: Vec<u32> = (0..POSITIONS as u32).map(|p| (p * 5 + 3) % 16).collect();
    let sequence = ok(forward_sequence(
        &t.oracle,
        &t.args,
        &ForwardSequenceOptions {
            tokens,
            layers: 2,
            numerics: mode,
            pin_routing: BTreeMap::new(),
        },
    ));
    let mut found = Oracle {
        xs: Vec::new(),
        expected: Vec::new(),
        selected: Vec::new(),
        scores: Vec::new(),
        indices: Vec::new(),
    };
    for (position, output) in sequence.positions.iter().enumerate() {
        found.xs.push(tensor(&output.stages, "layer_1_attn_norm"));
        found
            .expected
            .push(tensor(&output.stages, "layer_1_attn_out"));
        let chosen = sequence.selections[position]
            .iter()
            .find(|s| s.layer == 1)
            .map_or_else(Vec::new, |s| s.compressed.clone());
        found.selected.push(chosen.len());
        found.indices.push(chosen);
        found.scores.push(
            output
                .stages
                .iter()
                .find_map(|stage| match (&stage.value, stage.name.as_str()) {
                    (StageValue::Tensor { values, .. }, "layer_1_indexer_scores") => {
                        Some(values.clone())
                    }
                    _ => None,
                })
                .unwrap_or_default(),
        );
    }
    found
}

pub(super) fn setup(mode: NumericsMode, oracle: &Oracle, faults: ReferenceFaultPlan) -> Set {
    let t = adapter_fixture::adapter_tiny(SEED);
    let index = t.index();
    let (tensors, group, latent) = fixture::latent_group(&index, &t.args, 1, WeightGroupId::new(1));
    let mut plan = fixture::attention_model_from(
        (tensors, group, latent),
        fixture::spec_of(&index, "embed.weight", None),
        1,
    );
    if mode == NumericsMode::UpstreamQat {
        plan = plan.with_quantized_input_policy(QuantizedInputPolicy::DynamicBlockFp8Ue8m0(ok(
            DynamicBlockFp8Ue8m0Policy::new(128, 64, OutputRounding::Bf16),
        )));
    }
    let mut r: Reference = ok(Runtime::new(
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
    let width = t.args.dim as u64;
    let mut inputs = Vec::new();
    for x in &oracle.xs {
        let bytes = fixture::f32_bytes(x);
        let pending = ok(r.stage_activation(1, context(0), width, |this, staged| {
            let allocation = match staged.allocation_mut(0) {
                Some(v) => v,
                None => return Err(contract(1)),
            };
            match this
                .device_memory
                .populate_device_allocation_from_host(allocation, 0, &bytes)
            {
                Ok(()) => Ok(()),
                Err(e) => Err(backend(1, NumericalExecutionOperation::Execute, e)),
            }
        }));
        inputs.push(ok(r.publish_attention(1, context(0), pending)));
    }
    ok(r.device_memory.wait());
    for action in ok(r.next_actions(
        1,
        Some(OperationInput::Activation {
            execution: context(0),
            activation: inputs[0],
        }),
        None,
    )) {
        if !matches!(action, SchedulerAction::Execute { .. }) {
            ok(r.execute_attention_scheduler_action(action));
        }
    }
    let (head, index_head) = (t.args.head_dim as u64, t.args.index_head_dim as u64);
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
        r,
        inputs,
        window,
        main,
        indexer,
    }
}

pub(super) fn step(s: &mut Set, position: usize) -> Result<Vec<f32>, RuntimeError> {
    let outcome =
        s.r.execute_attention_scheduler_action(SchedulerAction::Execute {
            operation_index: 1,
            input: OperationInput::ActivationWithKvCaches {
                execution: context(position as u64),
                activation: s.inputs[position],
                window: s.window,
                main: s.main,
                indexer: Some(s.indexer),
            },
        });
    let activation = match outcome {
        Ok(SchedulerActionOutcome::Executed { activation, .. }) => activation,
        Ok(other) => panic!("unexpected outcome {other:?}"),
        Err(e) => return Err(e),
    };
    let a = match s.r.activation_store.activation(activation) {
        Some(v) => v,
        None => panic!("the step output {activation:?} is gone"),
    };
    Ok(fixture::f32_values(&ok(s
        .r
        .device_memory
        .read_allocation_bytes(
            a.allocations()[a.span().allocation_index()].allocation(),
            a.span().offset(),
            a.span().length(),
        ))))
}

fn rows(s: &Set) -> [u64; 5] {
    [
        s.window,
        s.main.pre_pool,
        s.main.compressed.unwrap_or(s.window),
        s.indexer.pre_pool,
        s.indexer.compressed.unwrap_or(s.window),
    ]
    .map(|id| {
        s.r.kv_cache_store
            .cache(id)
            .map_or(u64::MAX, |c| c.committed_rows())
    })
}

fn assert_all_positions_match(mode: NumericsMode) {
    let o = oracle(mode);
    let mut s = setup(mode, &o, ReferenceFaultPlan::new());
    let mut past_top_k = 0;
    for position in 0..POSITIONS {
        let visible = (position + 1) / RATIO as usize;
        assert_eq!(
            o.selected[position],
            visible.min(TOP_K),
            "position {position}"
        );
        past_top_k += usize::from(visible > TOP_K);
        let out = ok(step(&mut s, position));
        fixture::same_bits(
            &out,
            &o.expected[position],
            &format!("{mode:?} attention output at position {position}"),
        );
    }
    assert!(
        past_top_k >= 5,
        "only {past_top_k} positions exceed the top-k"
    );
}

#[test]
fn the_indexed_step_is_bit_exact_with_the_sequence_oracle_in_f32() {
    assert_all_positions_match(NumericsMode::F32);
}

#[test]
fn the_indexed_step_is_bit_exact_with_the_sequence_oracle_under_upstream_qat() {
    assert_all_positions_match(NumericsMode::UpstreamQat);
}

fn count(r: &Reference, name: &str) -> u64 {
    let events = ok(r.device_memory.probe().timeline());
    events
        .iter()
        .filter(|e| format!("{:?}", e.operation()) == name)
        .count() as u64
}

#[test]
fn a_failure_past_the_top_k_leaves_five_caches_committed_and_the_retry_is_exact() {
    const AT: usize = 19;
    let numerical = |primitive, operation| ReferenceOperation::Numerical {
        primitive,
        operation,
    };
    for mode in [NumericsMode::F32, NumericsMode::UpstreamQat] {
        let o = oracle(mode);
        let mut clean = setup(mode, &o, ReferenceFaultPlan::new());
        for position in 0..AT {
            ok(step(&mut clean, position));
        }
        let kinds = [
            NumericalPrimitive::Scale,
            NumericalPrimitive::IndexerScore,
            NumericalPrimitive::RowGather,
            NumericalPrimitive::DeviceCopy,
            NumericalPrimitive::HadamardFp4,
            NumericalPrimitive::TailRotary,
            NumericalPrimitive::Bf16Rounding,
            NumericalPrimitive::SinkAttention,
        ];
        let names: Vec<(NumericalPrimitive, Phase, String)> = kinds
            .iter()
            .map(|p| {
                (
                    *p,
                    Phase::Execute,
                    format!("{:?}", numerical(*p, Phase::Execute)),
                )
            })
            .chain([(
                NumericalPrimitive::Scale,
                Phase::Synchronize,
                format!(
                    "{:?}",
                    ReferenceOperation::Memory(DeviceMemoryOperation::Synchronize)
                ),
            )])
            .collect();
        let before: Vec<u64> = names.iter().map(|(_, _, n)| count(&clean.r, n)).collect();
        ok(step(&mut clean, AT));
        let mut injected = 0;
        for ((primitive, phase, name), before) in names.iter().zip(before) {
            let calls = count(&clean.r, name) - before;
            let wanted: Vec<u64> = if *phase == Phase::Execute {
                vec![1, calls]
            } else {
                (1..=calls).collect()
            };
            for call in wanted {
                if call == 0 || call > calls {
                    continue;
                }
                let faults = if *phase == Phase::Execute {
                    ReferenceFaultPlan::new().fail_numerical_on_call(*primitive, before + call)
                } else {
                    ReferenceFaultPlan::new().fail_wait_on_call(before + call)
                };
                let mut s = setup(mode, &o, faults);
                for position in 0..AT {
                    ok(step(&mut s, position));
                }
                let resident = s.r.activation_store.resident_bytes();
                assert!(step(&mut s, AT).is_err(), "{name} call {call} did not fire");
                injected += 1;
                assert_eq!(rows(&s), [19, 19, 4, 19, 4], "{name} call {call}");
                assert_eq!(s.r.activation_store.resident_bytes(), resident, "{name}");
                assert_eq!(s.r.activation_store.reserved_bytes(), 0, "{name}");
                let out = ok(step(&mut s, AT));
                fixture::same_bits(&out, &o.expected[AT], &format!("{name} retry"));
                assert_eq!(rows(&s), [20, 20, 5, 20, 5]);
            }
        }
        assert!(injected >= 14, "{mode:?}: only {injected} faults injected");
    }
}

fn read_slot(r: &Reference, id: ActivationId) -> Vec<f32> {
    let a = match r.activation_store.activation(id) {
        Some(v) => v,
        None => panic!("activation {id:?} is gone"),
    };
    fixture::f32_values(&ok(r.device_memory.read_allocation_bytes(
        a.allocations()[a.span().allocation_index()].allocation(),
        a.span().offset(),
        a.span().length(),
    )))
}

/// The head weights, read from their slot, against the oracle's own
/// `matvec_dense` and `bf` over the checkpoint's `weights_proj` and the
/// oracle's `layer_1_attn_norm`. The oracle keeps the head weights inside
/// `Indexer::select`, so they are not exposed; the scale expression is the
/// oracle's (indexer.rs) and is the only line restated here.
#[test]
fn the_head_weights_are_bit_exact_with_the_oracle_in_both_modes() {
    let t = adapter_fixture::adapter_tiny(SEED);
    let proj = fixture::floats_of(&t.oracle, "layers.1.attn.indexer.weights_proj.weight");
    let (heads, dim) = (t.args.index_n_heads, t.args.dim);
    let scale = ((t.args.index_head_dim as f64).powf(-0.5) * (heads as f64).powf(-0.5)) as f32;
    for mode in [NumericsMode::F32, NumericsMode::UpstreamQat] {
        let o = oracle(mode);
        let mut s = setup(mode, &o, ReferenceFaultPlan::new());
        for position in [7, 19] {
            let execution = context(position as u64);
            let checked = ok(s.r.validate_latent_attention(
                1,
                OperationInput::ActivationWithKvCaches {
                    execution,
                    activation: s.inputs[position],
                    window: s.window,
                    main: s.main,
                    indexer: Some(s.indexer),
                },
            ));
            let mut slots = [None; SLOTS];
            let mut m = crate::observability::ExecutionMeasurements::default();
            ok(s.r.build_head_weights(1, execution, &checked, &mut slots, &mut m));
            let got = match slots[INDEXER_WEIGHTS_SLOT] {
                Some(id) => read_slot(&s.r, id),
                None => panic!("no head weights in their slot"),
            };
            let mut want = ok(atlas_oracle::ops::matvec_dense(
                &o.xs[position],
                &proj,
                heads,
                dim,
            ));
            for w in &mut want {
                *w = atlas_oracle::ops::bf(mode, atlas_oracle::ops::bf(mode, *w) * scale);
            }
            fixture::same_bits(&got, &want, &format!("{mode:?} head weights at {position}"));
            for slot in [INDEXER_WEIGHTS_SLOT, INDEXER_TEMP_SLOT] {
                ok(s.r.retire_attention(&mut slots, slot));
            }
        }
    }
}
