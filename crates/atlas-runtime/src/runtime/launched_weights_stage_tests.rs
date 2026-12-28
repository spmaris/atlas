//! What the expert stage of the tiny DeepSeek models records as launched, and
//! that Qwen4 stages nothing beside launched work.

use std::collections::BTreeSet;

use atlas_backend::NumericalPrimitive;
use atlas_backend_cpu::{ReferenceDeviceMemory, ReferenceFaultPlan, ReferenceOperation};
use atlas_core::{ExecutionTraceId, TokenId, TokenPosition};
use atlas_models::{ModelAdapter, qwen4::Qwen4Adapter, qwen4::Qwen4Config};
use atlas_oracle::config::NumericsMode;
use atlas_testkit::deepseek_adapter_fixture::{AdapterTiny, adapter_tiny};
use atlas_testkit::deepseek_v41_engine_fixture::{EngineTiny, exact_config};
use atlas_testkit::ok;
use atlas_testkit::qwen4_fixture::{tiny_config_json, write_qwen4_checkpoint};

use super::*;
use crate::GenerationRequest;

const DEFERRED: StageSynchronization = StageSynchronization::Deferred {
    experts: true,
    rest: true,
};

enum Tiny {
    V4(Box<AdapterTiny>),
    V41(EngineTiny),
}

impl Tiny {
    fn both() -> [Self; 2] {
        [
            Self::V4(Box::new(adapter_tiny(0x5eed_adab))),
            Self::V41(EngineTiny::new(exact_config())),
        ]
    }

    fn open(&self, faults: ReferenceFaultPlan) -> Runtime<ReferenceDeviceMemory> {
        let (plan, index) = match self {
            Self::V4(tiny) => {
                let index = tiny.index();
                (tiny.plan(&index), index)
            }
            Self::V41(tiny) => (tiny.plan(NumericsMode::UpstreamQat), tiny.index()),
        };
        let capacity = ok(ok(RuntimeDeviceCapacity::new(
            DeviceStoreCapacity::new(1 << 26),
            ActivationStoreCapacity::new(1 << 22),
        ))
        .with_kv_caches(KvCacheStoreCapacity::new(1 << 22)));
        let runtime = ok(Runtime::new(
            plan,
            index,
            HostStoreCapacity::new(1 << 26),
            capacity,
            ReferenceDeviceMemory::with_reported_capacity_and_fault_plan(1 << 28, faults),
        ));
        let runtime = match self {
            Self::V4(_) => runtime,
            Self::V41(tiny) => ok(runtime.with_token_classes(tiny.token_classes())),
        };
        runtime.with_stage_synchronization(DEFERRED)
    }
}

/// One token; the error of its failed step, if any.
fn one_token(runtime: &mut Runtime<ReferenceDeviceMemory>) -> Option<RuntimeError> {
    let request = GenerationRequest::new(
        ExecutionTraceId::new(1),
        TokenId::new(3),
        TokenPosition::new(0),
        1,
    );
    match runtime.generate(request) {
        Ok(_) => None,
        Err(RuntimeError::Generation(error)) => match *error {
            crate::GenerationError::StepFailed { primary, .. } => Some(*primary),
            other => panic!("unexpected {other:?}"),
        },
        Err(other) => panic!("unexpected {other:?}"),
    }
}

fn routed_candidates(runtime: &Runtime<ReferenceDeviceMemory>) -> BTreeSet<WeightGroupId> {
    runtime
        .plan
        .operations()
        .iter()
        .filter_map(|operation| operation.routed_weight_groups())
        .flat_map(|routed| routed.candidates())
        .collect()
}

fn resident_experts(runtime: &Runtime<ReferenceDeviceMemory>) -> BTreeSet<WeightGroupId> {
    routed_candidates(runtime)
        .into_iter()
        .filter(|group| runtime.device_store().group(*group).is_some())
        .collect()
}

fn launched(runtime: &Runtime<ReferenceDeviceMemory>) -> BTreeSet<WeightGroupId> {
    runtime
        .stage_sync
        .launched
        .groups()
        .iter()
        .copied()
        .collect()
}

fn timeline(runtime: &Runtime<ReferenceDeviceMemory>) -> Vec<ReferenceOperation> {
    ok(runtime.device_memory().probe().timeline())
        .iter()
        .map(|event| event.operation())
        .collect()
}

fn is_wait(operation: &ReferenceOperation) -> bool {
    *operation == ReferenceOperation::Memory(atlas_backend::DeviceMemoryOperation::Synchronize)
}

#[test]
fn a_failed_stage_barrier_leaves_the_launched_experts_recorded() {
    for tiny in Tiny::both() {
        let mut clean = tiny.open(ReferenceFaultPlan::new());
        assert!(one_token(&mut clean).is_none());
        let waits = timeline(&clean).iter().filter(|op| is_wait(op)).count() as u64;
        let mut found = None;
        for call in 1..=waits {
            let mut runtime = tiny.open(ReferenceFaultPlan::new().fail_wait_on_call(call));
            let failure = one_token(&mut runtime);
            if matches!(failure, Some(RuntimeError::DeferredSynchronize(_)))
                && !launched(&runtime).is_empty()
            {
                found = Some((call, runtime));
                break;
            }
        }
        let Some((call, runtime)) = found else {
            panic!("no stage barrier failed");
        };
        // The first stage: only its experts have been staged yet.
        let experts = resident_experts(&runtime);
        assert!(!experts.is_empty());
        let recorded = launched(&runtime);
        let candidates = routed_candidates(&runtime);
        assert_eq!(
            recorded
                .intersection(&candidates)
                .copied()
                .collect::<BTreeSet<_>>(),
            experts
        );
        // Beside them only the shared expert, a required group of the stage.
        let required: BTreeSet<WeightGroupId> = runtime
            .plan
            .operations()
            .iter()
            .find(|operation| operation.routed_weight_groups().is_some())
            .map(|operation| operation.required_weight_groups().collect())
            .unwrap_or_default();
        let others: Vec<_> = recorded.difference(&candidates).collect();
        assert_eq!(others.len(), 1, "{others:?}");
        assert!(required.contains(others[0]));

        // The wait after that barrier: the stage that passed it is forgotten.
        let mut runtime = tiny.open(ReferenceFaultPlan::new().fail_wait_on_call(call + 1));
        assert!(one_token(&mut runtime).is_some());
        assert!(!resident_experts(&runtime).is_empty());
        assert!(launched(&runtime).is_empty());
    }
}

/// The waits of a clean token before the `call`th launch of `primitive`, if
/// the token launches it that often.
fn waits_before(
    timeline: &[ReferenceOperation],
    primitive: NumericalPrimitive,
    call: u64,
) -> Option<u64> {
    let (mut waits, mut launches) = (0, 0);
    for operation in timeline {
        if is_wait(operation) {
            waits += 1;
        }
        let launch = ReferenceOperation::Numerical {
            primitive,
            operation: atlas_backend::NumericalExecutionOperation::Execute,
        };
        if *operation == launch {
            launches += 1;
            if launches == call {
                return Some(waits);
            }
        }
    }
    None
}

#[test]
fn a_group_is_recorded_before_the_first_launch_that_reads_it() {
    for tiny in Tiny::both() {
        let mut clean = tiny.open(ReferenceFaultPlan::new());
        assert!(one_token(&mut clean).is_none());
        let clean = timeline(&clean);
        let mut checked = 0;
        for primitive in [
            NumericalPrimitive::BlockScaledFp8Linear,
            NumericalPrimitive::PackedF4,
        ] {
            for call in 1.. {
                let Some(waits) = waits_before(&clean, primitive, call) else {
                    break;
                };
                // The barrier that would follow the failure fails too, so that
                // nothing clears what was recorded.
                let faults = ReferenceFaultPlan::new()
                    .fail_numerical_on_call(primitive, call)
                    .fail_wait_on_call(waits + 1);
                let mut runtime = tiny.open(faults);
                // The first expert launch that fails with a routed expert of
                // its own operation on the device reads that expert. The
                // shared one may run before any routed expert is there.
                let Some(RuntimeError::ExpertBackend { operation, .. }) = one_token(&mut runtime)
                else {
                    continue;
                };
                let own: BTreeSet<WeightGroupId> = runtime
                    .plan
                    .operations()
                    .get(operation)
                    .and_then(|operation| operation.routed_weight_groups())
                    .map(|routed| routed.candidates().collect())
                    .unwrap_or_default();
                let experts: BTreeSet<WeightGroupId> = resident_experts(&runtime)
                    .intersection(&own)
                    .copied()
                    .collect();
                if experts.is_empty() {
                    continue;
                }
                assert!(
                    launched(&runtime).intersection(&experts).next().is_some(),
                    "{primitive:?} launch {call}"
                );
                checked += 1;
                break;
            }
        }
        assert!(checked > 0, "no expert projection failed");
    }
}

#[test]
fn qwen4_with_paged_experts_stages_nothing_beside_launched_work() {
    let directory = ok(tempfile::tempdir());
    ok(write_qwen4_checkpoint(
        directory.path(),
        &tiny_config_json(),
    ));
    let open = |device: u64| {
        let config: Qwen4Config = ok(serde_json::from_slice(&ok(std::fs::read(
            directory.path().join("config.json"),
        ))));
        let checkpoint = ok(CheckpointIndex::open(
            atlas_checkpoint::CheckpointSource::Manifest(
                directory.path().join("model.safetensors.index.json"),
            ),
        ));
        let plan = ok(Qwen4Adapter.build_plan(&config, &checkpoint));
        let capacity = ok(ok(RuntimeDeviceCapacity::new(
            DeviceStoreCapacity::new(device),
            ActivationStoreCapacity::new(0),
        ))
        .with_kv_caches(KvCacheStoreCapacity::new(1 << 22)));
        ok(Runtime::new(
            plan,
            checkpoint,
            HostStoreCapacity::new(1 << 24),
            capacity,
            ReferenceDeviceMemory::with_reported_capacity(1 << 28),
        ))
        .with_weight_eviction(WeightEvictionPolicy::DecayedFrequency)
        .with_stage_synchronization(DEFERRED)
    };
    let request = || {
        let prompt = [3, 7, 1, 12].map(TokenId::new).to_vec();
        GenerationRequest::from_prompt(ExecutionTraceId::new(0), prompt, 4)
    };
    let mut roomy = open(1 << 24);
    ok(roomy.generate(request()));
    let mut tight = open(roomy.device_store().resident_bytes() * 9 / 10);
    let outcome = ok(tight.generate(request()));
    let evictions: u64 = outcome
        .steps()
        .iter()
        .map(|step| step.summary().device_evictions)
        .sum();
    assert!(evictions > 0, "the small store never evicted");
    assert_eq!(tight.stage_sync.idle_groups, 0);
    assert!(tight.stage_sync.launched.groups().is_empty());
}
