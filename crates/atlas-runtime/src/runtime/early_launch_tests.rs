//! Steps of the tiny DeepSeek models that launch the resident experts before
//! the missing ones are copied: the same bits, the order of the device work,
//! protection, room, and what a failure leaves behind.

use std::collections::BTreeSet;
use std::mem::{Discriminant, discriminant};

use atlas_backend::{DeviceMemoryOperation, ModelBackend, NumericalExecutionOperation};
use atlas_backend_cpu::{ReferenceDeviceMemory, ReferenceFaultPlan, ReferenceOperation};
use atlas_core::{ExecutionContext, ExecutionTraceId, TokenId, TokenPosition, WeightGroupId};
use atlas_oracle::config::NumericsMode;
use atlas_testkit::deepseek_adapter_fixture::{AdapterTiny, adapter_tiny};
use atlas_testkit::deepseek_v41_engine_fixture::{EngineTiny, exact_config};
use atlas_testkit::ok;

use super::expert_execution::early_launch_bytes;
use super::weight_eviction::Tier;
use super::*;
use crate::{GenerationRequest, TokenExecution};

pub(super) const EARLY: StageSynchronization = StageSynchronization::Deferred {
    experts: true,
    rest: true,
};
/// The same token window with every selection resolved before the first launch.
const IN_ORDER: StageSynchronization = StageSynchronization::Deferred {
    experts: false,
    rest: true,
};
const AMPLE: u64 = 1 << 26;

pub(super) enum Tiny {
    V4(Box<AdapterTiny>),
    V41(EngineTiny),
}

#[derive(Clone, Copy)]
pub(super) struct Sizes {
    pub(super) host: u64,
    pub(super) device: u64,
    pub(super) activations: u64,
}

pub(super) const ROOMY: Sizes = Sizes {
    host: AMPLE,
    device: AMPLE,
    activations: 1 << 22,
};

impl Tiny {
    pub(super) fn both() -> [Self; 2] {
        [
            Self::V4(Box::new(adapter_tiny(0x5eed_adab))),
            Self::V41(EngineTiny::new(exact_config())),
        ]
    }

    pub(super) fn open<B: ModelBackend>(
        &self,
        policy: StageSynchronization,
        sizes: Sizes,
        memory: B,
    ) -> Runtime<B> {
        let (plan, index) = match self {
            Self::V4(tiny) => {
                let index = tiny.index();
                (tiny.plan(&index), index)
            }
            Self::V41(tiny) => (tiny.plan(NumericsMode::UpstreamQat), tiny.index()),
        };
        let capacity = ok(ok(RuntimeDeviceCapacity::new(
            DeviceStoreCapacity::new(sizes.device),
            ActivationStoreCapacity::new(sizes.activations),
        ))
        .with_kv_caches(KvCacheStoreCapacity::new(1 << 22)));
        let runtime = ok(Runtime::new(
            plan,
            index,
            HostStoreCapacity::new(sizes.host),
            capacity,
            memory,
        ));
        let runtime = match self {
            Self::V4(_) => runtime,
            Self::V41(tiny) => ok(runtime.with_token_classes(tiny.token_classes())),
        };
        runtime
            .with_weight_eviction(WeightEvictionPolicy::DecayedFrequency)
            .with_stage_synchronization(policy)
    }

    fn cpu(
        &self,
        policy: StageSynchronization,
        sizes: Sizes,
        faults: ReferenceFaultPlan,
    ) -> Runtime<ReferenceDeviceMemory> {
        let memory = ReferenceDeviceMemory::with_reported_capacity_and_fault_plan(1 << 28, faults);
        self.open(policy, sizes, memory)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum At {
    Vram,
    Ram,
    Drive,
}

/// The first routed step of a runtime, ready to run on one input row.
struct Step {
    runtime: Runtime<ReferenceDeviceMemory>,
    router: usize,
    routed: usize,
    input: ActivationId,
    width: u64,
    /// The selections by rank.
    selected: Vec<WeightGroupId>,
    shared: Option<WeightGroupId>,
}

fn context() -> ExecutionContext {
    ExecutionContext::new(
        ExecutionTraceId::new(1),
        TokenId::new(3),
        TokenPosition::new(0),
    )
}

fn routed_pair<B: ModelBackend>(runtime: &Runtime<B>) -> (usize, usize) {
    let operations = runtime.plan.operations();
    let Some(routed) = operations
        .iter()
        .position(|operation| operation.routed_weight_groups().is_some())
    else {
        panic!("no routed operation");
    };
    let Some(OperationKind::SparseExperts { layer }) = operations.get(routed).map(|o| o.kind())
    else {
        panic!("not an expert operation");
    };
    let router = operations.iter().position(
        |o| matches!(o.kind(), OperationKind::Routing { layer: other } if other == layer),
    );
    let Some(router) = router else {
        panic!("no router");
    };
    (router, routed)
}

fn width_of<B: ModelBackend>(runtime: &Runtime<B>, routed: usize) -> u64 {
    let Some(plan) = runtime
        .plan
        .operations()
        .get(routed)
        .and_then(|operation| operation.expert_execution())
    else {
        panic!("no expert plan");
    };
    plan.hidden_size()
}

fn put_row(runtime: &mut Runtime<ReferenceDeviceMemory>, width: u64) -> ActivationId {
    let bytes: Vec<u8> = (0..width)
        .flat_map(|index| ((((index * 37) % 17) as f32 - 8.0) / 8.0).to_le_bytes())
        .collect();
    let length = width * 4;
    let id = ok(runtime.activation_store.reserve(length));
    let mut allocation = ok(runtime.device_memory.allocate_device_bytes(length));
    ok(runtime
        .device_memory
        .populate_device_allocation_from_host(&mut allocation, 0, &bytes));
    let mut staged = StagedDeviceActivation::new(
        id,
        StoredDType::F32,
        vec![1, width],
        length,
        runtime.device_memory.device().id(),
        DeviceActivationSpan::new(0, 0, length),
    );
    staged.push_allocation(allocation, length);
    ok(runtime.activation_store.commit(id, staged));
    id
}

impl Step {
    /// Every selection resident, as one preparation of this input leaves it.
    fn new(
        tiny: &Tiny,
        policy: StageSynchronization,
        sizes: Sizes,
        faults: ReferenceFaultPlan,
    ) -> Self {
        let mut runtime = tiny.cpu(policy, sizes, faults);
        let (router, routed) = routed_pair(&runtime);
        let width = width_of(&runtime, routed);
        let input = put_row(&mut runtime, width);
        let mut token = TokenExecution::new(context());
        let decision = ok(token.route_and_prepare(&mut runtime, router, routed, input));
        let shared = runtime
            .plan
            .operations()
            .get(routed)
            .and_then(|operation| operation.expert_execution())
            .and_then(|plan| plan.shared_group());
        Self {
            runtime,
            router,
            routed,
            input,
            width,
            selected: decision.selected_groups().collect(),
            shared,
        }
    }

    fn arrange(&mut self, places: &[At]) {
        for (group, place) in self.selected.clone().into_iter().zip(places) {
            if *place == At::Vram {
                continue;
            }
            ok(self.runtime.evict_device_group(group));
            if *place == At::Drive {
                ok(self.runtime.evict_host_group(group));
            }
        }
    }

    /// The bytes of the expert row, or the error of the step, inside a token
    /// window that is closed afterwards.
    fn run(&mut self) -> Result<Vec<u8>, RuntimeError> {
        let result = self.launch();
        let output = match result {
            Ok(activation) => {
                ok(self.runtime.flush_into_token(self.routed));
                let bytes = self.read(activation);
                ok(self.runtime.evict_activation(activation));
                Ok(bytes)
            }
            Err(error) => Err(error),
        };
        self.close();
        output
    }

    fn launch(&mut self) -> Result<ActivationId, RuntimeError> {
        self.runtime.open_token_deferral();
        let mut token = TokenExecution::new(context());
        let result =
            token.route_and_execute(&mut self.runtime, self.router, self.routed, self.input);
        let _ = token.finish();
        match result {
            Ok((_, SchedulerActionOutcome::Executed { activation, .. })) => Ok(activation),
            Ok((_, other)) => panic!("unexpected {other:?}"),
            Err(error) => Err(error),
        }
    }

    fn close(&mut self) {
        let _ = self.runtime.flush_into_token(self.routed);
        let _ = self.runtime.close_token_deferral();
    }

    fn read(&self, activation: ActivationId) -> Vec<u8> {
        let Some(stored) = self.runtime.activation_store.activation(activation) else {
            panic!("no activation");
        };
        let allocation = stored.allocations()[0].allocation();
        ok(self
            .runtime
            .device_memory
            .read_allocation_bytes(allocation, 0, stored.byte_len()))
    }

    fn resident(&self, group: WeightGroupId) -> bool {
        self.runtime.device_store().group(group).is_some()
    }

    fn timeline(&self) -> Vec<ReferenceOperation> {
        ok(self.runtime.device_memory().probe().timeline())
            .iter()
            .map(|event| event.operation())
            .collect()
    }
}

/// Every way to place `count` groups.
fn placements(count: usize) -> Vec<Vec<At>> {
    let mut all = vec![Vec::new()];
    for _ in 0..count {
        all = all
            .iter()
            .flat_map(|head| {
                [At::Vram, At::Ram, At::Drive].map(|next| {
                    let mut one = head.clone();
                    one.push(next);
                    one
                })
            })
            .collect();
    }
    all
}

fn run_placed(tiny: &Tiny, policy: StageSynchronization, places: &[At]) -> (Vec<u8>, Step) {
    let mut step = Step::new(tiny, policy, ROOMY, ReferenceFaultPlan::new());
    step.arrange(places);
    let bytes = ok(step.run());
    (bytes, step)
}

#[test]
fn every_placement_of_the_selections_gives_the_same_bits() {
    for tiny in Tiny::both() {
        let probe = Step::new(&tiny, EARLY, ROOMY, ReferenceFaultPlan::new());
        let count = probe.selected.len();
        let shared = probe.shared.is_some();
        assert!(count >= 2);
        let held = run_placed(
            &tiny,
            StageSynchronization::PerStage,
            &vec![At::Vram; count],
        )
        .0;
        for places in placements(count) {
            let (today, per_stage) = run_placed(&tiny, StageSynchronization::PerStage, &places);
            let (in_order, waiting) = run_placed(&tiny, IN_ORDER, &places);
            let (early, step) = run_placed(&tiny, EARLY, &places);
            assert_eq!(today, held, "{places:?}");
            assert_eq!(in_order, held, "{places:?}");
            assert_eq!(early, held, "{places:?}");
            assert!(per_stage.runtime.stage_sync.early_stages.is_empty());
            assert!(waiting.runtime.stage_sync.early_stages.is_empty());
            let resident = places.iter().filter(|place| **place == At::Vram).count();
            let gains = resident < count && (resident > 0 || shared);
            let terms = count + usize::from(shared);
            // Added by candidate ordinal, the shared expert last.
            let expected: Vec<Vec<usize>> = if gains {
                vec![(0..terms).collect()]
            } else {
                Vec::new()
            };
            assert_eq!(step.runtime.stage_sync.early_stages, expected, "{places:?}");
        }
    }
}

/// The bytes of the groups no routing chooses between, and of the largest
/// expert, on the device.
fn device_bytes(runtime: &Runtime<ReferenceDeviceMemory>) -> (u64, u64) {
    let routed: BTreeSet<WeightGroupId> = runtime
        .plan
        .operations()
        .iter()
        .filter_map(|operation| operation.routed_weight_groups())
        .flat_map(|routed| routed.candidates())
        .collect();
    let (mut others, mut expert) = (0, 0);
    for group in runtime.plan.weight_groups() {
        let Some(stored) = runtime.weights.device_store.group(group.id()) else {
            continue;
        };
        if routed.contains(&group.id()) {
            expert = expert.max(stored.allocation_bytes());
        } else {
            others += stored.allocation_bytes();
        }
    }
    (others, expert)
}

struct Generated {
    steps: Steps,
    early: usize,
    /// Device hits, host hits, storage hits and device evictions.
    hits: [u64; 4],
}

fn generate_long(
    tiny: &Tiny,
    policy: StageSynchronization,
    sizes: Sizes,
    lanes: usize,
) -> Generated {
    let mut runtime = tiny
        .cpu(policy, sizes, ReferenceFaultPlan::new())
        .with_prompt_lanes(lanes);
    let prompt = [3, 7, 1, 12, 9, 14, 2, 5]
        .iter()
        .cycle()
        .take(24)
        .map(|&token| TokenId::new(token))
        .collect();
    let request = GenerationRequest::from_prompt(ExecutionTraceId::new(9), prompt, 8)
        .with_logits_digests(true);
    let outcome = ok(runtime.generate(request));
    let mut hits = [0; 4];
    for step in outcome.steps() {
        let summary = step.summary();
        hits[0] += summary.vram_hits;
        hits[1] += summary.ram_hits;
        hits[2] += summary.storage_hits;
        hits[3] += summary.device_evictions;
    }
    Generated {
        steps: outcome
            .steps()
            .iter()
            .map(|step| (step.selected_token(), step.logits_digest()))
            .collect(),
        early: runtime.stage_sync.early_stages.len(),
        hits,
    }
}

#[test]
fn generation_with_room_for_one_layers_experts_changes_nothing() {
    for tiny in Tiny::both() {
        let count = Step::new(&tiny, EARLY, ROOMY, ReferenceFaultPlan::new())
            .selected
            .len() as u64;
        let mut ample = tiny.cpu(EARLY, ROOMY, ReferenceFaultPlan::new());
        generate(&mut ample);
        let (others, expert) = device_bytes(&ample);
        // Besides a few experts the host keeps what host reads need and loads
        // one required group at a time.
        let routed: BTreeSet<WeightGroupId> = ample
            .plan
            .operations()
            .iter()
            .filter_map(|operation| operation.routed_weight_groups())
            .flat_map(|routed| routed.candidates())
            .collect();
        let kept: u64 = ample
            .weights
            .host_store
            .groups()
            .filter(|group| !routed.contains(&group.group_id()))
            .map(|group| group.byte_len())
            .sum();
        let largest = ample
            .plan
            .weight_groups()
            .filter_map(|group| ample.weights.device_store.group(group.id()))
            .map(|group| group.allocation_bytes())
            .max()
            .unwrap_or(0);
        let small = Sizes {
            host: kept + largest + (count + 1) * expert,
            device: others + count * expert,
            ..ROOMY
        };
        for lanes in [1, 3, 64] {
            let held = generate_long(&tiny, StageSynchronization::PerStage, ROOMY, lanes);
            let today = generate_long(&tiny, StageSynchronization::PerStage, small, lanes);
            let early = generate_long(&tiny, EARLY, small, lanes);
            assert_eq!(today.steps, held.steps, "{lanes}");
            assert_eq!(early.steps, held.steps, "{lanes}");
            assert_eq!(today.early, 0);
            assert!(early.early > 0, "{lanes}: the new path never ran");
            assert!(early.hits.iter().all(|&one| one > 0), "{:?}", early.hits);
        }
    }
}

/// Launches, uploads and waits, each run of equal ones counted.
fn shape(operations: &[ReferenceOperation]) -> Vec<(char, usize)> {
    let mut shape: Vec<(char, usize)> = Vec::new();
    for operation in operations {
        let kind = match operation {
            ReferenceOperation::Numerical {
                operation: NumericalExecutionOperation::Execute,
                ..
            }
            | ReferenceOperation::ExecuteLinear => 'L',
            ReferenceOperation::Memory(DeviceMemoryOperation::PopulateFromHost) => 'P',
            ReferenceOperation::Memory(DeviceMemoryOperation::Synchronize) => 'S',
            _ => continue,
        };
        match shape.last_mut() {
            Some((last, count)) if *last == kind => *count += 1,
            _ => shape.push((kind, 1)),
        }
    }
    shape
}

/// What the step did after its router's scores had been read back.
fn expert_shape(step: &mut Step) -> Vec<(char, usize)> {
    let before = step.timeline().len();
    ok(step.launch());
    let events = step.timeline().split_off(before);
    step.close();
    let Some(readback) = events
        .iter()
        .rposition(|one| matches!(one, ReferenceOperation::RouterReadback(_)))
    else {
        panic!("no readback");
    };
    let mut shape = shape(&events[readback + 1..]);
    if shape.first().is_some_and(|(kind, _)| *kind == 'S') {
        shape.remove(0);
    }
    shape
}

fn launches(shape: &[(char, usize)]) -> usize {
    shape
        .iter()
        .filter(|(kind, _)| *kind == 'L')
        .map(|(_, count)| count)
        .sum()
}

#[test]
fn resident_experts_launch_before_the_first_upload_and_the_stage_waits_once() {
    for tiny in Tiny::both() {
        for missing in [At::Ram, At::Drive] {
            let mut today = Step::new(
                &tiny,
                StageSynchronization::PerStage,
                ROOMY,
                ReferenceFaultPlan::new(),
            );
            let count = today.selected.len();
            let mut places = vec![missing; count];
            places[1] = At::Vram;
            today.arrange(&places);
            let expected_launches = launches(&expert_shape(&mut today));

            let mut step = Step::new(&tiny, EARLY, ROOMY, ReferenceFaultPlan::new());
            step.arrange(&places);
            let shape = expert_shape(&mut step);
            let shared = usize::from(step.shared.is_some());
            let (resident, absent) = (1 + shared, count - 1);
            let mut kinds = String::from("L");
            for _ in 0..absent {
                kinds.push_str("PSL");
            }
            kinds.push('S');
            let found: String = shape.iter().map(|(kind, _)| *kind).collect();
            assert_eq!(found, kinds, "{shape:?}");
            assert_eq!(launches(&shape), expected_launches);
            let each = shape[0].1 / resident;
            assert_eq!(shape[0].1, each * resident, "{shape:?}");
            for group in 0..absent - 1 {
                assert_eq!(shape[3 + 3 * group].1, each, "{shape:?}");
            }
            // The last group's launches run into the additions and the scale.
            assert!(shape[3 * absent].1 >= each + resident + absent, "{shape:?}");
        }
    }
}

/// What the unprotected routed host copies would free, on top of the free
/// space: all of them once no group is protected any more.
fn assert_nothing_protected(runtime: &Runtime<ReferenceDeviceMemory>) {
    let routed: BTreeSet<WeightGroupId> = runtime
        .plan
        .operations()
        .iter()
        .filter_map(|operation| operation.routed_weight_groups())
        .flat_map(|routed| routed.candidates())
        .collect();
    let held: u64 = runtime
        .weights
        .host_store
        .groups()
        .filter(|group| routed.contains(&group.group_id()))
        .map(|group| group.byte_len())
        .sum();
    assert!(held > 0);
    assert_eq!(
        runtime.weights.host_admission_bound(u64::MAX),
        runtime.weights.host_store.available_bytes() + held
    );
}

#[test]
fn an_early_launched_expert_is_not_evicted_for_a_late_one() {
    for tiny in Tiny::both() {
        let probe = Step::new(&tiny, EARLY, ROOMY, ReferenceFaultPlan::new());
        // The router, the shared expert and the selections, exactly.
        let exact = probe.runtime.device_store().resident_bytes();
        let count = probe.selected.len();
        let sizes = Sizes {
            device: exact,
            ..ROOMY
        };
        let mut step = Step::new(&tiny, EARLY, sizes, ReferenceFaultPlan::new());
        let early = step.selected[0];
        let mut places = vec![At::Ram; count];
        places[0] = At::Vram;
        step.arrange(&places);
        let others: Vec<WeightGroupId> = step
            .runtime
            .plan
            .operations()
            .get(step.routed)
            .and_then(|operation| operation.routed_weight_groups())
            .map(|routed| routed.candidates().collect::<Vec<_>>())
            .unwrap_or_default()
            .into_iter()
            .filter(|group| !step.selected.contains(group))
            .take(count - 1)
            .collect();
        assert_eq!(others.len(), count - 1);
        for &group in &others {
            for tier in [Tier::Host, Tier::Device] {
                let mut measured = crate::PreparationMeasurements::default();
                ok(step.runtime.ensure_weight_group(
                    tier,
                    group,
                    step.routed,
                    context(),
                    &mut measured,
                ));
            }
        }
        // Used more often than the selections, so the resident selection would
        // be the first victim if it were not protected.
        for _ in 0..8 {
            step.runtime
                .weights
                .protect_weight_groups(others.iter().copied());
        }
        step.runtime.weights.clear_weight_protection();
        ok(step.run());
        assert_eq!(step.runtime.stage_sync.early_stages.len(), 1);
        assert!(step.resident(early), "the early expert was evicted");
        assert!(others.iter().all(|&group| !step.resident(group)));
        assert_nothing_protected(&step.runtime);
    }
}

#[test]
fn too_little_room_for_the_kept_rows_takes_todays_order() {
    for tiny in Tiny::both() {
        let probe = Step::new(&tiny, EARLY, ROOMY, ReferenceFaultPlan::new());
        let count = probe.selected.len();
        let row = probe.width * 4;
        let intermediate = probe
            .runtime
            .plan
            .operations()
            .get(probe.routed)
            .and_then(|operation| operation.expert_execution())
            .map_or(0, |plan| plan.intermediate_size());
        let bound = early_launch_bytes(count as u64, probe.width, intermediate).unwrap_or(0);
        assert!(bound > 0);
        let mut places = vec![At::Ram; count];
        places[0] = At::Vram;
        let outcome = |policy: StageSynchronization, activations: u64| {
            let sizes = Sizes {
                activations,
                ..ROOMY
            };
            let mut step = Step::new(&tiny, EARLY, sizes, ReferenceFaultPlan::new());
            step.runtime = step.runtime.with_stage_synchronization(policy);
            step.arrange(&places);
            let result = step.run();
            (result, step.runtime.stage_sync.early_stages.len())
        };
        let (mut todays, mut refused_early) = (0, 0);
        // The router needs some room of its own to prepare at all.
        let smallest = (1..)
            .map(|rows| rows * row)
            .find(|&activations| {
                let mut runtime = tiny.cpu(
                    EARLY,
                    Sizes {
                        activations,
                        ..ROOMY
                    },
                    ReferenceFaultPlan::new(),
                );
                let (router, routed) = routed_pair(&runtime);
                let width = width_of(&runtime, routed);
                let input = put_row(&mut runtime, width);
                TokenExecution::new(context())
                    .route_and_prepare(&mut runtime, router, routed, input)
                    .is_ok()
            })
            .unwrap_or(row);
        for activations in (smallest..=bound + 3 * row).step_by(row as usize) {
            let (expected, none) = outcome(IN_ORDER, activations);
            assert_eq!(none, 0);
            let (actual, early) = outcome(EARLY, activations);
            // The input row takes its part of the store.
            assert_eq!(early == 1, activations - row >= bound, "{activations}");
            match expected {
                Ok(expected) => {
                    todays += 1;
                    refused_early += usize::from(early == 0);
                    assert_eq!(ok(actual), expected, "{activations}");
                }
                Err(expected) => {
                    let Err(actual) = actual else {
                        continue;
                    };
                    assert_eq!(discriminant(&actual), discriminant(&expected));
                }
            }
        }
        assert!(todays > 0 && refused_early > 0);
    }
}

#[test]
fn the_room_a_step_needs_is_checked() {
    // 7 kept rows of 4096, then 5 h + 4 n + 2 max(h, n).
    assert_eq!(early_launch_bytes(6, 4096, 2048), Some(262_144));
    assert_eq!(early_launch_bytes(2, 8, 16), Some(4 * (24 + 40 + 64 + 32)));
    assert_eq!(early_launch_bytes(u64::MAX, 1, 1), None);
    assert_eq!(early_launch_bytes(1, u64::MAX, 1), None);
    assert_eq!(early_launch_bytes(1, 1, u64::MAX / 2), None);
    assert_eq!(early_launch_bytes(1, 1 << 60, 1), None);
}

fn refused_as_a_contract(tiny: &Tiny, spoil: impl Fn(&Step) -> WeightGroupId) {
    let mut places = Vec::new();
    for policy in [StageSynchronization::PerStage, EARLY] {
        let mut step = Step::new(tiny, policy, ROOMY, ReferenceFaultPlan::new());
        if places.is_empty() {
            places = vec![At::Ram; step.selected.len()];
            places[0] = At::Vram;
        }
        step.arrange(&places);
        let group = spoil(&step);
        let Some(expected) = step.runtime.weights.expected_groups.get_mut(&group) else {
            panic!("unknown group");
        };
        expected.tensors[0].role = TensorRole::Normalization;
        let before = step.timeline().len();
        let result = step.launch();
        assert!(
            matches!(result, Err(RuntimeError::ExpertContract { .. })),
            "{result:?}"
        );
        let events = step.timeline().split_off(before);
        let read = events
            .iter()
            .rposition(|one| matches!(one, ReferenceOperation::RouterReadback(_)))
            .unwrap_or(0);
        assert_eq!(launches(&shape(&events[read..])), 0, "{policy:?}");
        assert_eq!(
            step.runtime.activation_store.resident_bytes(),
            step.width * 4
        );
        step.close();
        assert_nothing_protected(&step.runtime);
    }
}

#[test]
fn a_group_that_does_not_match_the_plan_is_never_launched() {
    for tiny in Tiny::both() {
        refused_as_a_contract(&tiny, |step| step.selected[0]);
        refused_as_a_contract(&tiny, |step| step.shared.unwrap_or(step.selected[0]));
    }
}

/// The calls of one kind a fault can be injected into.
#[derive(Clone, Copy, Debug)]
enum Fault {
    Allocate,
    Populate,
    Wait,
    Numerical(atlas_backend::NumericalPrimitive),
    Linear,
}

impl Fault {
    fn counts(self, operation: &ReferenceOperation) -> bool {
        match (self, operation) {
            (Self::Allocate, ReferenceOperation::Memory(one)) => {
                *one == DeviceMemoryOperation::Allocate
            }
            (Self::Populate, ReferenceOperation::Memory(one)) => {
                *one == DeviceMemoryOperation::PopulateFromHost
            }
            (Self::Wait, ReferenceOperation::Memory(one)) => {
                *one == DeviceMemoryOperation::Synchronize
            }
            (
                Self::Numerical(wanted),
                ReferenceOperation::Numerical {
                    primitive,
                    operation: NumericalExecutionOperation::Execute,
                },
            ) => *primitive == wanted,
            (Self::Linear, ReferenceOperation::ExecuteLinear) => true,
            _ => false,
        }
    }

    fn plan(self, call: u64) -> ReferenceFaultPlan {
        let plan = ReferenceFaultPlan::new();
        match self {
            Self::Allocate => plan.fail_allocate_on_call(call),
            Self::Populate => plan.fail_populate_on_call(call),
            Self::Wait => plan.fail_wait_on_call(call),
            Self::Numerical(primitive) => plan.fail_numerical_on_call(primitive, call),
            Self::Linear => plan.fail_execute_linear_on_call(call),
        }
    }
}

type Steps = Vec<(TokenId, Option<u64>)>;

fn generate(runtime: &mut Runtime<ReferenceDeviceMemory>) -> Steps {
    ok(try_generate(runtime))
}

/// Tokens and logits of a short request.
fn try_generate(runtime: &mut Runtime<ReferenceDeviceMemory>) -> Result<Steps, RuntimeError> {
    let prompt = [3, 7, 1, 12].map(TokenId::new).to_vec();
    let request = GenerationRequest::from_prompt(ExecutionTraceId::new(9), prompt, 3)
        .with_logits_digests(true);
    match runtime.generate(request) {
        Ok(outcome) => Ok(outcome
            .steps()
            .iter()
            .map(|step| (step.selected_token(), step.logits_digest()))
            .collect()),
        Err(error) => Err(error),
    }
}

/// A failed step leaves the input row alone in the store, nothing protected and
/// nothing read ahead, and the next request runs as on a fresh runtime. A
/// failed upload or ordering is the exception, as it always was: a failed
/// device tier is never tried again, so the next request is refused.
fn assert_clean_after(
    step: &mut Step,
    error: &RuntimeError,
    fresh: &[(TokenId, Option<u64>)],
    what: &str,
) {
    let store = &step.runtime.activation_store;
    assert_eq!(store.resident_bytes(), step.width * 4, "{what}: {error}");
    assert_eq!(store.reserved_bytes(), 0, "{what}: {error}");
    assert_eq!(store.quarantined_bytes(), 0, "{what}: {error}");
    // A failed expert stage passes its own barrier; a failed router leaves
    // that to the end of the token window.
    if matches!(error, RuntimeError::ExpertBackend { .. }) {
        assert_eq!(store.retiring_bytes(), 0, "{what}: {error}");
    }
    for group in step.selected.clone() {
        assert!(
            step.runtime.payloads.prefetch.take_group(group).is_empty(),
            "{what}: {group:?} is still read ahead"
        );
    }
    step.close();
    if !matches!(error, RuntimeError::DeferredSynchronize(_)) {
        assert_eq!(
            step.runtime.activation_store.retiring_bytes(),
            0,
            "{what}: {error}"
        );
    }
    assert_nothing_protected(&step.runtime);
    ok(step.runtime.evict_activation(step.input));
    let failed: Vec<WeightGroupId> = step
        .selected
        .iter()
        .copied()
        .filter(|&group| {
            step.runtime
                .residency_state(group)
                .is_some_and(|state| matches!(state.device(), TierState::Failed(_)))
        })
        .collect();
    if failed.is_empty() {
        assert_eq!(
            try_generate(&mut step.runtime).ok().as_deref(),
            Some(fresh),
            "{what}: {error}"
        );
    } else {
        assert_eq!(failed.len(), 1, "{what}: {error}");
        assert!(try_generate(&mut step.runtime).is_err(), "{what}: {error}");
    }
    assert_eq!(step.runtime.activation_store.retiring_bytes(), 0, "{what}");
    assert_eq!(step.runtime.activation_store.resident_bytes(), 0, "{what}");
}

/// The kinds of error the orders without early launches give for `fault`.
fn todays_errors(tiny: &Tiny, places: &[At], fault: Fault) -> Vec<Discriminant<RuntimeError>> {
    let mut kinds = Vec::new();
    for policy in [StageSynchronization::PerStage, IN_ORDER] {
        for_each_call(tiny, policy, places, fault, |_, error, _| {
            kinds.push(discriminant(&error));
        });
    }
    kinds
}

/// Runs the step once per call of `fault`'s kind it makes, failing that call.
fn for_each_call(
    tiny: &Tiny,
    policy: StageSynchronization,
    places: &[At],
    fault: Fault,
    mut failed: impl FnMut(&mut Step, RuntimeError, u64),
) {
    let mut clean = Step::new(tiny, policy, ROOMY, ReferenceFaultPlan::new());
    clean.arrange(places);
    let setup = clean.timeline().len();
    ok(clean.launch());
    let timeline = clean.timeline();
    let count = |events: &[ReferenceOperation]| {
        events.iter().filter(|one| fault.counts(one)).count() as u64
    };
    let (before, during) = (count(&timeline[..setup]), count(&timeline[setup..]));
    for call in before + 1..=before + during {
        let mut step = Step::new(tiny, policy, ROOMY, fault.plan(call));
        step.arrange(places);
        match step.launch() {
            Ok(_) => panic!("{fault:?} call {call} did not fail"),
            Err(error) => failed(&mut step, error, call),
        }
    }
}

fn failure_placements(count: usize) -> [Vec<At>; 2] {
    let mut mixed = vec![At::Drive; count];
    mixed[1] = At::Vram;
    if count > 2 {
        mixed[2] = At::Ram;
    }
    let mut drive = vec![At::Drive; count];
    drive[0] = At::Vram;
    [mixed, drive]
}

#[test]
fn a_failure_anywhere_in_a_step_leaves_a_runtime_like_a_fresh_one() {
    use atlas_backend::NumericalPrimitive as Primitive;
    for tiny in Tiny::both() {
        let fresh = generate(&mut tiny.cpu(EARLY, ROOMY, ReferenceFaultPlan::new()));
        let count = Step::new(&tiny, EARLY, ROOMY, ReferenceFaultPlan::new())
            .selected
            .len();
        for places in failure_placements(count) {
            let mut clean = Step::new(&tiny, EARLY, ROOMY, ReferenceFaultPlan::new());
            clean.arrange(&places);
            ok(clean.run());
            let mut primitives: Vec<Primitive> = Vec::new();
            for one in clean.timeline() {
                if let ReferenceOperation::Numerical { primitive, .. } = one
                    && !primitives.contains(&primitive)
                {
                    primitives.push(primitive);
                }
            }
            let mut faults = vec![Fault::Allocate, Fault::Populate, Fault::Wait, Fault::Linear];
            faults.extend(primitives.into_iter().map(Fault::Numerical));
            let mut failures = 0;
            for fault in faults {
                let todays = todays_errors(&tiny, &places, fault);
                for_each_call(&tiny, EARLY, &places, fault, |step, error, call| {
                    failures += 1;
                    let what = format!("{places:?} {fault:?} call {call}");
                    assert!(
                        todays.contains(&discriminant(&error))
                            || matches!(error, RuntimeError::DeferredSynchronize(_)),
                        "{what}: {error:?}"
                    );
                    assert_clean_after(step, &error, &fresh, &what);
                });
            }
            assert!(failures > 30, "{failures}");
        }
    }
}

#[test]
fn a_failed_read_after_the_early_launches_leaves_a_runtime_like_a_fresh_one() {
    for tiny in Tiny::both() {
        let fresh = generate(&mut tiny.cpu(EARLY, ROOMY, ReferenceFaultPlan::new()));
        let mut step = Step::new(&tiny, EARLY, ROOMY, ReferenceFaultPlan::new());
        let mut places = vec![At::Ram; step.selected.len()];
        places[0] = At::Vram;
        places[1] = At::Drive;
        step.arrange(&places);
        let root = match &tiny {
            Tiny::V4(tiny) => tiny.dir.path().to_path_buf(),
            Tiny::V41(tiny) => tiny.root().to_path_buf(),
        };
        let shards: Vec<(std::path::PathBuf, Vec<u8>)> = ok(std::fs::read_dir(root))
            .map(|entry| ok(entry).path())
            .filter(|path| path.extension().is_some_and(|one| one == "safetensors"))
            .map(|path| {
                let bytes = ok(std::fs::read(&path));
                (path, bytes)
            })
            .collect();
        for (path, _) in &shards {
            ok(std::fs::write(path, []));
        }
        let result = step.launch();
        let Err(error) = result else {
            panic!("the read did not fail");
        };
        assert!(matches!(error, RuntimeError::Checkpoint { .. }), "{error}");
        for (path, bytes) in &shards {
            ok(std::fs::write(path, bytes));
        }
        assert_clean_after(&mut step, &error, &fresh, "read");
    }
}
