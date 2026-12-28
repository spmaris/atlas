//! The waits and copies that weight staging asks of the backend, seen by a
//! backend that records them.

use atlas_backend::{BackendError, DeviceInfo, DeviceMemoryBackend, DeviceMemoryOperation};
use atlas_backend_cpu::ReferenceDeviceMemory;
use atlas_core::{ExecutionContext, ExecutionTraceId, TokenId, TokenPosition};
use atlas_models::{
    ModelAdapter,
    synthetic::{SyntheticMoeAdapter, SyntheticMoeConfig},
};
use atlas_testkit::forward_fixture::build_synthetic_checkpoint;
use atlas_testkit::ok;

use super::weight_eviction::Tier;
use super::*;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum Call {
    Allocate,
    Populate,
    IdlePopulate,
    Order,
    Wait,
    Release,
}

/// Forwards every call to `inner` and records it, unless told to refuse it.
pub(super) struct Recording<B> {
    pub(super) inner: B,
    pub(super) calls: Vec<Call>,
    pub(super) fail_wait: bool,
    pub(super) fail_order: bool,
}

impl<B> Recording<B> {
    pub(super) fn new(inner: B) -> Self {
        Self {
            inner,
            calls: Vec::new(),
            fail_wait: false,
            fail_order: false,
        }
    }
}

fn refused() -> BackendError {
    BackendError::ReferenceMemoryFault {
        operation: DeviceMemoryOperation::Synchronize,
        call: 0,
    }
}

impl<B: DeviceMemoryBackend> DeviceMemoryBackend for Recording<B> {
    type Allocation = B::Allocation;

    fn device(&self) -> &DeviceInfo {
        self.inner.device()
    }

    fn allocate_device_bytes(&mut self, byte_len: u64) -> Result<B::Allocation, BackendError> {
        self.calls.push(Call::Allocate);
        self.inner.allocate_device_bytes(byte_len)
    }

    fn populate_device_allocation_from_host(
        &mut self,
        allocation: &mut B::Allocation,
        destination_offset: u64,
        source: &[u8],
    ) -> Result<(), BackendError> {
        self.calls.push(Call::Populate);
        self.inner
            .populate_device_allocation_from_host(allocation, destination_offset, source)
    }

    fn populate_idle_allocation_from_host(
        &mut self,
        allocation: &mut B::Allocation,
        destination_offset: u64,
        source: &[u8],
    ) -> Result<(), BackendError> {
        self.calls.push(Call::IdlePopulate);
        self.inner
            .populate_idle_allocation_from_host(allocation, destination_offset, source)
    }

    fn order_launches_after_copies(&mut self) -> Result<(), BackendError> {
        self.calls.push(Call::Order);
        if self.fail_order {
            return Err(refused());
        }
        self.inner.order_launches_after_copies()
    }

    fn wait(&mut self) -> Result<(), BackendError> {
        self.calls.push(Call::Wait);
        if self.fail_wait {
            return Err(refused());
        }
        self.inner.wait()
    }

    fn release_device_allocation(
        &mut self,
        allocation: &mut B::Allocation,
    ) -> Result<(), BackendError> {
        self.calls.push(Call::Release);
        self.inner.release_device_allocation(allocation)
    }
}

pub(super) fn context() -> ExecutionContext {
    ExecutionContext::new(
        ExecutionTraceId::new(1),
        TokenId::new(3),
        TokenPosition::new(0),
    )
}

/// A runtime on the synthetic model whose device store holds `device_bytes`,
/// and the experts of its first routed operation.
pub(super) fn synthetic_runtime<B: DeviceMemoryBackend>(
    config: &SyntheticMoeConfig,
    device_bytes: u64,
    memory: B,
) -> (tempfile::TempDir, Runtime<B>, Vec<WeightGroupId>) {
    let (directory, checkpoint, _) = build_synthetic_checkpoint(config);
    let plan = ok(SyntheticMoeAdapter.build_plan(config, &checkpoint));
    let experts: Vec<WeightGroupId> = plan
        .operations()
        .iter()
        .find_map(|operation| operation.routed_weight_groups())
        .map(|routed| routed.candidates().collect())
        .unwrap_or_default();
    let capacity = ok(RuntimeDeviceCapacity::new(
        DeviceStoreCapacity::new(device_bytes),
        ActivationStoreCapacity::new(1 << 20),
    ));
    let runtime = ok(Runtime::new(
        plan,
        checkpoint,
        HostStoreCapacity::new(1 << 28),
        capacity,
        memory,
    ))
    .with_weight_eviction(WeightEvictionPolicy::LeastRecentlyUsed)
    .with_stage_synchronization(StageSynchronization::Deferred {
        experts: true,
        rest: true,
    });
    (directory, runtime, experts)
}

pub(super) fn stage<B: DeviceMemoryBackend>(
    runtime: &mut Runtime<B>,
    tier: Tier,
    group: WeightGroupId,
) -> Result<SchedulerActionOutcome, RuntimeError> {
    let mut measured = crate::PreparationMeasurements::default();
    runtime.ensure_weight_group(tier, group, 0, context(), &mut measured)
}

/// The card test's model: two experts of three 1024 by 1024 tensors.
pub(super) fn card_config() -> SyntheticMoeConfig {
    ok(serde_json::from_value(serde_json::json!({
        "layers": 1,
        "experts": 2,
        "top_k": 1,
        "hidden_size": 1024,
        "vocabulary_size": 16,
    })))
}

/// Three tensors of 8 by 8 F32 values.
const EXPERT_BYTES: u64 = 3 * 8 * 8 * 4;

struct Staged {
    _directory: tempfile::TempDir,
    runtime: Runtime<Recording<ReferenceDeviceMemory>>,
    a: WeightGroupId,
    b: WeightGroupId,
}

impl Staged {
    /// Two experts on the host and room for one of them on the device.
    fn new() -> Self {
        let memory = Recording::new(ReferenceDeviceMemory::with_reported_capacity(1 << 28));
        let (directory, mut runtime, experts) =
            synthetic_runtime(&SyntheticMoeConfig::tiny(), EXPERT_BYTES, memory);
        let (a, b) = (experts[0], experts[1]);
        ok(stage(&mut runtime, Tier::Host, a));
        ok(stage(&mut runtime, Tier::Host, b));
        Self {
            _directory: directory,
            runtime,
            a,
            b,
        }
    }

    /// Stages `group` and returns the calls this made.
    fn device(&mut self, group: WeightGroupId) -> (Vec<Call>, Result<(), RuntimeError>) {
        self.runtime.device_memory.calls.clear();
        let outcome = stage(&mut self.runtime, Tier::Device, group).map(|_| ());
        (
            std::mem::take(&mut self.runtime.device_memory.calls),
            outcome,
        )
    }

    fn launched(&self) -> Vec<WeightGroupId> {
        self.runtime.stage_sync.launched.groups().to_vec()
    }

    fn device_state(&self, group: WeightGroupId) -> Option<TierState> {
        self.runtime
            .residency_state(group)
            .map(ResidencyState::device)
    }
}

const FRESH_IDLE: [Call; 7] = [
    Call::Allocate,
    Call::IdlePopulate,
    Call::Allocate,
    Call::IdlePopulate,
    Call::Allocate,
    Call::IdlePopulate,
    Call::Order,
];
/// Into the spares of the expert evicted for it.
const REUSED_IDLE: [Call; 4] = [
    Call::IdlePopulate,
    Call::IdlePopulate,
    Call::IdlePopulate,
    Call::Order,
];

#[test]
fn a_launched_victim_is_waited_for_before_its_allocations_are_overwritten() {
    let mut staged = Staged::new();
    let (a, b) = (staged.a, staged.b);
    staged.runtime.open_token_deferral();
    let (calls, outcome) = staged.device(a);
    ok(outcome);
    assert_eq!(calls, FRESH_IDLE);
    staged.runtime.mark_weight_group_launched(a);
    staged.runtime.mark_weight_group_launched(a);
    assert_eq!(staged.launched(), [a], "no duplicates");
    let (calls, outcome) = staged.device(b);
    ok(outcome);
    let mut expected = vec![Call::Wait];
    expected.extend(REUSED_IDLE);
    assert_eq!(calls, expected);
    assert!(staged.launched().is_empty());
    assert!(
        staged.runtime.close_token_deferral() > 0,
        "the wait is timed"
    );
}

#[test]
fn a_victim_no_launch_has_read_needs_no_wait() {
    let mut staged = Staged::new();
    let (a, b) = (staged.a, staged.b);
    staged.runtime.open_token_deferral();
    ok(staged.device(a).1);
    let (calls, outcome) = staged.device(b);
    ok(outcome);
    assert_eq!(calls, REUSED_IDLE);
}

#[test]
fn without_a_token_window_the_copies_are_waited_for_as_before() {
    let mut staged = Staged::new();
    let (a, b) = (staged.a, staged.b);
    let (calls, outcome) = staged.device(a);
    ok(outcome);
    assert_eq!(
        calls,
        [
            Call::Allocate,
            Call::Populate,
            Call::Allocate,
            Call::Populate,
            Call::Allocate,
            Call::Populate,
            Call::Wait,
        ]
    );
    staged.runtime.mark_weight_group_launched(a);
    assert!(staged.launched().is_empty(), "nothing is recorded");
    let (calls, outcome) = staged.device(b);
    ok(outcome);
    assert_eq!(
        calls,
        [Call::Populate, Call::Populate, Call::Populate, Call::Wait]
    );
}

#[test]
fn an_expert_window_alone_records_launches_and_keeps_the_old_copies() {
    let mut staged = Staged::new();
    let (a, b) = (staged.a, staged.b);
    ok(staged.device(a).1);
    staged.runtime.open_expert_deferral();
    staged.runtime.mark_weight_group_launched(a);
    staged.runtime.close_expert_deferral();
    let (calls, outcome) = staged.device(b);
    ok(outcome);
    assert_eq!(
        calls,
        [
            Call::Wait,
            Call::Populate,
            Call::Populate,
            Call::Populate,
            Call::Wait,
        ]
    );
}

#[test]
fn a_failed_wait_evicts_nothing_and_keeps_the_group_recorded() {
    let mut staged = Staged::new();
    let (a, b) = (staged.a, staged.b);
    staged.runtime.open_token_deferral();
    ok(staged.device(a).1);
    staged.runtime.mark_weight_group_launched(a);
    staged.runtime.device_memory.fail_wait = true;
    let (calls, outcome) = staged.device(b);
    assert!(matches!(outcome, Err(RuntimeError::DeferredSynchronize(_))));
    assert_eq!(calls, [Call::Wait], "nothing is copied");
    assert_eq!(staged.device_state(a), Some(TierState::Resident));
    assert_eq!(staged.device_state(b), Some(TierState::Absent));
    assert_eq!(staged.launched(), [a]);
    // A later successful readback does not vouch for a failed barrier.
    ok(staged.runtime.release_after_wait());
    assert_eq!(staged.launched(), [a]);
}

#[test]
fn a_wait_is_really_tried_after_an_earlier_barrier_failed() {
    let mut staged = Staged::new();
    let (a, b) = (staged.a, staged.b);
    staged.runtime.open_token_deferral();
    ok(staged.device(a).1);
    assert!(staged.runtime.defers_wait(0));
    staged.runtime.device_memory.fail_wait = true;
    assert!(staged.runtime.flush_into_token(0).is_err());
    staged.runtime.mark_weight_group_launched(a);
    let (calls, outcome) = staged.device(b);
    assert!(matches!(outcome, Err(RuntimeError::DeferredSynchronize(_))));
    assert_eq!(calls, [Call::Wait]);
    assert_eq!(staged.device_state(a), Some(TierState::Resident));
    assert_eq!(staged.launched(), [a]);
    staged.runtime.device_memory.fail_wait = false;
    let (calls, outcome) = staged.device(b);
    ok(outcome);
    assert_eq!(calls.first(), Some(&Call::Wait));
    assert!(staged.launched().is_empty());
}

#[test]
fn a_successful_wait_with_nothing_deferred_forgets_the_launches() {
    let mut staged = Staged::new();
    staged.runtime.open_token_deferral();
    staged.runtime.mark_weight_group_launched(staged.a);
    ok(staged.runtime.release_after_wait());
    assert!(staged.launched().is_empty());
}

#[test]
fn a_failed_ordering_fails_the_group_and_releases_its_allocations() {
    let mut staged = Staged::new();
    let (a, b) = (staged.a, staged.b);
    staged.runtime.open_token_deferral();
    ok(staged.device(a).1);
    staged.runtime.device_memory.fail_order = true;
    let (calls, outcome) = staged.device(b);
    assert!(matches!(
        outcome,
        Err(RuntimeError::DeviceSynchronize { group, .. }) if group == b
    ));
    let mut expected = REUSED_IDLE.to_vec();
    expected.extend([Call::Release; 3]);
    assert_eq!(calls, expected);
    assert!(matches!(staged.device_state(b), Some(TierState::Failed(_))));
    let store = staged.runtime.device_store();
    assert!(store.group(b).is_none());
    assert_eq!(
        (
            store.resident_bytes(),
            store.reserved_bytes(),
            store.spare_bytes(),
            store.quarantined_bytes(),
        ),
        (0, 0, 0, 0)
    );
}

#[test]
fn the_card_tests_model_opens_and_its_experts_differ_and_share_allocations() {
    const BYTES: u64 = 3 * 1024 * 1024 * 4;
    let memory = Recording::new(ReferenceDeviceMemory::with_reported_capacity(1 << 28));
    let (_directory, mut runtime, experts) = synthetic_runtime(&card_config(), BYTES, memory);
    assert_eq!(experts.len(), 2);
    let (a, b) = (experts[0], experts[1]);
    ok(stage(&mut runtime, Tier::Host, a));
    ok(stage(&mut runtime, Tier::Host, b));
    let bytes = |group| -> Vec<Vec<u8>> {
        runtime
            .weights
            .host_store
            .group(group)
            .map(|stored| stored.tensors().map(|t| t.bytes().to_vec()).collect())
            .unwrap_or_default()
    };
    let (of_a, of_b) = (bytes(a), bytes(b));
    assert_eq!((of_a.len(), of_b.len()), (3, 3));
    for (index, (one, other)) in of_a.iter().zip(&of_b).enumerate() {
        assert_eq!(one.len() as u64, BYTES / 3);
        assert!(one != other, "tensor {index} is the same in both experts");
    }
    runtime.open_token_deferral();
    ok(stage(&mut runtime, Tier::Device, a));
    runtime.mark_weight_group_launched(a);
    runtime.device_memory.calls.clear();
    ok(stage(&mut runtime, Tier::Device, b));
    let mut expected = vec![Call::Wait];
    expected.extend(REUSED_IDLE);
    assert_eq!(runtime.device_memory.calls, expected);
}
