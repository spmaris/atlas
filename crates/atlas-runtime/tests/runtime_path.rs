use std::fs;

// All cases share tracing callsites. Serialize execution, not just subscriber
// creation: an uncaptured test can otherwise register a callsite concurrently
// with a scoped subscriber's process-wide interest-cache rebuild.
static TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

use atlas_backends::{
    DeviceMemoryBackend, DeviceMemoryOperation, DeviceMemoryOutcome, ReferenceDeviceMemory,
    ReferenceFaultPlan, ReferenceMemoryProbe, ReleaseKind,
};
use atlas_checkpoint::{CheckpointIndex, CheckpointSource};
use atlas_core::{
    ModelPlan, StoredDType, TensorId, TensorRole, TensorSpec, TokenId, WeightGroup, WeightGroupId,
    WeightGroupKind, WeightGroupMember,
};
use atlas_models::{
    ModelAdapter,
    synthetic::{SyntheticMoeAdapter, SyntheticMoeConfig},
};
use atlas_runtime::{
    ActivationStoreCapacity, BackingState, DeviceStoreCapacity, FailureKind, HostStoreCapacity,
    OperationInput, ResidencyManager, ResidencyState, ResidencyTier, ResidencyTransition,
    RoutingDecision, Runtime, RuntimeDeviceCapacity, RuntimeError, Scheduler, SchedulerAction,
    SchedulerActionOutcome, SchedulerError, TierFailure, TierState,
};

fn runtime_device_capacity(weights: u64, activations: u64) -> RuntimeDeviceCapacity {
    require_ok(RuntimeDeviceCapacity::new(
        DeviceStoreCapacity::new(weights),
        ActivationStoreCapacity::new(activations),
    ))
}

fn token_input() -> OperationInput {
    OperationInput::Token {
        execution: atlas_core::ExecutionContext::new(
            atlas_core::ExecutionTraceId::new(1),
            TokenId::new(0),
            atlas_core::TokenPosition::new(0),
        ),
    }
}

fn host_runtime(
    plan: ModelPlan,
    index: CheckpointIndex,
    host_bytes: u64,
) -> Result<Runtime<ReferenceDeviceMemory>, RuntimeError> {
    Runtime::new(
        plan,
        index,
        HostStoreCapacity::new(host_bytes),
        runtime_device_capacity(0, 0),
        ReferenceDeviceMemory::new(),
    )
}

fn reference_runtime(
    plan: ModelPlan,
    index: CheckpointIndex,
    host_bytes: u64,
    device_bytes: u64,
) -> Result<Runtime<ReferenceDeviceMemory>, RuntimeError> {
    faulted_runtime(
        plan,
        index,
        host_bytes,
        device_bytes,
        ReferenceFaultPlan::new(),
    )
}

fn faulted_runtime(
    plan: ModelPlan,
    index: CheckpointIndex,
    host_bytes: u64,
    device_bytes: u64,
    faults: ReferenceFaultPlan,
) -> Result<Runtime<ReferenceDeviceMemory>, RuntimeError> {
    Runtime::new(
        plan,
        index,
        HostStoreCapacity::new(host_bytes),
        runtime_device_capacity(device_bytes, 32),
        ReferenceDeviceMemory::with_reported_capacity_and_fault_plan(device_bytes + 32, faults),
    )
}

fn operations(probe: &ReferenceMemoryProbe) -> Vec<DeviceMemoryOperation> {
    require_ok(probe.operations())
}

fn releases_by_allocation(
    probe: &ReferenceMemoryProbe,
) -> std::collections::BTreeMap<u64, Vec<ReleaseKind>> {
    let events = require_ok(probe.events());
    let mut grouped = std::collections::BTreeMap::<u64, Vec<ReleaseKind>>::new();
    for event in &events {
        if event.operation() != DeviceMemoryOperation::Release
            || event.outcome() != DeviceMemoryOutcome::Completed
        {
            continue;
        }
        if let (Some(serial), Some(kind)) = (event.allocation(), event.release_kind()) {
            grouped.entry(serial.value()).or_default().push(kind);
        }
    }
    grouped
}

fn completed_releases(probe: &ReferenceMemoryProbe) -> (usize, usize) {
    let events = require_ok(probe.events());
    let mut explicit = 0_usize;
    let mut fallback = 0_usize;
    for event in &events {
        if event.operation() != DeviceMemoryOperation::Release
            || event.outcome() != DeviceMemoryOutcome::Completed
        {
            continue;
        }
        match event.release_kind() {
            Some(ReleaseKind::Explicit) => explicit += 1,
            Some(ReleaseKind::DropFallback) => fallback += 1,
            None => {}
        }
    }
    (explicit, fallback)
}

fn two_group_plan() -> (ModelPlan, WeightGroupId, WeightGroupId, TensorId, TensorId) {
    let first_tensor = TensorId::from_name("first");
    let second_tensor = TensorId::from_name("second");
    let first_group = WeightGroupId::new(61);
    let second_group = WeightGroupId::new(62);
    let plan = require_ok(ModelPlan::new(
        "two-groups",
        vec![
            TensorSpec::new(first_tensor, "first", vec![3], StoredDType::U8, None),
            TensorSpec::new(second_tensor, "second", vec![3], StoredDType::U8, None),
        ],
        vec![
            WeightGroup::new(
                first_group,
                WeightGroupKind::Embedding,
                vec![WeightGroupMember::new(first_tensor, TensorRole::Weight)],
            ),
            WeightGroup::new(
                second_group,
                WeightGroupKind::LanguageModelHead,
                vec![WeightGroupMember::new(second_tensor, TensorRole::Weight)],
            ),
        ],
        Vec::new(),
    ));
    (plan, first_group, second_group, first_tensor, second_tensor)
}

fn require_ok<T, E: std::fmt::Debug>(result: Result<T, E>) -> T {
    match result {
        Ok(value) => value,
        Err(error) => panic!("unexpected error: {error:?}"),
    }
}

/// `CheckpointIndex` retains one descriptor per shard, so unlinking the
/// pathname no longer affects an indexed read; truncation does.
fn truncate_to_empty(path: &std::path::Path) {
    let file = require_ok(fs::OpenOptions::new().write(true).open(path));
    require_ok(file.set_len(0));
}

fn checkpoint(names: &[String]) -> (tempfile::TempDir, CheckpointIndex) {
    let directory = require_ok(tempfile::tempdir());
    let mut header = serde_json::Map::new();
    let mut payload = Vec::new();
    let mut offset = 0_u64;
    for name in names {
        let shape = synthetic_fixture_shape(name);
        let byte_len = shape.iter().product::<u64>() * 4;
        let end = offset + byte_len;
        header.insert(
            name.clone(),
            serde_json::json!({"dtype":"F32","shape":shape,"data_offsets":[offset, end]}),
        );
        offset = end;
        payload.extend(std::iter::repeat_n(0_u8, byte_len as usize));
    }
    let header = require_ok(serde_json::to_vec(&header));
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend_from_slice(&header);
    bytes.extend_from_slice(&payload);
    let path = directory.path().join("model.safetensors");
    require_ok(fs::write(&path, bytes));
    let index = require_ok(CheckpointIndex::open(CheckpointSource::SingleFile(path)));
    (directory, index)
}

fn synthetic_fixture_shape(name: &str) -> Vec<u64> {
    if name == "token_embedding.weight" || name == "lm_head.weight" {
        vec![16, 8]
    } else if name.ends_with("router.weight") {
        vec![2, 8]
    } else if (name.contains(".attention.") && !name.ends_with("norm.weight"))
        || name.contains(".experts.")
    {
        vec![8, 8]
    } else if name == "final_norm.weight" || name.ends_with(".attention.norm.weight") {
        vec![8]
    } else {
        vec![1]
    }
}

fn synthetic_names(config: &SyntheticMoeConfig) -> Vec<String> {
    let mut names = vec!["token_embedding.weight".to_owned()];
    for layer in 0..config.layers() {
        for projection in ["norm", "query", "key", "value", "output"] {
            names.push(format!("layers.{layer}.attention.{projection}.weight"));
        }
        names.push(format!("layers.{layer}.router.weight"));
        for expert in 0..config.experts() {
            for projection in ["gate", "up", "down"] {
                names.push(format!(
                    "layers.{layer}.experts.{expert}.{projection}.weight"
                ));
            }
        }
    }
    names.push("final_norm.weight".to_owned());
    names.push("lm_head.weight".to_owned());
    names
}

fn write_checkpoint(
    tensors: &[(&str, &str, &[u64], &[u8])],
) -> (tempfile::TempDir, std::path::PathBuf, CheckpointIndex) {
    let directory = require_ok(tempfile::tempdir());
    let mut header = serde_json::Map::new();
    let mut payload = Vec::new();
    let mut offset = 0_u64;
    for (name, dtype, shape, bytes) in tensors {
        let end = offset + bytes.len() as u64;
        header.insert(
            (*name).to_owned(),
            serde_json::json!({"dtype":dtype,"shape":shape,"data_offsets":[offset,end]}),
        );
        offset = end;
        payload.extend_from_slice(bytes);
    }
    let header = require_ok(serde_json::to_vec(&header));
    let mut file = (header.len() as u64).to_le_bytes().to_vec();
    file.extend_from_slice(&header);
    file.extend_from_slice(&payload);
    let path = directory.path().join("model.safetensors");
    require_ok(fs::write(&path, file));
    let index = require_ok(CheckpointIndex::open(CheckpointSource::SingleFile(
        path.clone(),
    )));
    (directory, path, index)
}

fn two_tensor_group_plan() -> (ModelPlan, WeightGroupId, TensorId, TensorId) {
    let first = TensorId::from_name("first");
    let second = TensorId::from_name("second");
    let group = WeightGroupId::new(41);
    let plan = require_ok(ModelPlan::new(
        "two-tensor-group",
        vec![
            TensorSpec::new(first, "first", vec![2], StoredDType::U8, None),
            TensorSpec::new(second, "second", vec![3], StoredDType::U8, None),
        ],
        vec![WeightGroup::new(
            group,
            WeightGroupKind::Embedding,
            vec![
                WeightGroupMember::new(first, TensorRole::Weight),
                WeightGroupMember::new(second, TensorRole::Auxiliary),
            ],
        )],
        Vec::new(),
    ));
    (plan, group, first, second)
}

#[test]
fn device_loading_preserves_the_independent_host_resident_state() {
    let _guard = require_ok(TEST_LOCK.lock());
    let group = WeightGroupId::new(9);
    let mut residency = ResidencyManager::new([group]);
    require_ok(residency.apply(group, ResidencyTransition::BeginHostLoad));
    require_ok(residency.apply(group, ResidencyTransition::CompleteHostLoad));
    require_ok(residency.apply(group, ResidencyTransition::BeginDeviceTransfer));

    assert_eq!(
        residency.state(group),
        Some(ResidencyState::new(
            BackingState::Present,
            TierState::Resident,
            TierState::Loading,
        ))
    );
}

#[test]
fn a_tier_failure_recovers_to_absent_without_destroying_other_tiers() {
    let _guard = require_ok(TEST_LOCK.lock());
    let group = WeightGroupId::new(2);
    let mut residency = ResidencyManager::new([group]);
    require_ok(residency.apply(group, ResidencyTransition::BeginHostLoad));
    require_ok(residency.apply(group, ResidencyTransition::FailHost(FailureKind::Load)));
    assert_eq!(
        residency.state(group),
        Some(ResidencyState::new(
            BackingState::Present,
            TierState::Failed(TierFailure::new(ResidencyTier::Host, FailureKind::Load,)),
            TierState::Absent,
        ))
    );
    require_ok(residency.apply(group, ResidencyTransition::RecoverHost));
    assert_eq!(
        residency.state(group).map(ResidencyState::host),
        Some(TierState::Absent)
    );
}

#[test]
fn host_eviction_preserves_a_resident_device_copy() {
    let _guard = require_ok(TEST_LOCK.lock());
    let group = WeightGroupId::new(3);
    let mut residency = ResidencyManager::new([group]);
    for transition in [
        ResidencyTransition::BeginHostLoad,
        ResidencyTransition::CompleteHostLoad,
        ResidencyTransition::BeginDeviceTransfer,
        ResidencyTransition::CompleteDeviceTransfer,
        ResidencyTransition::BeginHostEviction,
        ResidencyTransition::CompleteHostEviction,
    ] {
        require_ok(residency.apply(group, transition));
    }

    assert_eq!(
        residency.state(group),
        Some(ResidencyState::new(
            BackingState::Present,
            TierState::Absent,
            TierState::Resident,
        ))
    );
}

#[test]
fn host_eviction_cannot_remove_the_source_of_an_in_flight_device_transfer() {
    let _guard = require_ok(TEST_LOCK.lock());
    let group = WeightGroupId::new(4);
    let mut residency = ResidencyManager::new([group]);
    for transition in [
        ResidencyTransition::BeginHostLoad,
        ResidencyTransition::CompleteHostLoad,
        ResidencyTransition::BeginDeviceTransfer,
    ] {
        require_ok(residency.apply(group, transition));
    }

    let result = residency.apply(group, ResidencyTransition::BeginHostEviction);

    assert!(matches!(
        result,
        Err(atlas_runtime::ResidencyError::IllegalTransition { .. })
    ));
}

#[test]
fn tier_failures_must_match_an_active_operation_and_cannot_overwrite_failure() {
    let _guard = require_ok(TEST_LOCK.lock());
    let group = WeightGroupId::new(5);
    let mut residency = ResidencyManager::new([group]);

    assert!(matches!(
        residency.apply(group, ResidencyTransition::FailHost(FailureKind::Load)),
        Err(atlas_runtime::ResidencyError::IllegalTransition { .. })
    ));
    require_ok(residency.apply(group, ResidencyTransition::BeginHostLoad));
    assert!(matches!(
        residency.apply(group, ResidencyTransition::FailHost(FailureKind::Eviction)),
        Err(atlas_runtime::ResidencyError::IllegalTransition { .. })
    ));
    require_ok(residency.apply(group, ResidencyTransition::FailHost(FailureKind::Load)));
    assert!(matches!(
        residency.apply(group, ResidencyTransition::FailHost(FailureKind::Load)),
        Err(atlas_runtime::ResidencyError::IllegalTransition { .. })
    ));
}

#[test]
fn scheduler_refuses_routed_candidates_without_a_routing_decision() {
    let _guard = require_ok(TEST_LOCK.lock());
    let config = SyntheticMoeConfig::tiny();
    let (_directory, index) = checkpoint(&synthetic_names(&config));
    let plan = require_ok(SyntheticMoeAdapter.build_plan(&config, &index));
    let operation_index = plan
        .operations()
        .iter()
        .position(|operation| operation.routed_weight_groups().is_some())
        .unwrap_or(usize::MAX);
    let residency = ResidencyManager::new(plan.weight_groups().map(|group| group.id()));

    let result = Scheduler::next_actions(
        &plan,
        operation_index,
        &residency,
        Some(token_input()),
        None,
    );

    assert!(matches!(
        result,
        Err(SchedulerError::MissingRoutingDecision { operation }) if operation == operation_index
    ));
}

#[test]
fn scheduler_validates_routing_membership_uniqueness_and_limit() {
    let _guard = require_ok(TEST_LOCK.lock());
    let config = SyntheticMoeConfig::tiny();
    let (_directory, index) = checkpoint(&synthetic_names(&config));
    let plan = require_ok(SyntheticMoeAdapter.build_plan(&config, &index));
    let operation_index = plan
        .operations()
        .iter()
        .position(|operation| operation.routed_weight_groups().is_some())
        .unwrap_or(usize::MAX);
    let residency = ResidencyManager::new(plan.weight_groups().map(|group| group.id()));
    let routed = match plan.operations()[operation_index].routed_weight_groups() {
        Some(value) => value,
        None => panic!("routed candidates missing"),
    };
    let first = routed
        .candidates()
        .next()
        .unwrap_or(WeightGroupId::new(u64::MAX));
    let candidates: Vec<_> = routed.candidates().collect();
    let mut too_many_groups = candidates;
    too_many_groups.push(first);
    let too_many = routing_evidence(too_many_groups);
    assert!(matches!(
        Scheduler::next_actions(
            &plan,
            operation_index,
            &residency,
            Some(token_input()),
            Some(&too_many),
        ),
        Err(SchedulerError::TooManyRoutedGroups { operation, .. })
            if operation == operation_index
    ));
    let duplicate = routing_evidence(vec![first, first]);
    assert!(matches!(
        Scheduler::next_actions(
            &plan,
            operation_index,
            &residency,
            Some(token_input()),
            Some(&duplicate),
        ),
        Err(SchedulerError::DuplicateRoutedGroup { group, .. }) if group == first
    ));
    let unknown = WeightGroupId::new(u64::MAX);
    let invalid = routing_evidence(vec![unknown]);
    assert!(matches!(
        Scheduler::next_actions(
            &plan,
            operation_index,
            &residency,
            Some(token_input()),
            Some(&invalid),
        ),
        Err(SchedulerError::GroupNotRoutedCandidate { group, .. }) if group == unknown
    ));
}

fn routing_evidence(groups: Vec<WeightGroupId>) -> RoutingDecision {
    RoutingDecision::new(
        groups
            .into_iter()
            .enumerate()
            .map(|(rank, group)| atlas_core::ExpertSelection::new(group, rank, 0., None))
            .collect(),
    )
}

#[test]
fn scheduler_only_prepares_missing_residency_then_executes() {
    let _guard = require_ok(TEST_LOCK.lock());
    let config = SyntheticMoeConfig::tiny();
    let (_directory, index) = checkpoint(&synthetic_names(&config));
    let plan = require_ok(SyntheticMoeAdapter.build_plan(&config, &index));
    let mut residency = ResidencyManager::new(plan.weight_groups().map(|group| group.id()));
    let group = plan.operations()[0]
        .required_weight_groups()
        .next()
        .unwrap_or(WeightGroupId::new(u64::MAX));

    assert_eq!(
        require_ok(Scheduler::next_actions(
            &plan,
            0,
            &residency,
            Some(token_input()),
            None,
        )),
        vec![
            SchedulerAction::EnsureHost {
                group,
                operation_index: 0,
                execution: atlas_core::ExecutionContext::new(
                    atlas_core::ExecutionTraceId::new(1),
                    atlas_core::TokenId::new(0),
                    atlas_core::TokenPosition::new(0)
                )
            },
            SchedulerAction::EnsureDevice {
                group,
                operation_index: 0,
                execution: atlas_core::ExecutionContext::new(
                    atlas_core::ExecutionTraceId::new(1),
                    atlas_core::TokenId::new(0),
                    atlas_core::TokenPosition::new(0)
                )
            },
            SchedulerAction::Execute {
                operation_index: 0,
                input: token_input(),
            },
        ]
    );
    for transition in [
        ResidencyTransition::BeginHostLoad,
        ResidencyTransition::CompleteHostLoad,
        ResidencyTransition::BeginDeviceTransfer,
        ResidencyTransition::CompleteDeviceTransfer,
    ] {
        require_ok(residency.apply(group, transition));
    }
    assert_eq!(
        require_ok(Scheduler::next_actions(
            &plan,
            0,
            &residency,
            Some(token_input()),
            None,
        )),
        vec![SchedulerAction::Execute {
            operation_index: 0,
            input: token_input(),
        }]
    );
}

#[test]
fn scheduler_does_not_reissue_preparation_while_a_tier_transition_is_in_progress() {
    let _guard = require_ok(TEST_LOCK.lock());
    let config = SyntheticMoeConfig::tiny();
    let (_directory, index) = checkpoint(&synthetic_names(&config));
    let plan = require_ok(SyntheticMoeAdapter.build_plan(&config, &index));
    let mut residency = ResidencyManager::new(plan.weight_groups().map(|group| group.id()));
    let group = plan.operations()[0]
        .required_weight_groups()
        .next()
        .unwrap_or(WeightGroupId::new(u64::MAX));
    require_ok(residency.apply(group, ResidencyTransition::BeginHostLoad));

    let result = Scheduler::next_actions(&plan, 0, &residency, Some(token_input()), None);

    assert!(matches!(
        result,
        Err(SchedulerError::TierNotReady {
            operation: 0,
            group: blocked_group,
            tier: ResidencyTier::Host,
            state: TierState::Loading,
        }) if blocked_group == group
    ));
}

#[test]
fn synthetic_model_uses_adapter_plan_and_generic_runtime_driver() {
    let _guard = require_ok(TEST_LOCK.lock());
    let config = SyntheticMoeConfig::tiny();
    let (_directory, index) = checkpoint(&synthetic_names(&config));
    let plan = require_ok(SyntheticMoeAdapter.build_plan(&config, &index));
    let runtime = require_ok(host_runtime(plan, index, 0));
    assert!(!require_ok(runtime.next_actions(0, Some(token_input()), None)).is_empty());
}

#[test]
fn runtime_binds_checkpoint_metadata_by_logical_name_not_numeric_id() {
    let _guard = require_ok(TEST_LOCK.lock());
    let (_directory, index) = checkpoint(&["weight".to_owned()]);
    let tensor = TensorSpec::new(TensorId::new(7), "weight", vec![1], StoredDType::F32, None);
    let plan = require_ok(ModelPlan::new(
        "bound-by-name",
        vec![tensor],
        Vec::new(),
        Vec::new(),
    ));

    let runtime = require_ok(host_runtime(plan, index, 0));
    assert_eq!(runtime.plan().tensors().count(), 1);
}

#[test]
fn runtime_rejects_checkpoint_dtype_and_shape_mismatches() {
    let _guard = require_ok(TEST_LOCK.lock());
    let (_directory, dtype_index) = checkpoint(&["weight".to_owned()]);
    let dtype_tensor = TensorSpec::new(
        TensorId::from_name("weight"),
        "weight",
        vec![1],
        StoredDType::F16,
        None,
    );
    let dtype_plan = require_ok(ModelPlan::new(
        "dtype-mismatch",
        vec![dtype_tensor],
        Vec::new(),
        Vec::new(),
    ));
    assert!(matches!(
        host_runtime(dtype_plan, dtype_index, 0),
        Err(RuntimeError::TensorDTypeMismatch { tensor, .. })
            if tensor == TensorId::from_name("weight")
    ));

    let (_directory, shape_index) = checkpoint(&["weight".to_owned()]);
    let shape_tensor = TensorSpec::new(
        TensorId::from_name("weight"),
        "weight",
        vec![2],
        StoredDType::F32,
        None,
    );
    let shape_plan = require_ok(ModelPlan::new(
        "shape-mismatch",
        vec![shape_tensor],
        Vec::new(),
        Vec::new(),
    ));
    assert!(matches!(
        host_runtime(shape_plan, shape_index, 0),
        Err(RuntimeError::TensorShapeMismatch { tensor, .. })
            if tensor == TensorId::from_name("weight")
    ));
}

#[test]
fn capacity_rejection_precedes_checkpoint_io_and_releases_pending_bytes() {
    let _guard = require_ok(TEST_LOCK.lock());
    let (plan, group, _, _) = two_tensor_group_plan();
    let (_directory, path, index) = write_checkpoint(&[
        ("first", "U8", &[2_u64], &[1, 2]),
        ("second", "U8", &[3_u64], &[3, 4, 5]),
    ]);
    let mut runtime = require_ok(host_runtime(plan, index, 4));
    // Truncating the indexed shard makes any actual payload read fail, so a
    // clean capacity refusal proves no read was attempted.
    truncate_to_empty(&path);

    let result = runtime.execute_scheduler_action(SchedulerAction::EnsureHost {
        group,
        operation_index: 0,
        execution: atlas_core::ExecutionContext::new(
            atlas_core::ExecutionTraceId::new(1),
            atlas_core::TokenId::new(0),
            atlas_core::TokenPosition::new(0),
        ),
    });

    assert!(matches!(
        result,
        Err(RuntimeError::InsufficientHostCapacity {
            group: failed_group,
            required: 5,
            available: 4,
        }) if failed_group == group
    ));
    assert_eq!(runtime.host_store().resident_bytes(), 0);
    assert_eq!(runtime.host_store().reserved_bytes(), 0);
    assert!(runtime.host_store().group(group).is_none());
    assert!(matches!(
        runtime.residency_state(group).map(ResidencyState::host),
        Some(TierState::Absent)
    ));
}

#[test]
fn capacity_backpressure_can_be_retried_after_explicit_eviction() {
    let _guard = require_ok(TEST_LOCK.lock());
    let first_tensor = TensorId::from_name("first");
    let second_tensor = TensorId::from_name("second");
    let first_group = WeightGroupId::new(51);
    let second_group = WeightGroupId::new(52);
    let plan = require_ok(ModelPlan::new(
        "capacity-retry",
        vec![
            TensorSpec::new(first_tensor, "first", vec![3], StoredDType::U8, None),
            TensorSpec::new(second_tensor, "second", vec![3], StoredDType::U8, None),
        ],
        vec![
            WeightGroup::new(
                first_group,
                WeightGroupKind::Embedding,
                vec![WeightGroupMember::new(first_tensor, TensorRole::Weight)],
            ),
            WeightGroup::new(
                second_group,
                WeightGroupKind::LanguageModelHead,
                vec![WeightGroupMember::new(second_tensor, TensorRole::Weight)],
            ),
        ],
        Vec::new(),
    ));
    let (_directory, _path, index) = write_checkpoint(&[
        ("first", "U8", &[3_u64], &[1, 2, 3]),
        ("second", "U8", &[3_u64], &[4, 5, 6]),
    ]);
    let mut runtime = require_ok(host_runtime(plan, index, 3));
    require_ok(
        runtime.execute_scheduler_action(SchedulerAction::EnsureHost {
            group: first_group,
            operation_index: 0,
            execution: atlas_core::ExecutionContext::new(
                atlas_core::ExecutionTraceId::new(1),
                atlas_core::TokenId::new(0),
                atlas_core::TokenPosition::new(0),
            ),
        }),
    );

    let refused = runtime.execute_scheduler_action(SchedulerAction::EnsureHost {
        group: second_group,
        operation_index: 0,
        execution: atlas_core::ExecutionContext::new(
            atlas_core::ExecutionTraceId::new(1),
            atlas_core::TokenId::new(0),
            atlas_core::TokenPosition::new(0),
        ),
    });

    assert!(matches!(
        refused,
        Err(RuntimeError::InsufficientHostCapacity {
            group,
            required: 3,
            available: 0,
        }) if group == second_group
    ));
    assert_eq!(
        runtime
            .residency_state(second_group)
            .map(ResidencyState::host),
        Some(TierState::Absent)
    );
    assert_eq!(runtime.host_store().reserved_bytes(), 0);
    require_ok(runtime.evict_host_group(first_group));

    assert_eq!(
        require_ok(
            runtime.execute_scheduler_action(SchedulerAction::EnsureHost {
                group: second_group,
                operation_index: 0,
                execution: atlas_core::ExecutionContext::new(
                    atlas_core::ExecutionTraceId::new(1),
                    atlas_core::TokenId::new(0),
                    atlas_core::TokenPosition::new(0)
                )
            })
        ),
        SchedulerActionOutcome::HostLoaded {
            group: second_group,
            bytes: 3,
        }
    );
    assert_eq!(
        runtime
            .host_store()
            .tensor(second_group, second_tensor)
            .map(|tensor| tensor.bytes()),
        Some(&[4, 5, 6][..])
    );
}

#[test]
fn ensure_host_commits_a_complete_group_before_marking_it_resident() {
    let _guard = require_ok(TEST_LOCK.lock());
    let (plan, group, first, second) = two_tensor_group_plan();
    let (_directory, _path, index) = write_checkpoint(&[
        ("first", "U8", &[2_u64], &[1, 2]),
        ("second", "U8", &[3_u64], &[3, 4, 5]),
    ]);
    let mut runtime = require_ok(host_runtime(plan, index, 5));

    let outcome = require_ok(
        runtime.execute_scheduler_action(SchedulerAction::EnsureHost {
            group,
            operation_index: 0,
            execution: atlas_core::ExecutionContext::new(
                atlas_core::ExecutionTraceId::new(1),
                atlas_core::TokenId::new(0),
                atlas_core::TokenPosition::new(0),
            ),
        }),
    );

    assert_eq!(
        outcome,
        SchedulerActionOutcome::HostLoaded { group, bytes: 5 }
    );
    let stored = match runtime.host_store().group(group) {
        Some(value) => value,
        None => panic!("complete group was not committed"),
    };
    assert_eq!(stored.tensors().count(), 2);
    assert_eq!(
        stored.tensor(first).map(|tensor| tensor.bytes()),
        Some(&[1, 2][..])
    );
    assert_eq!(
        stored.tensor(second).map(|tensor| tensor.bytes()),
        Some(&[3, 4, 5][..])
    );
    assert_eq!(runtime.host_store().resident_bytes(), 5);
    assert_eq!(runtime.host_store().reserved_bytes(), 0);
    assert_eq!(runtime.host_store().capacity().bytes(), 5);
    assert_eq!(
        runtime
            .host_store()
            .tensor(group, first)
            .map(|tensor| tensor.bytes()),
        Some(&[1, 2][..])
    );
    assert_eq!(
        runtime.residency_state(group).map(ResidencyState::host),
        Some(TierState::Resident)
    );
}

#[test]
fn later_tensor_failure_keeps_no_partial_group_and_marks_load_failed() {
    let _guard = require_ok(TEST_LOCK.lock());
    let directory = require_ok(tempfile::tempdir());
    let first_path = directory.path().join("first.safetensors");
    let second_path = directory.path().join("second.safetensors");
    let (_first_directory, _, first_index) =
        write_checkpoint(&[("first", "U8", &[2_u64], &[1, 2])]);
    let first_source = first_index.shards()[0].path();
    require_ok(fs::copy(first_source, &first_path));
    let (_second_directory, _, second_index) =
        write_checkpoint(&[("second", "U8", &[3_u64], &[3, 4, 5])]);
    let second_source = second_index.shards()[0].path();
    require_ok(fs::copy(second_source, &second_path));
    let manifest = directory.path().join("model.safetensors.index.json");
    require_ok(fs::write(
        &manifest,
        r#"{"weight_map":{"first":"first.safetensors","second":"second.safetensors"}}"#,
    ));
    let index = require_ok(CheckpointIndex::open(CheckpointSource::Manifest(manifest)));
    let (plan, group, _, _) = two_tensor_group_plan();
    let mut runtime = require_ok(host_runtime(plan, index, 5));
    truncate_to_empty(&second_path);

    let result = runtime.execute_scheduler_action(SchedulerAction::EnsureHost {
        group,
        operation_index: 0,
        execution: atlas_core::ExecutionContext::new(
            atlas_core::ExecutionTraceId::new(1),
            atlas_core::TokenId::new(0),
            atlas_core::TokenPosition::new(0),
        ),
    });

    assert!(matches!(result, Err(RuntimeError::Checkpoint { .. })));
    assert!(runtime.host_store().group(group).is_none());
    assert_eq!(runtime.host_store().resident_bytes(), 0);
    assert_eq!(runtime.host_store().reserved_bytes(), 0);
    assert!(matches!(
        runtime.residency_state(group).map(ResidencyState::host),
        Some(TierState::Failed(failure))
            if failure == TierFailure::new(ResidencyTier::Host, FailureKind::Load)
    ));
}

#[test]
fn checkpoint_failure_requires_explicit_recovery_before_retry() {
    let _guard = require_ok(TEST_LOCK.lock());
    let (plan, group, _, _) = two_tensor_group_plan();
    let (_directory, path, index) = write_checkpoint(&[
        ("first", "U8", &[2_u64], &[1, 2]),
        ("second", "U8", &[3_u64], &[3, 4, 5]),
    ]);
    let original = require_ok(fs::read(&path));
    let mut runtime = require_ok(host_runtime(plan, index, 5));
    truncate_to_empty(&path);

    assert!(matches!(
        runtime.execute_scheduler_action(SchedulerAction::EnsureHost {
            group,
            operation_index: 0,
            execution: atlas_core::ExecutionContext::new(
                atlas_core::ExecutionTraceId::new(1),
                atlas_core::TokenId::new(0),
                atlas_core::TokenPosition::new(0)
            )
        }),
        Err(RuntimeError::Checkpoint { .. })
    ));
    assert!(matches!(
        runtime.residency_state(group).map(ResidencyState::host),
        Some(TierState::Failed(failure))
            if failure == TierFailure::new(ResidencyTier::Host, FailureKind::Load)
    ));
    assert!(runtime.host_store().group(group).is_none());
    assert_eq!(runtime.host_store().reserved_bytes(), 0);
    require_ok(fs::write(&path, original));

    require_ok(runtime.recover_host_group(group));

    assert_eq!(
        runtime.residency_state(group).map(ResidencyState::host),
        Some(TierState::Absent)
    );
    assert!(matches!(
        require_ok(runtime.execute_scheduler_action(SchedulerAction::EnsureHost { group, operation_index: 0, execution: atlas_core::ExecutionContext::new(atlas_core::ExecutionTraceId::new(1), atlas_core::TokenId::new(0), atlas_core::TokenPosition::new(0)) })),
        SchedulerActionOutcome::HostLoaded { group: loaded, bytes: 5 } if loaded == group
    ));
}

#[test]
fn complete_resident_group_is_a_cache_hit_without_checkpoint_io() {
    let _guard = require_ok(TEST_LOCK.lock());
    let (plan, group, _, _) = two_tensor_group_plan();
    let (_directory, path, index) = write_checkpoint(&[
        ("first", "U8", &[2_u64], &[1, 2]),
        ("second", "U8", &[3_u64], &[3, 4, 5]),
    ]);
    let mut runtime = require_ok(host_runtime(plan, index, 5));
    assert!(matches!(
        require_ok(
            runtime.execute_scheduler_action(SchedulerAction::EnsureHost {
                group,
                operation_index: 0,
                execution: atlas_core::ExecutionContext::new(
                    atlas_core::ExecutionTraceId::new(1),
                    atlas_core::TokenId::new(0),
                    atlas_core::TokenPosition::new(0)
                )
            })
        ),
        SchedulerActionOutcome::HostLoaded { .. }
    ));
    require_ok(fs::remove_file(path));

    assert_eq!(
        require_ok(
            runtime.execute_scheduler_action(SchedulerAction::EnsureHost {
                group,
                operation_index: 0,
                execution: atlas_core::ExecutionContext::new(
                    atlas_core::ExecutionTraceId::new(1),
                    atlas_core::TokenId::new(0),
                    atlas_core::TokenPosition::new(0)
                )
            })
        ),
        SchedulerActionOutcome::HostCacheHit { group, bytes: 5 }
    );
}

#[test]
fn host_eviction_removes_owned_buffers_and_accounting() {
    let _guard = require_ok(TEST_LOCK.lock());
    let (plan, group, _, _) = two_tensor_group_plan();
    let (_directory, _path, index) = write_checkpoint(&[
        ("first", "U8", &[2_u64], &[1, 2]),
        ("second", "U8", &[3_u64], &[3, 4, 5]),
    ]);
    let mut runtime = require_ok(host_runtime(plan, index, 5));
    require_ok(
        runtime.execute_scheduler_action(SchedulerAction::EnsureHost {
            group,
            operation_index: 0,
            execution: atlas_core::ExecutionContext::new(
                atlas_core::ExecutionTraceId::new(1),
                atlas_core::TokenId::new(0),
                atlas_core::TokenPosition::new(0),
            ),
        }),
    );

    let evicted = require_ok(runtime.evict_host_group(group));

    assert_eq!(evicted.bytes(), 5);
    assert!(runtime.host_store().group(group).is_none());
    assert_eq!(runtime.host_store().resident_bytes(), 0);
    assert_eq!(runtime.host_store().reserved_bytes(), 0);
    assert_eq!(
        runtime.residency_state(group).map(ResidencyState::host),
        Some(TierState::Absent)
    );
}

#[test]
fn synthetic_adapter_to_scheduler_action_stages_nonzero_embedding_bytes() {
    let _guard = require_ok(TEST_LOCK.lock());
    let config = SyntheticMoeConfig::tiny();
    let names = synthetic_names(&config);
    let directory = require_ok(tempfile::tempdir());
    let mut header = serde_json::Map::new();
    let mut payload = Vec::new();
    let mut offset = 0_u64;
    let mut embedding_bytes = Vec::new();
    for name in &names {
        let shape = synthetic_fixture_shape(name);
        let byte_len = shape.iter().product::<u64>() * 4;
        let bytes: Vec<u8> = if name == "token_embedding.weight" {
            (0..byte_len).map(|index| (index % 251 + 1) as u8).collect()
        } else {
            vec![0_u8; byte_len as usize]
        };
        let end = offset + byte_len;
        header.insert(
            name.clone(),
            serde_json::json!({"dtype":"F32","shape":shape,"data_offsets":[offset,end]}),
        );
        if name == "token_embedding.weight" {
            embedding_bytes.clone_from(&bytes);
        }
        payload.extend_from_slice(&bytes);
        offset = end;
    }
    let header = require_ok(serde_json::to_vec(&header));
    let mut file = (header.len() as u64).to_le_bytes().to_vec();
    file.extend_from_slice(&header);
    file.extend_from_slice(&payload);
    let path = directory.path().join("synthetic.safetensors");
    require_ok(fs::write(&path, file));
    let index = require_ok(CheckpointIndex::open(CheckpointSource::SingleFile(path)));
    let plan = require_ok(SyntheticMoeAdapter.build_plan(&config, &index));
    let mut runtime = require_ok(host_runtime(plan, index, 512));
    let action = match require_ok(runtime.next_actions(0, Some(token_input()), None))
        .into_iter()
        .next()
    {
        Some(value @ SchedulerAction::EnsureHost { .. }) => value,
        Some(value) => panic!("unexpected first action: {value:?}"),
        None => panic!("scheduler produced no actions"),
    };
    let group = match action {
        SchedulerAction::EnsureHost { group, .. } => group,
        _ => unreachable!(),
    };

    require_ok(runtime.execute_scheduler_action(action));

    let tensor_id = TensorId::from_name("token_embedding.weight");
    let tensor = match runtime
        .host_store()
        .group(group)
        .and_then(|stored| stored.tensor(tensor_id))
    {
        Some(value) => value,
        None => panic!("embedding tensor was not staged"),
    };
    assert_eq!(tensor.tensor_id(), tensor_id);
    assert_eq!(tensor.logical_name(), "token_embedding.weight");
    assert_eq!(tensor.stored_dtype(), StoredDType::F32);
    assert_eq!(tensor.shape(), &[16, 8]);
    assert_eq!(tensor.shard_id().value(), 0);
    assert_eq!(tensor.bytes(), embedding_bytes);
    assert_eq!(
        tensor.absolute_range().end - tensor.absolute_range().start,
        512
    );
}

#[test]
fn execute_rejects_an_unknown_operation_without_changing_residency() {
    let _guard = require_ok(TEST_LOCK.lock());
    let (plan, group, _, _) = two_tensor_group_plan();
    let (_directory, _path, index) = write_checkpoint(&[
        ("first", "U8", &[2_u64], &[1, 2]),
        ("second", "U8", &[3_u64], &[3, 4, 5]),
    ]);
    let mut runtime = require_ok(host_runtime(plan, index, 5));

    assert!(matches!(
        runtime.execute_embedding_scheduler_action(SchedulerAction::Execute {
            operation_index: 0,
            input: token_input(),
        }),
        Err(RuntimeError::Scheduler(SchedulerError::UnknownOperation {
            operation_index: 0
        }))
    ));
    assert_eq!(
        runtime.residency_state(group),
        Some(ResidencyState::new(
            BackingState::Present,
            TierState::Absent,
            TierState::Absent,
        ))
    );
}

#[test]
fn ensure_device_refuses_absent_or_incomplete_host_group() {
    let _guard = require_ok(TEST_LOCK.lock());
    let (plan, group, _, _) = two_tensor_group_plan();
    let (_directory, _path, index) = write_checkpoint(&[
        ("first", "U8", &[2_u64], &[1, 2]),
        ("second", "U8", &[3_u64], &[3, 4, 5]),
    ]);
    let mut runtime = require_ok(reference_runtime(plan, index, 5, 5));
    let probe = runtime.device_memory().probe();

    let result = runtime.execute_scheduler_action(SchedulerAction::EnsureDevice {
        group,
        operation_index: 0,
        execution: atlas_core::ExecutionContext::new(
            atlas_core::ExecutionTraceId::new(1),
            atlas_core::TokenId::new(0),
            atlas_core::TokenPosition::new(0),
        ),
    });

    assert!(matches!(
        result,
        Err(RuntimeError::HostSourceNotReady {
            group: failed_group,
            host: TierState::Absent,
        }) if failed_group == group
    ));
    assert!(operations(&probe).is_empty());
    assert_eq!(
        runtime.residency_state(group).map(ResidencyState::device),
        Some(TierState::Absent)
    );
    assert_eq!(runtime.device_store().reserved_bytes(), 0);
}

#[test]
fn device_capacity_refusal_leaves_absent_and_calls_no_backend_operation() {
    let _guard = require_ok(TEST_LOCK.lock());
    let (plan, group, _, _) = two_tensor_group_plan();
    let (_directory, _path, index) = write_checkpoint(&[
        ("first", "U8", &[2_u64], &[1, 2]),
        ("second", "U8", &[3_u64], &[3, 4, 5]),
    ]);
    let mut runtime = require_ok(reference_runtime(plan, index, 5, 4));
    require_ok(
        runtime.execute_scheduler_action(SchedulerAction::EnsureHost {
            group,
            operation_index: 0,
            execution: atlas_core::ExecutionContext::new(
                atlas_core::ExecutionTraceId::new(1),
                atlas_core::TokenId::new(0),
                atlas_core::TokenPosition::new(0),
            ),
        }),
    );
    let probe = runtime.device_memory().probe();

    let result = runtime.execute_scheduler_action(SchedulerAction::EnsureDevice {
        group,
        operation_index: 0,
        execution: atlas_core::ExecutionContext::new(
            atlas_core::ExecutionTraceId::new(1),
            atlas_core::TokenId::new(0),
            atlas_core::TokenPosition::new(0),
        ),
    });

    assert!(matches!(
        result,
        Err(RuntimeError::InsufficientDeviceCapacity {
            group: failed_group,
            required: 5,
            available: 4,
        }) if failed_group == group
    ));
    assert!(operations(&probe).is_empty());
    assert_eq!(
        runtime.residency_state(group).map(ResidencyState::device),
        Some(TierState::Absent)
    );
    assert_eq!(
        runtime.residency_state(group).map(ResidencyState::host),
        Some(TierState::Resident)
    );
    assert!(runtime.host_store().group(group).is_some());
    assert_eq!(runtime.device_store().reserved_bytes(), 0);
    assert_eq!(runtime.device_store().resident_bytes(), 0);
    assert!(runtime.device_store().group(group).is_none());
}

#[test]
fn begin_device_transfer_precedes_first_allocation() {
    let _guard = require_ok(TEST_LOCK.lock());
    let (plan, group, _, _) = two_tensor_group_plan();
    let (_directory, _path, index) = write_checkpoint(&[
        ("first", "U8", &[2_u64], &[1, 2]),
        ("second", "U8", &[3_u64], &[3, 4, 5]),
    ]);
    let mut runtime = require_ok(faulted_runtime(
        plan,
        index,
        5,
        5,
        ReferenceFaultPlan::new().fail_allocate_on_call(1),
    ));
    require_ok(
        runtime.execute_scheduler_action(SchedulerAction::EnsureHost {
            group,
            operation_index: 0,
            execution: atlas_core::ExecutionContext::new(
                atlas_core::ExecutionTraceId::new(1),
                atlas_core::TokenId::new(0),
                atlas_core::TokenPosition::new(0),
            ),
        }),
    );

    let result = runtime.execute_scheduler_action(SchedulerAction::EnsureDevice {
        group,
        operation_index: 0,
        execution: atlas_core::ExecutionContext::new(
            atlas_core::ExecutionTraceId::new(1),
            atlas_core::TokenId::new(0),
            atlas_core::TokenPosition::new(0),
        ),
    });

    assert!(matches!(result, Err(RuntimeError::DeviceAllocation { .. })));
    // FailDevice(Transfer) is legal only from Loading, so reaching Failed
    // proves BeginDeviceTransfer ran before the first allocation.
    assert!(matches!(
        runtime.residency_state(group).map(ResidencyState::device),
        Some(TierState::Failed(failure))
            if failure == TierFailure::new(ResidencyTier::Device, FailureKind::Transfer)
    ));
    assert_eq!(runtime.device_store().reserved_bytes(), 0);
    assert!(runtime.device_store().group(group).is_none());
}

#[test]
fn device_becomes_resident_only_after_sync_and_atomic_commit() {
    let _guard = require_ok(TEST_LOCK.lock());
    let (plan, group, _, _) = two_tensor_group_plan();
    let (_directory, _path, index) = write_checkpoint(&[
        ("first", "U8", &[2_u64], &[1, 2]),
        ("second", "U8", &[3_u64], &[3, 4, 5]),
    ]);
    let mut runtime = require_ok(reference_runtime(plan, index, 5, 5));
    let probe = runtime.device_memory().probe();
    require_ok(
        runtime.execute_scheduler_action(SchedulerAction::EnsureHost {
            group,
            operation_index: 0,
            execution: atlas_core::ExecutionContext::new(
                atlas_core::ExecutionTraceId::new(1),
                atlas_core::TokenId::new(0),
                atlas_core::TokenPosition::new(0),
            ),
        }),
    );

    let outcome = require_ok(
        runtime.execute_scheduler_action(SchedulerAction::EnsureDevice {
            group,
            operation_index: 0,
            execution: atlas_core::ExecutionContext::new(
                atlas_core::ExecutionTraceId::new(1),
                atlas_core::TokenId::new(0),
                atlas_core::TokenPosition::new(0),
            ),
        }),
    );

    assert_eq!(
        outcome,
        SchedulerActionOutcome::DeviceLoaded { group, bytes: 5 }
    );
    assert_eq!(
        operations(&probe),
        vec![
            DeviceMemoryOperation::Allocate,
            DeviceMemoryOperation::PopulateFromHost,
            DeviceMemoryOperation::Allocate,
            DeviceMemoryOperation::PopulateFromHost,
            DeviceMemoryOperation::Synchronize,
        ]
    );
    assert_eq!(
        runtime.residency_state(group).map(ResidencyState::device),
        Some(TierState::Resident)
    );
    assert_eq!(runtime.device_store().resident_bytes(), 5);
    assert_eq!(runtime.device_store().reserved_bytes(), 0);

    let (plan, group, _, _) = two_tensor_group_plan();
    let (_directory, _path, index) = write_checkpoint(&[
        ("first", "U8", &[2_u64], &[1, 2]),
        ("second", "U8", &[3_u64], &[3, 4, 5]),
    ]);
    let mut unsynchronized = require_ok(faulted_runtime(
        plan,
        index,
        5,
        5,
        ReferenceFaultPlan::new().fail_synchronize_on_call(1),
    ));
    require_ok(
        unsynchronized.execute_scheduler_action(SchedulerAction::EnsureHost {
            group,
            operation_index: 0,
            execution: atlas_core::ExecutionContext::new(
                atlas_core::ExecutionTraceId::new(1),
                atlas_core::TokenId::new(0),
                atlas_core::TokenPosition::new(0),
            ),
        }),
    );

    let result = unsynchronized.execute_scheduler_action(SchedulerAction::EnsureDevice {
        group,
        operation_index: 0,
        execution: atlas_core::ExecutionContext::new(
            atlas_core::ExecutionTraceId::new(1),
            atlas_core::TokenId::new(0),
            atlas_core::TokenPosition::new(0),
        ),
    });

    assert!(matches!(
        result,
        Err(RuntimeError::DeviceSynchronize { .. })
    ));
    assert!(unsynchronized.device_store().group(group).is_none());
    assert_eq!(unsynchronized.device_store().resident_bytes(), 0);
    assert!(matches!(
        unsynchronized
            .residency_state(group)
            .map(ResidencyState::device),
        Some(TierState::Failed(failure))
            if failure == TierFailure::new(ResidencyTier::Device, FailureKind::Transfer)
    ));
}

#[test]
fn complete_device_group_is_zero_work_cache_hit() {
    let _guard = require_ok(TEST_LOCK.lock());
    let (plan, group, _, _) = two_tensor_group_plan();
    let (_directory, _path, index) = write_checkpoint(&[
        ("first", "U8", &[2_u64], &[1, 2]),
        ("second", "U8", &[3_u64], &[3, 4, 5]),
    ]);
    let mut runtime = require_ok(reference_runtime(plan, index, 5, 5));
    let probe = runtime.device_memory().probe();
    require_ok(
        runtime.execute_scheduler_action(SchedulerAction::EnsureHost {
            group,
            operation_index: 0,
            execution: atlas_core::ExecutionContext::new(
                atlas_core::ExecutionTraceId::new(1),
                atlas_core::TokenId::new(0),
                atlas_core::TokenPosition::new(0),
            ),
        }),
    );
    require_ok(
        runtime.execute_scheduler_action(SchedulerAction::EnsureDevice {
            group,
            operation_index: 0,
            execution: atlas_core::ExecutionContext::new(
                atlas_core::ExecutionTraceId::new(1),
                atlas_core::TokenId::new(0),
                atlas_core::TokenPosition::new(0),
            ),
        }),
    );
    let before = operations(&probe);

    let outcome = require_ok(
        runtime.execute_scheduler_action(SchedulerAction::EnsureDevice {
            group,
            operation_index: 0,
            execution: atlas_core::ExecutionContext::new(
                atlas_core::ExecutionTraceId::new(1),
                atlas_core::TokenId::new(0),
                atlas_core::TokenPosition::new(0),
            ),
        }),
    );

    assert_eq!(
        outcome,
        SchedulerActionOutcome::DeviceCacheHit { group, bytes: 5 }
    );
    assert_eq!(operations(&probe), before);
    assert_eq!(runtime.device_store().resident_bytes(), 5);
}

#[test]
fn device_metadata_contains_logical_facts_and_spans_only() {
    let _guard = require_ok(TEST_LOCK.lock());
    let (plan, group, first, second) = two_tensor_group_plan();
    let (_directory, _path, index) = write_checkpoint(&[
        ("first", "U8", &[2_u64], &[1, 2]),
        ("second", "U8", &[3_u64], &[3, 4, 5]),
    ]);
    let mut runtime = require_ok(reference_runtime(plan, index, 5, 5));
    require_ok(
        runtime.execute_scheduler_action(SchedulerAction::EnsureHost {
            group,
            operation_index: 0,
            execution: atlas_core::ExecutionContext::new(
                atlas_core::ExecutionTraceId::new(1),
                atlas_core::TokenId::new(0),
                atlas_core::TokenPosition::new(0),
            ),
        }),
    );
    require_ok(
        runtime.execute_scheduler_action(SchedulerAction::EnsureDevice {
            group,
            operation_index: 0,
            execution: atlas_core::ExecutionContext::new(
                atlas_core::ExecutionTraceId::new(1),
                atlas_core::TokenId::new(0),
                atlas_core::TokenPosition::new(0),
            ),
        }),
    );

    let device_id = runtime.device_memory().device().id();
    let stored = match runtime.device_store().group(group) {
        Some(value) => value,
        None => panic!("device group is not published"),
    };
    assert_eq!(stored.allocations().len(), 2);
    assert_eq!(stored.tensors().count(), 2);
    assert_eq!(stored.allocation_bytes(), 5);
    assert_eq!(stored.tensor_bytes(), 5);

    let buffer = match stored.tensor(first) {
        Some(value) => value,
        None => panic!("first tensor is missing"),
    };
    assert_eq!(buffer.tensor_id(), first);
    assert_eq!(buffer.role(), TensorRole::Weight);
    assert_eq!(buffer.logical_name(), "first");
    assert_eq!(buffer.stored_dtype(), StoredDType::U8);
    assert_eq!(buffer.shape(), &[2]);
    assert_eq!(buffer.byte_len(), 2);
    assert_eq!(buffer.device_id(), device_id);
    assert_eq!(buffer.span().allocation_index(), 0);
    assert_eq!(buffer.span().offset(), 0);
    assert_eq!(buffer.span().length(), 2);

    let auxiliary = match stored.tensor(second) {
        Some(value) => value,
        None => panic!("second tensor is missing"),
    };
    assert_eq!(auxiliary.role(), TensorRole::Auxiliary);
    assert_eq!(auxiliary.span().allocation_index(), 1);
    assert_eq!(auxiliary.span().length(), 3);
}

#[test]
fn device_eviction_releases_allocations_and_capacity_preserving_host() {
    let _guard = require_ok(TEST_LOCK.lock());
    let (plan, group, first, _) = two_tensor_group_plan();
    let (_directory, _path, index) = write_checkpoint(&[
        ("first", "U8", &[2_u64], &[1, 2]),
        ("second", "U8", &[3_u64], &[3, 4, 5]),
    ]);
    let mut runtime = require_ok(reference_runtime(plan, index, 5, 5));
    let probe = runtime.device_memory().probe();
    require_ok(
        runtime.execute_scheduler_action(SchedulerAction::EnsureHost {
            group,
            operation_index: 0,
            execution: atlas_core::ExecutionContext::new(
                atlas_core::ExecutionTraceId::new(1),
                atlas_core::TokenId::new(0),
                atlas_core::TokenPosition::new(0),
            ),
        }),
    );
    require_ok(
        runtime.execute_scheduler_action(SchedulerAction::EnsureDevice {
            group,
            operation_index: 0,
            execution: atlas_core::ExecutionContext::new(
                atlas_core::ExecutionTraceId::new(1),
                atlas_core::TokenId::new(0),
                atlas_core::TokenPosition::new(0),
            ),
        }),
    );

    let evicted = require_ok(runtime.evict_device_group(group));

    assert_eq!(evicted.group(), group);
    assert_eq!(evicted.bytes(), 5);
    assert!(runtime.device_store().group(group).is_none());
    assert_eq!(runtime.device_store().resident_bytes(), 0);
    assert_eq!(runtime.device_store().available_bytes(), 5);
    assert_eq!(completed_releases(&probe), (2, 0));
    assert_eq!(
        runtime.residency_state(group).map(ResidencyState::device),
        Some(TierState::Absent)
    );
    assert_eq!(
        runtime.residency_state(group).map(ResidencyState::host),
        Some(TierState::Resident)
    );
    assert_eq!(runtime.host_store().resident_bytes(), 5);
    assert_eq!(
        runtime
            .host_store()
            .tensor(group, first)
            .map(|tensor| tensor.bytes()),
        Some(&[1, 2][..])
    );
}

#[test]
fn host_eviction_preserves_device_allocations_and_residency() {
    let _guard = require_ok(TEST_LOCK.lock());
    let (plan, group, first, _) = two_tensor_group_plan();
    let (_directory, _path, index) = write_checkpoint(&[
        ("first", "U8", &[2_u64], &[1, 2]),
        ("second", "U8", &[3_u64], &[3, 4, 5]),
    ]);
    let mut runtime = require_ok(reference_runtime(plan, index, 5, 5));
    let probe = runtime.device_memory().probe();
    require_ok(
        runtime.execute_scheduler_action(SchedulerAction::EnsureHost {
            group,
            operation_index: 0,
            execution: atlas_core::ExecutionContext::new(
                atlas_core::ExecutionTraceId::new(1),
                atlas_core::TokenId::new(0),
                atlas_core::TokenPosition::new(0),
            ),
        }),
    );
    require_ok(
        runtime.execute_scheduler_action(SchedulerAction::EnsureDevice {
            group,
            operation_index: 0,
            execution: atlas_core::ExecutionContext::new(
                atlas_core::ExecutionTraceId::new(1),
                atlas_core::TokenId::new(0),
                atlas_core::TokenPosition::new(0),
            ),
        }),
    );

    require_ok(runtime.evict_host_group(group));

    assert_eq!(
        runtime.residency_state(group).map(ResidencyState::host),
        Some(TierState::Absent)
    );
    assert_eq!(
        runtime.residency_state(group).map(ResidencyState::device),
        Some(TierState::Resident)
    );
    assert!(runtime.host_store().group(group).is_none());
    assert_eq!(runtime.host_store().resident_bytes(), 0);
    assert_eq!(completed_releases(&probe), (0, 0));
    assert_eq!(runtime.device_store().resident_bytes(), 5);
    let stored = match runtime.device_store().group(group) {
        Some(value) => value,
        None => panic!("device group was destroyed by host eviction"),
    };
    assert_eq!(stored.allocations().len(), 2);
    assert!(stored.tensor(first).is_some());
}

#[test]
fn device_capacity_evict_then_retry_succeeds() {
    let _guard = require_ok(TEST_LOCK.lock());
    let (plan, first_group, second_group, _, second_tensor) = two_group_plan();
    let (_directory, _path, index) = write_checkpoint(&[
        ("first", "U8", &[3_u64], &[1, 2, 3]),
        ("second", "U8", &[3_u64], &[4, 5, 6]),
    ]);
    let mut runtime = require_ok(reference_runtime(plan, index, 6, 3));
    require_ok(
        runtime.execute_scheduler_action(SchedulerAction::EnsureHost {
            group: first_group,
            operation_index: 0,
            execution: atlas_core::ExecutionContext::new(
                atlas_core::ExecutionTraceId::new(1),
                atlas_core::TokenId::new(0),
                atlas_core::TokenPosition::new(0),
            ),
        }),
    );
    require_ok(
        runtime.execute_scheduler_action(SchedulerAction::EnsureDevice {
            group: first_group,
            operation_index: 0,
            execution: atlas_core::ExecutionContext::new(
                atlas_core::ExecutionTraceId::new(1),
                atlas_core::TokenId::new(0),
                atlas_core::TokenPosition::new(0),
            ),
        }),
    );
    require_ok(
        runtime.execute_scheduler_action(SchedulerAction::EnsureHost {
            group: second_group,
            operation_index: 0,
            execution: atlas_core::ExecutionContext::new(
                atlas_core::ExecutionTraceId::new(1),
                atlas_core::TokenId::new(0),
                atlas_core::TokenPosition::new(0),
            ),
        }),
    );

    let refused = runtime.execute_scheduler_action(SchedulerAction::EnsureDevice {
        group: second_group,
        operation_index: 0,
        execution: atlas_core::ExecutionContext::new(
            atlas_core::ExecutionTraceId::new(1),
            atlas_core::TokenId::new(0),
            atlas_core::TokenPosition::new(0),
        ),
    });

    assert!(matches!(
        refused,
        Err(RuntimeError::InsufficientDeviceCapacity {
            group,
            required: 3,
            available: 0,
        }) if group == second_group
    ));
    assert_eq!(
        runtime
            .residency_state(second_group)
            .map(ResidencyState::device),
        Some(TierState::Absent)
    );

    require_ok(runtime.evict_device_group(first_group));

    assert_eq!(
        require_ok(
            runtime.execute_scheduler_action(SchedulerAction::EnsureDevice {
                group: second_group,
                operation_index: 0,
                execution: atlas_core::ExecutionContext::new(
                    atlas_core::ExecutionTraceId::new(1),
                    atlas_core::TokenId::new(0),
                    atlas_core::TokenPosition::new(0)
                )
            })
        ),
        SchedulerActionOutcome::DeviceLoaded {
            group: second_group,
            bytes: 3,
        }
    );
    let stored = match runtime.device_store().group(second_group) {
        Some(value) => value,
        None => panic!("retried group is not published"),
    };
    let span = match stored.tensor(second_tensor) {
        Some(value) => *value.span(),
        None => panic!("retried tensor is missing"),
    };
    let allocation = match stored.allocations().get(span.allocation_index()) {
        Some(value) => value.allocation(),
        None => panic!("retried allocation is missing"),
    };
    assert_eq!(
        require_ok(runtime.device_memory().read_allocation_bytes(
            allocation,
            span.offset(),
            span.length()
        )),
        vec![4, 5, 6]
    );
}

#[test]
fn synthetic_adapter_to_scheduler_actions_stages_embedding_on_reference_device() {
    let _guard = require_ok(TEST_LOCK.lock());
    let config = SyntheticMoeConfig::tiny();
    let names = synthetic_names(&config);
    let directory = require_ok(tempfile::tempdir());
    let mut header = serde_json::Map::new();
    let mut payload = Vec::new();
    let mut offset = 0_u64;
    let mut embedding_bytes = Vec::new();
    for name in &names {
        let shape = synthetic_fixture_shape(name);
        let byte_len = shape.iter().product::<u64>() * 4;
        // Deterministic non-zero bytes, so a zeroed device buffer cannot pass.
        let bytes: Vec<u8> = (0..byte_len).map(|index| (index % 251 + 1) as u8).collect();
        let end = offset + byte_len;
        header.insert(
            name.clone(),
            serde_json::json!({"dtype":"F32","shape":shape,"data_offsets":[offset,end]}),
        );
        if name == "token_embedding.weight" {
            embedding_bytes.clone_from(&bytes);
        }
        payload.extend_from_slice(&bytes);
        offset = end;
    }
    let header = require_ok(serde_json::to_vec(&header));
    let mut file = (header.len() as u64).to_le_bytes().to_vec();
    file.extend_from_slice(&header);
    file.extend_from_slice(&payload);
    let path = directory.path().join("synthetic.safetensors");
    require_ok(fs::write(&path, file));
    let index = require_ok(CheckpointIndex::open(CheckpointSource::SingleFile(path)));
    let plan = require_ok(SyntheticMoeAdapter.build_plan(&config, &index));
    let mut runtime = require_ok(reference_runtime(plan, index, 512, 512));
    let actions = require_ok(runtime.next_actions(0, Some(token_input()), None));
    let group = match actions.first() {
        Some(SchedulerAction::EnsureHost { group, .. }) => *group,
        Some(value) => panic!("unexpected first action: {value:?}"),
        None => panic!("scheduler produced no actions"),
    };

    require_ok(
        runtime.execute_scheduler_action(SchedulerAction::EnsureHost {
            group,
            operation_index: 0,
            execution: atlas_core::ExecutionContext::new(
                atlas_core::ExecutionTraceId::new(1),
                atlas_core::TokenId::new(0),
                atlas_core::TokenPosition::new(0),
            ),
        }),
    );
    let outcome = require_ok(
        runtime.execute_scheduler_action(SchedulerAction::EnsureDevice {
            group,
            operation_index: 0,
            execution: atlas_core::ExecutionContext::new(
                atlas_core::ExecutionTraceId::new(1),
                atlas_core::TokenId::new(0),
                atlas_core::TokenPosition::new(0),
            ),
        }),
    );

    assert_eq!(
        outcome,
        SchedulerActionOutcome::DeviceLoaded { group, bytes: 512 }
    );
    let tensor_id = TensorId::from_name("token_embedding.weight");
    let device_id = runtime.device_memory().device().id();
    let stored = match runtime.device_store().group(group) {
        Some(value) => value,
        None => panic!("embedding group is not device resident"),
    };
    let buffer = match stored.tensor(tensor_id) {
        Some(value) => value,
        None => panic!("embedding tensor was not staged on the device"),
    };
    assert_eq!(buffer.tensor_id(), tensor_id);
    assert_eq!(buffer.role(), TensorRole::Weight);
    assert_eq!(buffer.logical_name(), "token_embedding.weight");
    assert_eq!(buffer.stored_dtype(), StoredDType::F32);
    assert_eq!(buffer.shape(), &[16, 8]);
    assert_eq!(buffer.byte_len(), 512);
    assert_eq!(buffer.device_id(), device_id);
    let span = *buffer.span();
    assert_eq!(span.allocation_index(), 0);
    assert_eq!(span.offset(), 0);
    assert_eq!(span.length(), 512);

    let allocation = match stored.allocations().get(span.allocation_index()) {
        Some(value) => value.allocation(),
        None => panic!("embedding allocation is missing"),
    };
    assert_eq!(
        require_ok(runtime.device_memory().read_allocation_bytes(
            allocation,
            span.offset(),
            span.length()
        )),
        embedding_bytes
    );

    let execution = require_ok(runtime.execute_embedding_scheduler_action(
        SchedulerAction::Execute {
            operation_index: 0,
            input: token_input(),
        },
    ));
    let activation = match execution {
        SchedulerActionOutcome::Executed {
            operation_index: 0,
            activation,
            logical_dtype: StoredDType::F32,
            shape: [1, 8],
            byte_len: 32,
        } => activation,
        other => panic!("unexpected execution outcome: {other:?}"),
    };
    let activation = match runtime.activation_store().activation(activation) {
        Some(value) => value,
        None => panic!("synthetic activation was not published"),
    };
    let activation_span = activation.span();
    let activation_allocation = match activation
        .allocations()
        .get(activation_span.allocation_index())
    {
        Some(value) => value.allocation(),
        None => panic!("synthetic activation allocation is missing"),
    };
    assert_eq!(
        require_ok(runtime.device_memory().read_allocation_bytes(
            activation_allocation,
            activation_span.offset(),
            activation_span.length(),
        )),
        embedding_bytes[..32]
    );
}

fn assert_device_transfer_failed_cleanly(
    runtime: &Runtime<ReferenceDeviceMemory>,
    group: WeightGroupId,
    host_bytes: u64,
) {
    assert_eq!(
        runtime.residency_state(group).map(ResidencyState::host),
        Some(TierState::Resident)
    );
    assert!(runtime.host_store().group(group).is_some());
    assert_eq!(runtime.host_store().resident_bytes(), host_bytes);
    assert!(runtime.device_store().group(group).is_none());
    assert_eq!(runtime.device_store().resident_bytes(), 0);
    assert_eq!(runtime.device_store().reserved_bytes(), 0);
    assert_eq!(runtime.device_store().reservation_group(), None);
    assert!(matches!(
        runtime.residency_state(group).map(ResidencyState::device),
        Some(TierState::Failed(failure))
            if failure == TierFailure::new(ResidencyTier::Device, FailureKind::Transfer)
    ));
}

fn staged_failure_fixture(
    faults: ReferenceFaultPlan,
) -> (
    tempfile::TempDir,
    Runtime<ReferenceDeviceMemory>,
    WeightGroupId,
) {
    let (plan, group, _, _) = two_tensor_group_plan();
    let (directory, _path, index) = write_checkpoint(&[
        ("first", "U8", &[2_u64], &[1, 2]),
        ("second", "U8", &[3_u64], &[3, 4, 5]),
    ]);
    let mut runtime = require_ok(faulted_runtime(plan, index, 5, 5, faults));
    require_ok(
        runtime.execute_scheduler_action(SchedulerAction::EnsureHost {
            group,
            operation_index: 0,
            execution: atlas_core::ExecutionContext::new(
                atlas_core::ExecutionTraceId::new(1),
                atlas_core::TokenId::new(0),
                atlas_core::TokenPosition::new(0),
            ),
        }),
    );
    (directory, runtime, group)
}

#[test]
fn first_allocation_failure_preserves_host_and_fails_device() {
    let _guard = require_ok(TEST_LOCK.lock());
    let (_directory, mut runtime, group) =
        staged_failure_fixture(ReferenceFaultPlan::new().fail_allocate_on_call(1));
    let probe = runtime.device_memory().probe();

    let result = runtime.execute_scheduler_action(SchedulerAction::EnsureDevice {
        group,
        operation_index: 0,
        execution: atlas_core::ExecutionContext::new(
            atlas_core::ExecutionTraceId::new(1),
            atlas_core::TokenId::new(0),
            atlas_core::TokenPosition::new(0),
        ),
    });

    assert!(matches!(
        result,
        Err(RuntimeError::DeviceAllocation {
            group: failed,
            source: atlas_backends::BackendError::ReferenceMemoryFault {
                operation: DeviceMemoryOperation::Allocate,
                call: 1,
            },
            ..
        }) if failed == group
    ));
    assert_device_transfer_failed_cleanly(&runtime, group, 5);
    assert_eq!(completed_releases(&probe), (0, 0));
}

#[test]
fn later_allocation_failure_releases_all_earlier_allocations_once() {
    let _guard = require_ok(TEST_LOCK.lock());
    let (_directory, mut runtime, group) =
        staged_failure_fixture(ReferenceFaultPlan::new().fail_allocate_on_call(2));
    let probe = runtime.device_memory().probe();

    let result = runtime.execute_scheduler_action(SchedulerAction::EnsureDevice {
        group,
        operation_index: 0,
        execution: atlas_core::ExecutionContext::new(
            atlas_core::ExecutionTraceId::new(1),
            atlas_core::TokenId::new(0),
            atlas_core::TokenPosition::new(0),
        ),
    });

    assert!(matches!(
        result,
        Err(RuntimeError::DeviceAllocation {
            source: atlas_backends::BackendError::ReferenceMemoryFault {
                operation: DeviceMemoryOperation::Allocate,
                call: 2,
            },
            ..
        })
    ));
    assert_device_transfer_failed_cleanly(&runtime, group, 5);
    assert_eq!(completed_releases(&probe), (1, 0));
    for (_, releases) in releases_by_allocation(&probe) {
        assert_eq!(releases, vec![ReleaseKind::Explicit]);
    }
}

#[test]
fn first_copy_failure_releases_its_allocation_once() {
    let _guard = require_ok(TEST_LOCK.lock());
    let (_directory, mut runtime, group) =
        staged_failure_fixture(ReferenceFaultPlan::new().fail_populate_on_call(1));
    let probe = runtime.device_memory().probe();

    let result = runtime.execute_scheduler_action(SchedulerAction::EnsureDevice {
        group,
        operation_index: 0,
        execution: atlas_core::ExecutionContext::new(
            atlas_core::ExecutionTraceId::new(1),
            atlas_core::TokenId::new(0),
            atlas_core::TokenPosition::new(0),
        ),
    });

    assert!(matches!(
        result,
        Err(RuntimeError::DeviceTransfer {
            source: atlas_backends::BackendError::ReferenceMemoryFault {
                operation: DeviceMemoryOperation::PopulateFromHost,
                call: 1,
            },
            ..
        })
    ));
    assert_device_transfer_failed_cleanly(&runtime, group, 5);
    assert_eq!(completed_releases(&probe), (1, 0));
}

#[test]
fn later_copy_failure_releases_all_partial_allocations_once() {
    let _guard = require_ok(TEST_LOCK.lock());
    let (_directory, mut runtime, group) =
        staged_failure_fixture(ReferenceFaultPlan::new().fail_populate_on_call(2));
    let probe = runtime.device_memory().probe();

    let result = runtime.execute_scheduler_action(SchedulerAction::EnsureDevice {
        group,
        operation_index: 0,
        execution: atlas_core::ExecutionContext::new(
            atlas_core::ExecutionTraceId::new(1),
            atlas_core::TokenId::new(0),
            atlas_core::TokenPosition::new(0),
        ),
    });

    assert!(matches!(
        result,
        Err(RuntimeError::DeviceTransfer {
            source: atlas_backends::BackendError::ReferenceMemoryFault {
                operation: DeviceMemoryOperation::PopulateFromHost,
                call: 2,
            },
            ..
        })
    ));
    assert_device_transfer_failed_cleanly(&runtime, group, 5);
    assert_eq!(completed_releases(&probe), (2, 0));
    let grouped = releases_by_allocation(&probe);
    assert_eq!(grouped.len(), 2);
    for (_, releases) in grouped {
        assert_eq!(releases, vec![ReleaseKind::Explicit]);
    }
}

#[test]
fn synchronization_failure_releases_every_staged_allocation_once() {
    let _guard = require_ok(TEST_LOCK.lock());
    let (_directory, mut runtime, group) =
        staged_failure_fixture(ReferenceFaultPlan::new().fail_synchronize_on_call(1));
    let probe = runtime.device_memory().probe();

    let result = runtime.execute_scheduler_action(SchedulerAction::EnsureDevice {
        group,
        operation_index: 0,
        execution: atlas_core::ExecutionContext::new(
            atlas_core::ExecutionTraceId::new(1),
            atlas_core::TokenId::new(0),
            atlas_core::TokenPosition::new(0),
        ),
    });

    assert!(matches!(
        result,
        Err(RuntimeError::DeviceSynchronize { .. })
    ));
    assert_device_transfer_failed_cleanly(&runtime, group, 5);
    assert_eq!(completed_releases(&probe), (2, 0));
    let grouped = releases_by_allocation(&probe);
    assert_eq!(grouped.len(), 2);
    for (_, releases) in grouped {
        assert_eq!(releases, vec![ReleaseKind::Explicit]);
    }
}

#[test]
fn copy_failure_with_release_failure_preserves_both_and_uses_one_fallback() {
    let _guard = require_ok(TEST_LOCK.lock());
    let (_directory, mut runtime, group) = staged_failure_fixture(
        ReferenceFaultPlan::new()
            .fail_populate_on_call(2)
            .fail_release_on_call(1),
    );
    let probe = runtime.device_memory().probe();

    let result = runtime.execute_scheduler_action(SchedulerAction::EnsureDevice {
        group,
        operation_index: 0,
        execution: atlas_core::ExecutionContext::new(
            atlas_core::ExecutionTraceId::new(1),
            atlas_core::TokenId::new(0),
            atlas_core::TokenPosition::new(0),
        ),
    });

    let detail = match result {
        Err(RuntimeError::DeviceCleanup {
            group: failed,
            detail,
        }) if failed == group => detail,
        other => panic!("expected a composite cleanup failure, got {other:?}"),
    };
    assert!(matches!(
        detail.primary(),
        RuntimeError::DeviceTransfer {
            source: atlas_backends::BackendError::ReferenceMemoryFault {
                operation: DeviceMemoryOperation::PopulateFromHost,
                call: 2,
            },
            ..
        }
    ));
    assert!(matches!(
        detail.release(),
        Some(atlas_backends::BackendError::ReferenceMemoryFault {
            operation: DeviceMemoryOperation::Release,
            call: 1,
        })
    ));
    assert_eq!(detail.additional_release_failures(), 0);
    assert!(detail.store().is_none());
    assert!(detail.residency().is_none());

    assert_device_transfer_failed_cleanly(&runtime, group, 5);
    assert_eq!(completed_releases(&probe), (1, 1));
    let grouped = releases_by_allocation(&probe);
    assert_eq!(grouped.len(), 2);
    let mut kinds: Vec<Vec<ReleaseKind>> = grouped.into_values().collect();
    kinds.sort_by_key(|releases| format!("{releases:?}"));
    assert_eq!(
        kinds,
        vec![vec![ReleaseKind::DropFallback], vec![ReleaseKind::Explicit],]
    );
}

#[test]
fn device_failure_requires_explicit_recovery_before_retry() {
    let _guard = require_ok(TEST_LOCK.lock());
    let (_directory, mut runtime, group) =
        staged_failure_fixture(ReferenceFaultPlan::new().fail_allocate_on_call(1));
    assert!(matches!(
        runtime.execute_scheduler_action(SchedulerAction::EnsureDevice {
            group,
            operation_index: 0,
            execution: atlas_core::ExecutionContext::new(
                atlas_core::ExecutionTraceId::new(1),
                atlas_core::TokenId::new(0),
                atlas_core::TokenPosition::new(0)
            )
        }),
        Err(RuntimeError::DeviceAllocation { .. })
    ));

    assert!(matches!(
        runtime.execute_scheduler_action(SchedulerAction::EnsureDevice {
            group,
            operation_index: 0,
            execution: atlas_core::ExecutionContext::new(
                atlas_core::ExecutionTraceId::new(1),
                atlas_core::TokenId::new(0),
                atlas_core::TokenPosition::new(0)
            )
        }),
        Err(RuntimeError::DeviceStateNotReady {
            device: TierState::Failed(_),
            ..
        })
    ));

    require_ok(runtime.recover_device_group(group));

    assert_eq!(
        runtime.residency_state(group).map(ResidencyState::device),
        Some(TierState::Absent)
    );
    assert_eq!(
        require_ok(
            runtime.execute_scheduler_action(SchedulerAction::EnsureDevice {
                group,
                operation_index: 0,
                execution: atlas_core::ExecutionContext::new(
                    atlas_core::ExecutionTraceId::new(1),
                    atlas_core::TokenId::new(0),
                    atlas_core::TokenPosition::new(0)
                )
            })
        ),
        SchedulerActionOutcome::DeviceLoaded { group, bytes: 5 }
    );
}

#[test]
fn device_recovery_rejects_unknown_group() {
    let _guard = require_ok(TEST_LOCK.lock());
    let (_directory, mut runtime, _group) = staged_failure_fixture(ReferenceFaultPlan::new());
    let unknown = WeightGroupId::new(u64::MAX);

    assert!(matches!(
        runtime.recover_device_group(unknown),
        Err(RuntimeError::UnknownWeightGroup { group }) if group == unknown
    ));
}

#[test]
fn device_recovery_rejects_healthy_state() {
    let _guard = require_ok(TEST_LOCK.lock());
    let (_directory, mut runtime, group) = staged_failure_fixture(ReferenceFaultPlan::new());

    assert!(matches!(
        runtime.recover_device_group(group),
        Err(RuntimeError::DeviceStateNotReady {
            device: TierState::Absent,
            ..
        })
    ));

    require_ok(
        runtime.execute_scheduler_action(SchedulerAction::EnsureDevice {
            group,
            operation_index: 0,
            execution: atlas_core::ExecutionContext::new(
                atlas_core::ExecutionTraceId::new(1),
                atlas_core::TokenId::new(0),
                atlas_core::TokenPosition::new(0),
            ),
        }),
    );

    assert!(matches!(
        runtime.recover_device_group(group),
        Err(RuntimeError::DeviceRecoveryStoreMismatch {
            store_present: true,
            ..
        })
    ));
}

#[test]
fn device_eviction_release_failure_preserves_primary_and_uses_drop_fallback() {
    let _guard = require_ok(TEST_LOCK.lock());
    let (_directory, mut runtime, group) =
        staged_failure_fixture(ReferenceFaultPlan::new().fail_release_on_call(1));
    let probe = runtime.device_memory().probe();
    require_ok(
        runtime.execute_scheduler_action(SchedulerAction::EnsureDevice {
            group,
            operation_index: 0,
            execution: atlas_core::ExecutionContext::new(
                atlas_core::ExecutionTraceId::new(1),
                atlas_core::TokenId::new(0),
                atlas_core::TokenPosition::new(0),
            ),
        }),
    );

    let result = runtime.evict_device_group(group);

    assert!(matches!(
        result,
        Err(RuntimeError::DeviceRelease {
            group: failed,
            additional_failures: 0,
            source: atlas_backends::BackendError::ReferenceMemoryFault {
                operation: DeviceMemoryOperation::Release,
                call: 1,
            },
        }) if failed == group
    ));
    assert_eq!(
        runtime.residency_state(group).map(ResidencyState::host),
        Some(TierState::Resident)
    );
    assert!(runtime.host_store().group(group).is_some());
    // The device store no longer publishes a usable group. Resident bytes drop,
    // but the bytes whose physical release is uncertain are quarantined rather
    // than returned to available capacity.
    assert!(runtime.device_store().group(group).is_none());
    assert_eq!(runtime.device_store().resident_bytes(), 0);
    assert_eq!(runtime.device_store().quarantined_bytes(), 2);
    assert_eq!(runtime.device_store().available_bytes(), 3);
    assert!(matches!(
        runtime.residency_state(group).map(ResidencyState::device),
        Some(TierState::Failed(failure))
            if failure == TierFailure::new(ResidencyTier::Device, FailureKind::Eviction)
    ));
    assert_eq!(completed_releases(&probe), (1, 1));

    // Recovery is permitted precisely because no store group or reservation
    // remains outstanding.
    require_ok(runtime.recover_device_group(group));
    assert_eq!(
        runtime.residency_state(group).map(ResidencyState::device),
        Some(TierState::Absent)
    );
}

#[test]
fn runtime_drop_releases_every_live_device_allocation_once() {
    let _guard = require_ok(TEST_LOCK.lock());
    let (_directory, mut runtime, group) = staged_failure_fixture(ReferenceFaultPlan::new());
    let probe = runtime.device_memory().probe();
    require_ok(
        runtime.execute_scheduler_action(SchedulerAction::EnsureDevice {
            group,
            operation_index: 0,
            execution: atlas_core::ExecutionContext::new(
                atlas_core::ExecutionTraceId::new(1),
                atlas_core::TokenId::new(0),
                atlas_core::TokenPosition::new(0),
            ),
        }),
    );
    assert_eq!(completed_releases(&probe), (0, 0));

    drop(runtime);

    assert_eq!(completed_releases(&probe), (2, 0));
    let grouped = releases_by_allocation(&probe);
    assert_eq!(grouped.len(), 2);
    for (_, releases) in grouped {
        assert_eq!(releases, vec![ReleaseKind::Explicit]);
    }
}

#[test]
fn runtime_drop_release_failure_uses_one_fallback() {
    let _guard = require_ok(TEST_LOCK.lock());
    let (_directory, mut runtime, group) =
        staged_failure_fixture(ReferenceFaultPlan::new().fail_release_on_call(1));
    let probe = runtime.device_memory().probe();
    require_ok(
        runtime.execute_scheduler_action(SchedulerAction::EnsureDevice {
            group,
            operation_index: 0,
            execution: atlas_core::ExecutionContext::new(
                atlas_core::ExecutionTraceId::new(1),
                atlas_core::TokenId::new(0),
                atlas_core::TokenPosition::new(0),
            ),
        }),
    );

    drop(runtime);

    assert_eq!(completed_releases(&probe), (1, 1));
    let grouped = releases_by_allocation(&probe);
    assert_eq!(grouped.len(), 2);
    for (_, releases) in grouped {
        assert_eq!(releases.len(), 1);
    }
}

struct CapturedEvent {
    message: String,
    fields: std::collections::BTreeMap<String, String>,
}

#[derive(Default)]
struct FieldVisitor {
    fields: std::collections::BTreeMap<String, String>,
}

impl tracing::field::Visit for FieldVisitor {
    fn record_debug(&mut self, field: &tracing::field::Field, value: &dyn std::fmt::Debug) {
        self.fields
            .insert(field.name().to_owned(), format!("{value:?}"));
    }

    fn record_str(&mut self, field: &tracing::field::Field, value: &str) {
        self.fields
            .insert(field.name().to_owned(), value.to_owned());
    }

    fn record_u64(&mut self, field: &tracing::field::Field, value: u64) {
        self.fields
            .insert(field.name().to_owned(), value.to_string());
    }
}

#[derive(Clone)]
struct CaptureLayer {
    sink: std::sync::Arc<std::sync::Mutex<Vec<CapturedEvent>>>,
}

impl<S: tracing::Subscriber> tracing_subscriber::Layer<S> for CaptureLayer {
    fn on_event(
        &self,
        event: &tracing::Event<'_>,
        _context: tracing_subscriber::layer::Context<'_, S>,
    ) {
        let mut visitor = FieldVisitor::default();
        event.record(&mut visitor);
        let message: String = visitor.fields.remove("message").unwrap_or_default();
        match self.sink.lock() {
            Ok(mut events) => events.push(CapturedEvent {
                message,
                fields: visitor.fields,
            }),
            Err(error) => panic!("diagnostic capture is poisoned: {error:?}"),
        }
    }
}

fn capture_diagnostics<T>(body: impl FnOnce() -> T) -> (T, Vec<CapturedEvent>) {
    use tracing_subscriber::layer::SubscriberExt;

    let sink = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
    let layer = CaptureLayer {
        sink: std::sync::Arc::clone(&sink),
    };
    let subscriber = tracing_subscriber::registry().with(layer);
    let value = tracing::subscriber::with_default(subscriber, body);
    let events = match std::sync::Arc::try_unwrap(sink) {
        Ok(mutex) => match mutex.into_inner() {
            Ok(events) => events,
            Err(error) => panic!("diagnostic capture is poisoned: {error:?}"),
        },
        Err(_) => panic!("diagnostic capture outlived its subscriber"),
    };
    (value, events)
}

fn find_event<'a>(events: &'a [CapturedEvent], message: &str) -> &'a CapturedEvent {
    match events.iter().find(|event| event.message == message) {
        Some(value) => value,
        None => {
            let seen: Vec<&str> = events.iter().map(|event| event.message.as_str()).collect();
            panic!("no event named {message:?}; captured {seen:?}")
        }
    }
}

fn field<'a>(event: &'a CapturedEvent, name: &str) -> &'a str {
    match event.fields.get(name) {
        Some(value) => value.as_str(),
        None => {
            let seen: Vec<&String> = event.fields.keys().collect();
            panic!(
                "event {:?} has no field {name:?}; has {seen:?}",
                event.message
            )
        }
    }
}

#[test]
fn device_staging_observation_reports_identity_bytes_result_and_elapsed_time() {
    let _guard = require_ok(TEST_LOCK.lock());
    let (plan, group, _, _) = two_tensor_group_plan();
    let (_directory, _path, index) = write_checkpoint(&[
        ("first", "U8", &[2_u64], &[1, 2]),
        ("second", "U8", &[3_u64], &[3, 4, 5]),
    ]);
    let mut runtime = require_ok(reference_runtime(plan, index, 5, 5));
    require_ok(
        runtime.execute_scheduler_action(SchedulerAction::EnsureHost {
            group,
            operation_index: 0,
            execution: atlas_core::ExecutionContext::new(
                atlas_core::ExecutionTraceId::new(1),
                atlas_core::TokenId::new(0),
                atlas_core::TokenPosition::new(0),
            ),
        }),
    );

    let (outcome, events) = capture_diagnostics(|| {
        runtime.execute_scheduler_action(SchedulerAction::EnsureDevice {
            group,
            operation_index: 0,
            execution: atlas_core::ExecutionContext::new(
                atlas_core::ExecutionTraceId::new(1),
                atlas_core::TokenId::new(0),
                atlas_core::TokenPosition::new(0),
            ),
        })
    });

    assert_eq!(
        require_ok(outcome),
        SchedulerActionOutcome::DeviceLoaded { group, bytes: 5 }
    );
    let completed = find_event(&events, "completed device weight-group transfer");
    assert_eq!(field(completed, "group_id"), group.value().to_string());
    assert_eq!(field(completed, "transferred_bytes"), "5");
    assert_eq!(field(completed, "resident_bytes"), "5");
    assert_eq!(field(completed, "cache_result"), "miss");
    assert_eq!(field(completed, "capacity_result"), "accepted");
    assert_eq!(field(completed, "backend_kind"), "cpu");
    assert_eq!(field(completed, "device_ordinal"), "0");
    assert_eq!(field(completed, "transfer_result"), "completed");
    // Timing is evidence, not a threshold: it only has to be present and
    // parseable.
    let elapsed = field(completed, "elapsed_microseconds");
    match elapsed.parse::<u64>() {
        Ok(_) => {}
        Err(error) => panic!("elapsed_microseconds {elapsed:?} is not a number: {error:?}"),
    }

    let staged = events
        .iter()
        .filter(|event| event.message == "staged device tensor")
        .count();
    assert_eq!(staged, 2);
}

#[test]
fn device_capacity_refusal_observation_reports_refused_capacity() {
    let _guard = require_ok(TEST_LOCK.lock());
    let (plan, group, _, _) = two_tensor_group_plan();
    let (_directory, _path, index) = write_checkpoint(&[
        ("first", "U8", &[2_u64], &[1, 2]),
        ("second", "U8", &[3_u64], &[3, 4, 5]),
    ]);
    let mut runtime = require_ok(reference_runtime(plan, index, 5, 4));
    require_ok(
        runtime.execute_scheduler_action(SchedulerAction::EnsureHost {
            group,
            operation_index: 0,
            execution: atlas_core::ExecutionContext::new(
                atlas_core::ExecutionTraceId::new(1),
                atlas_core::TokenId::new(0),
                atlas_core::TokenPosition::new(0),
            ),
        }),
    );

    let (result, events) = capture_diagnostics(|| {
        runtime.execute_scheduler_action(SchedulerAction::EnsureDevice {
            group,
            operation_index: 0,
            execution: atlas_core::ExecutionContext::new(
                atlas_core::ExecutionTraceId::new(1),
                atlas_core::TokenId::new(0),
                atlas_core::TokenPosition::new(0),
            ),
        })
    });

    assert!(matches!(
        result,
        Err(RuntimeError::InsufficientDeviceCapacity { .. })
    ));
    let refused = find_event(&events, "device weight-group capacity refused");
    assert_eq!(field(refused, "group_id"), group.value().to_string());
    assert_eq!(field(refused, "capacity_result"), "refused");
    assert_eq!(field(refused, "requested_bytes"), "5");
    assert_eq!(field(refused, "available_bytes"), "4");
}

#[test]
fn failed_device_release_quarantines_capacity_and_refuses_reuse() {
    let _guard = require_ok(TEST_LOCK.lock());
    let (plan, first_group, second_group, _, _) = two_group_plan();
    let (_directory, _path, index) = write_checkpoint(&[
        ("first", "U8", &[3_u64], &[1, 2, 3]),
        ("second", "U8", &[3_u64], &[4, 5, 6]),
    ]);
    let mut runtime = require_ok(faulted_runtime(
        plan,
        index,
        6,
        3,
        ReferenceFaultPlan::new().fail_release_on_call(1),
    ));
    require_ok(
        runtime.execute_scheduler_action(SchedulerAction::EnsureHost {
            group: first_group,
            operation_index: 0,
            execution: atlas_core::ExecutionContext::new(
                atlas_core::ExecutionTraceId::new(1),
                atlas_core::TokenId::new(0),
                atlas_core::TokenPosition::new(0),
            ),
        }),
    );
    require_ok(
        runtime.execute_scheduler_action(SchedulerAction::EnsureDevice {
            group: first_group,
            operation_index: 0,
            execution: atlas_core::ExecutionContext::new(
                atlas_core::ExecutionTraceId::new(1),
                atlas_core::TokenId::new(0),
                atlas_core::TokenPosition::new(0),
            ),
        }),
    );
    assert_eq!(runtime.device_store().resident_bytes(), 3);

    let result = runtime.evict_device_group(first_group);

    assert!(matches!(result, Err(RuntimeError::DeviceRelease { .. })));
    // The explicit release failed, so the physical fate of these bytes is
    // unknown. They are withheld even though the reference Drop fallback did
    // succeed: correctness must not depend on that unobservable result.
    assert_eq!(runtime.device_store().quarantined_bytes(), 3);
    assert_eq!(runtime.device_store().resident_bytes(), 0);
    assert_eq!(runtime.device_store().available_bytes(), 0);

    // Recovering the residency tier is still legitimate, but it must not hand
    // the uncertain bytes back to a new allocation.
    require_ok(runtime.recover_device_group(first_group));
    require_ok(
        runtime.execute_scheduler_action(SchedulerAction::EnsureHost {
            group: second_group,
            operation_index: 0,
            execution: atlas_core::ExecutionContext::new(
                atlas_core::ExecutionTraceId::new(1),
                atlas_core::TokenId::new(0),
                atlas_core::TokenPosition::new(0),
            ),
        }),
    );

    let refused = runtime.execute_scheduler_action(SchedulerAction::EnsureDevice {
        group: second_group,
        operation_index: 0,
        execution: atlas_core::ExecutionContext::new(
            atlas_core::ExecutionTraceId::new(1),
            atlas_core::TokenId::new(0),
            atlas_core::TokenPosition::new(0),
        ),
    });

    assert!(matches!(
        refused,
        Err(RuntimeError::InsufficientDeviceCapacity {
            group,
            required: 3,
            available: 0,
        }) if group == second_group
    ));
    assert!(runtime.device_store().group(second_group).is_none());
}

#[test]
fn failed_staging_release_quarantines_capacity() {
    let _guard = require_ok(TEST_LOCK.lock());
    let (_directory, mut runtime, group) = staged_failure_fixture(
        ReferenceFaultPlan::new()
            .fail_populate_on_call(2)
            .fail_release_on_call(1),
    );

    let result = runtime.execute_scheduler_action(SchedulerAction::EnsureDevice {
        group,
        operation_index: 0,
        execution: atlas_core::ExecutionContext::new(
            atlas_core::ExecutionTraceId::new(1),
            atlas_core::TokenId::new(0),
            atlas_core::TokenPosition::new(0),
        ),
    });

    assert!(matches!(result, Err(RuntimeError::DeviceCleanup { .. })));
    assert_eq!(runtime.device_store().quarantined_bytes(), 2);
    assert_eq!(runtime.device_store().reserved_bytes(), 0);
    assert_eq!(runtime.device_store().resident_bytes(), 0);
    assert_eq!(runtime.device_store().available_bytes(), 3);
}
