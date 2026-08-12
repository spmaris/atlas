use std::fs;

use atlas_checkpoint::{CheckpointIndex, CheckpointSource};
use atlas_core::{ModelPlan, StoredDType, TensorId, TensorSpec, WeightGroupId};
use atlas_models::{
    ModelAdapter,
    synthetic::{SyntheticMoeAdapter, SyntheticMoeConfig},
};
use atlas_runtime::{
    BackingState, FailureKind, ResidencyManager, ResidencyState, ResidencyTier,
    ResidencyTransition, RoutingDecision, Runtime, RuntimeError, Scheduler, SchedulerAction,
    SchedulerError, TierFailure, TierState,
};

fn require_ok<T, E: std::fmt::Debug>(result: Result<T, E>) -> T {
    match result {
        Ok(value) => value,
        Err(error) => panic!("unexpected error: {error:?}"),
    }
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
    } else if name.ends_with("attention.weight") || name.contains(".experts.") {
        vec![8, 8]
    } else if name == "final_norm.weight" {
        vec![8]
    } else {
        vec![1]
    }
}

fn synthetic_names(config: &SyntheticMoeConfig) -> Vec<String> {
    let mut names = vec!["token_embedding.weight".to_owned()];
    for layer in 0..config.layers() {
        names.push(format!("layers.{layer}.attention.weight"));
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

#[test]
fn device_loading_preserves_the_independent_host_resident_state() {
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
    let config = SyntheticMoeConfig::tiny();
    let (_directory, index) = checkpoint(&synthetic_names(&config));
    let plan = require_ok(SyntheticMoeAdapter.build_plan(&config, &index));
    let operation_index = plan
        .operations()
        .iter()
        .position(|operation| operation.routed_weight_groups().is_some())
        .unwrap_or(usize::MAX);
    let residency = ResidencyManager::new(plan.weight_groups().map(|group| group.id()));

    let result = Scheduler::next_actions(&plan, operation_index, &residency, None);

    assert!(matches!(
        result,
        Err(SchedulerError::MissingRoutingDecision { operation }) if operation == operation_index
    ));
}

#[test]
fn scheduler_validates_routing_membership_uniqueness_and_limit() {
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
    let too_many = RoutingDecision::new(too_many_groups);
    assert!(matches!(
        Scheduler::next_actions(&plan, operation_index, &residency, Some(&too_many)),
        Err(SchedulerError::TooManyRoutedGroups { operation, .. })
            if operation == operation_index
    ));
    let duplicate = RoutingDecision::new(vec![first, first]);
    assert!(matches!(
        Scheduler::next_actions(&plan, operation_index, &residency, Some(&duplicate)),
        Err(SchedulerError::DuplicateRoutedGroup { group, .. }) if group == first
    ));
    let unknown = WeightGroupId::new(u64::MAX);
    let invalid = RoutingDecision::new(vec![unknown]);
    assert!(matches!(
        Scheduler::next_actions(&plan, operation_index, &residency, Some(&invalid)),
        Err(SchedulerError::GroupNotRoutedCandidate { group, .. }) if group == unknown
    ));
}

#[test]
fn scheduler_only_prepares_missing_residency_then_executes() {
    let config = SyntheticMoeConfig::tiny();
    let (_directory, index) = checkpoint(&synthetic_names(&config));
    let plan = require_ok(SyntheticMoeAdapter.build_plan(&config, &index));
    let mut residency = ResidencyManager::new(plan.weight_groups().map(|group| group.id()));
    let group = plan.operations()[0]
        .required_weight_groups()
        .next()
        .unwrap_or(WeightGroupId::new(u64::MAX));

    assert_eq!(
        require_ok(Scheduler::next_actions(&plan, 0, &residency, None)),
        vec![
            SchedulerAction::EnsureHost { group },
            SchedulerAction::EnsureDevice { group },
            SchedulerAction::Execute { operation_index: 0 },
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
        require_ok(Scheduler::next_actions(&plan, 0, &residency, None)),
        vec![SchedulerAction::Execute { operation_index: 0 }]
    );
}

#[test]
fn scheduler_does_not_reissue_preparation_while_a_tier_transition_is_in_progress() {
    let config = SyntheticMoeConfig::tiny();
    let (_directory, index) = checkpoint(&synthetic_names(&config));
    let plan = require_ok(SyntheticMoeAdapter.build_plan(&config, &index));
    let mut residency = ResidencyManager::new(plan.weight_groups().map(|group| group.id()));
    let group = plan.operations()[0]
        .required_weight_groups()
        .next()
        .unwrap_or(WeightGroupId::new(u64::MAX));
    require_ok(residency.apply(group, ResidencyTransition::BeginHostLoad));

    let result = Scheduler::next_actions(&plan, 0, &residency, None);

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
    let config = SyntheticMoeConfig::tiny();
    let (_directory, index) = checkpoint(&synthetic_names(&config));
    let plan = require_ok(SyntheticMoeAdapter.build_plan(&config, &index));
    let runtime = require_ok(Runtime::new(plan, index));
    assert!(!require_ok(runtime.next_actions(0, None)).is_empty());
}

#[test]
fn runtime_binds_checkpoint_metadata_by_logical_name_not_numeric_id() {
    let (_directory, index) = checkpoint(&["weight".to_owned()]);
    let tensor = TensorSpec::new(TensorId::new(7), "weight", vec![1], StoredDType::F32, None);
    let plan = require_ok(ModelPlan::new(
        "bound-by-name",
        vec![tensor],
        Vec::new(),
        Vec::new(),
    ));

    let runtime = require_ok(Runtime::new(plan, index));
    assert_eq!(runtime.plan().tensors().count(), 1);
}

#[test]
fn runtime_rejects_checkpoint_dtype_and_shape_mismatches() {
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
        Runtime::new(dtype_plan, dtype_index),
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
        Runtime::new(shape_plan, shape_index),
        Err(RuntimeError::TensorShapeMismatch { tensor, .. })
            if tensor == TensorId::from_name("weight")
    ));
}
