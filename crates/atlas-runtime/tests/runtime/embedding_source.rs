use atlas_testkit::deepseek_adapter_fixture as adapter_fixture;
use atlas_testkit::latent_fixture as fixture;

use atlas_backend_cpu::ReferenceDeviceMemory;
use atlas_core::{
    ActivationId, ExecutionContext, ExecutionTraceId, OperationKind, TokenId, TokenPosition,
    WeightGroupId,
};
use atlas_models::{
    ModelAdapter,
    synthetic::{SyntheticMoeAdapter, SyntheticMoeConfig},
};
use atlas_runtime::{
    ActivationStoreCapacity, DeviceStoreCapacity, EmbeddingSource, GenerationOutcome,
    GenerationRequest, HostStoreCapacity, KvCacheStoreCapacity, OperationInput, Runtime,
    RuntimeDeviceCapacity, RuntimeError, SchedulerAction, SchedulerActionOutcome,
    StageSynchronization, TierState, WeightEvictionPolicy,
};
use atlas_testkit::forward_fixture::build_synthetic_checkpoint;
use fixture::ok;

const SEED: u64 = 0x5eed_adab;
const AMPLE: u64 = 1 << 26;

fn adapter_runtime(
    t: &adapter_fixture::AdapterTiny,
    source: EmbeddingSource,
    policy: WeightEvictionPolicy,
    synchronization: StageSynchronization,
) -> Runtime<ReferenceDeviceMemory> {
    let index = t.index();
    let plan = t.plan(&index);
    let capacity = ok(ok(RuntimeDeviceCapacity::new(
        DeviceStoreCapacity::new(AMPLE),
        ActivationStoreCapacity::new(1 << 20),
    ))
    .with_kv_caches(KvCacheStoreCapacity::new(1 << 20)));
    ok(Runtime::new(
        plan,
        index,
        HostStoreCapacity::new(AMPLE),
        capacity,
        ReferenceDeviceMemory::with_reported_capacity(1 << 28),
    ))
    .with_weight_eviction(policy)
    .with_stage_synchronization(synchronization)
    .with_embedding_source(source)
}

fn generate(runtime: &mut Runtime<ReferenceDeviceMemory>) -> GenerationOutcome {
    ok(runtime.generate(
        GenerationRequest::new(
            ExecutionTraceId::new(6291),
            TokenId::new(3),
            TokenPosition::new(0),
            6,
        )
        .with_logits_digests(true),
    ))
}

fn digests(outcome: &GenerationOutcome) -> Vec<(u64, Option<u64>)> {
    outcome
        .steps()
        .iter()
        .map(|step| (step.selected_token().value(), step.logits_digest()))
        .collect()
}

fn embedding_group(runtime: &Runtime<ReferenceDeviceMemory>) -> WeightGroupId {
    let operation = runtime
        .plan()
        .operations()
        .iter()
        .find(|operation| operation.kind() == &OperationKind::Embedding);
    match operation.and_then(|operation| operation.required_weight_groups().next()) {
        Some(group) => group,
        None => panic!("plan has no embedding group"),
    }
}

#[test]
fn checkpoint_rows_generate_what_the_device_table_generates() {
    let t = adapter_fixture::adapter_tiny(SEED);
    for policy in [
        WeightEvictionPolicy::Refuse,
        WeightEvictionPolicy::DecayedFrequency,
    ] {
        let mut table = adapter_runtime(
            &t,
            EmbeddingSource::DeviceTable,
            policy,
            StageSynchronization::PerStage,
        );
        let expected = generate(&mut table);
        let mut rows = adapter_runtime(
            &t,
            EmbeddingSource::CheckpointRow,
            policy,
            StageSynchronization::PerStage,
        );
        let actual = generate(&mut rows);
        assert_eq!(actual.tokens(), expected.tokens());
        assert_eq!(digests(&actual), digests(&expected));
    }
}

#[test]
fn deferred_synchronization_equals_per_stage_under_checkpoint_rows() {
    let t = adapter_fixture::adapter_tiny(SEED);
    let policy = WeightEvictionPolicy::DecayedFrequency;
    let mut per_stage = adapter_runtime(
        &t,
        EmbeddingSource::CheckpointRow,
        policy,
        StageSynchronization::PerStage,
    );
    let expected = generate(&mut per_stage);
    let mut deferred = adapter_runtime(
        &t,
        EmbeddingSource::CheckpointRow,
        policy,
        StageSynchronization::Deferred {
            experts: true,
            rest: true,
        },
    );
    let actual = generate(&mut deferred);
    assert_eq!(actual.tokens(), expected.tokens());
    assert_eq!(digests(&actual), digests(&expected));
}

#[test]
fn the_embedding_group_is_never_loaded_under_checkpoint_rows() {
    let t = adapter_fixture::adapter_tiny(SEED);
    let mut runtime = adapter_runtime(
        &t,
        EmbeddingSource::CheckpointRow,
        WeightEvictionPolicy::Refuse,
        StageSynchronization::PerStage,
    );
    let group = embedding_group(&runtime);
    let preload = ok(runtime.preload_required_weights());
    let mut table = adapter_runtime(
        &t,
        EmbeddingSource::DeviceTable,
        WeightEvictionPolicy::Refuse,
        StageSynchronization::PerStage,
    );
    let table_preload = ok(table.preload_required_weights());
    assert_eq!(preload.groups + 1, table_preload.groups);
    assert!(preload.checkpoint_bytes < table_preload.checkpoint_bytes);
    generate(&mut runtime);
    let state = match runtime.residency_state(group) {
        Some(value) => value,
        None => panic!("embedding group is unknown"),
    };
    assert_eq!(state.host(), TierState::Absent);
    assert_eq!(state.device(), TierState::Absent);
    assert!(runtime.host_store().group(group).is_none());
    assert!(runtime.device_store().group(group).is_none());
}

fn synthetic_runtime(
    source: EmbeddingSource,
) -> (tempfile::TempDir, Runtime<ReferenceDeviceMemory>) {
    let config = SyntheticMoeConfig::tiny();
    let (directory, checkpoint, _) = build_synthetic_checkpoint(&config);
    let plan = ok(SyntheticMoeAdapter.build_plan(&config, &checkpoint));
    let runtime = ok(Runtime::new(
        plan,
        checkpoint,
        HostStoreCapacity::new(65536),
        ok(RuntimeDeviceCapacity::new(
            DeviceStoreCapacity::new(65536),
            ActivationStoreCapacity::new(256),
        )),
        ReferenceDeviceMemory::with_reported_capacity(131_072),
    ))
    .with_embedding_source(source);
    (directory, runtime)
}

fn lookup(
    runtime: &mut Runtime<ReferenceDeviceMemory>,
    token: u64,
) -> Result<Vec<u8>, RuntimeError> {
    let input = OperationInput::Token {
        execution: ExecutionContext::new(
            ExecutionTraceId::new(6204),
            TokenId::new(token),
            TokenPosition::new(0),
        ),
    };
    let mut activation: Option<ActivationId> = None;
    for action in ok(runtime.next_actions(0, Some(input), None)) {
        match action {
            SchedulerAction::Execute { .. } => {
                match runtime.execute_embedding_scheduler_action(action) {
                    Ok(SchedulerActionOutcome::Executed { activation: id, .. }) => {
                        activation = Some(id);
                    }
                    Ok(other) => panic!("unexpected outcome: {other:?}"),
                    Err(error) => return Err(error),
                }
            }
            other => {
                ok(runtime.execute_scheduler_action(other));
            }
        }
    }
    let id = match activation {
        Some(value) => value,
        None => panic!("no execute action was produced"),
    };
    let stored = match runtime.activation_store().activation(id) {
        Some(value) => value,
        None => panic!("activation is not resident"),
    };
    let span = stored.span();
    let bytes = ok(runtime.device_memory().read_allocation_bytes(
        stored.allocations()[span.allocation_index()].allocation(),
        span.offset(),
        span.length(),
    ));
    ok(runtime.evict_activation(id));
    Ok(bytes)
}

#[test]
fn consecutive_tokens_each_get_their_own_row() {
    let (_table_directory, mut table) = synthetic_runtime(EmbeddingSource::DeviceTable);
    let (_row_directory, mut rows) = synthetic_runtime(EmbeddingSource::CheckpointRow);
    let mut seen = Vec::new();
    for token in [3_u64, 0, 7, 3, 1, 1, 5] {
        let expected = ok(lookup(&mut table, token));
        let actual = ok(lookup(&mut rows, token));
        assert_eq!(actual, expected, "token {token}");
        seen.push(actual);
    }
    assert_ne!(seen[0], seen[1]);
    assert_eq!(seen[0], seen[3]);
}

#[test]
fn an_out_of_vocabulary_token_is_refused_as_before() {
    let (_directory, mut rows) = synthetic_runtime(EmbeddingSource::CheckpointRow);
    let vocabulary = u64::from(SyntheticMoeConfig::tiny().vocabulary_size());
    for token in [vocabulary, vocabulary + 1, u64::MAX] {
        match lookup(&mut rows, token) {
            Err(RuntimeError::EmbeddingTokenOutOfBounds { token: refused, .. }) => {
                assert_eq!(refused.value(), token);
            }
            other => panic!("expected out-of-vocabulary refusal, got {other:?}"),
        }
    }
    assert!(!ok(lookup(&mut rows, 0)).is_empty());
}
