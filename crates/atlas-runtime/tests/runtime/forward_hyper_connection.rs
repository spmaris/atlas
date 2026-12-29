#![allow(
    dead_code,
    reason = "shared support files are included whole; this target uses a subset"
)]

use atlas_backend::{
    DeviceMemoryBackend, EmbeddingExecutionBackend, HyperConnectionExecutionBackend,
    LinearExecutionBackend, MultiplyExecutionBackend, PackedF4ExecutionBackend,
    ResidualExecutionBackend, RmsNormalizationExecutionBackend, RotaryExecutionBackend,
    RouterScoreReadbackBackend, ScaleExecutionBackend, SiluExecutionBackend,
    SingleTokenAttentionExecutionBackend,
};
use atlas_backend_cpu::ReferenceDeviceMemory;
use atlas_checkpoint::CheckpointIndex;
use atlas_core::{
    ActivationId, ExecutionContext, ExecutionTraceId, ModelPlan, OperationKind, TokenId,
    TokenPosition,
};
use atlas_models::{
    ModelAdapter,
    synthetic::{SyntheticMoeAdapter, SyntheticMoeConfig},
};
use atlas_runtime::{
    ActivationStoreCapacity, DeviceStoreCapacity, HostStoreCapacity, OperationInput, Runtime,
    RuntimeDeviceCapacity, RuntimeError, SchedulerActionOutcome, TokenExecution, select_next_token,
};

use atlas_testkit::ok;

use atlas_testkit::hc_fixture as hc;
include!("support/forward_oracle.rs");

fn context() -> ExecutionContext {
    ExecutionContext::new(
        ExecutionTraceId::new(6240),
        TokenId::new(3),
        TokenPosition::new(0),
    )
}

fn runtime_with(
    plan: ModelPlan,
    checkpoint: CheckpointIndex,
    activation_bytes: u64,
) -> Runtime<ReferenceDeviceMemory> {
    ok(Runtime::new(
        plan,
        checkpoint,
        HostStoreCapacity::new(1 << 20),
        ok(RuntimeDeviceCapacity::new(
            DeviceStoreCapacity::new(1 << 20),
            ActivationStoreCapacity::new(activation_bytes),
        )),
        ReferenceDeviceMemory::with_reported_capacity(1 << 22),
    ))
}

fn hc_runtime(
    activation_bytes: u64,
) -> (
    tempfile::TempDir,
    Runtime<ReferenceDeviceMemory>,
    std::collections::BTreeMap<String, Vec<f32>>,
) {
    let config = SyntheticMoeConfig::tiny();
    let (dir, checkpoint, weights) = hc::build_hc_checkpoint(&config);
    let plan = hc::build_hc_plan(&config, &checkpoint);
    (
        dir,
        runtime_with(plan, checkpoint, activation_bytes),
        weights,
    )
}

fn read(runtime: &Runtime<ReferenceDeviceMemory>, id: ActivationId) -> Vec<f32> {
    let activation = runtime.activation_store().activation(id).expect("resident");
    let span = activation.span();
    let bytes = ok(runtime.device_memory().read_allocation_bytes(
        activation.allocations()[span.allocation_index()].allocation(),
        span.offset(),
        span.length(),
    ));
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
        .collect()
}

fn same_bits(stage: &str, actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len(), "{stage} length");
    for (index, (a, e)) in actual.iter().zip(expected).enumerate() {
        assert_eq!(a.to_bits(), e.to_bits(), "{stage}[{index}]: {a} vs {e}");
    }
}

type SiteTrace = (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>);

#[derive(Default)]
struct StageTrace {
    embedding: Vec<f32>,
    sites: Vec<SiteTrace>,
    collapsed: Vec<f32>,
    final_norm: Vec<f32>,
    logits: Vec<f32>,
}

fn execute_actions<B>(
    runtime: &mut Runtime<B>,
    operation: usize,
    input: OperationInput,
) -> SchedulerActionOutcome
where
    B: DeviceMemoryBackend
        + EmbeddingExecutionBackend
        + LinearExecutionBackend
        + RmsNormalizationExecutionBackend
        + RotaryExecutionBackend
        + SingleTokenAttentionExecutionBackend
        + atlas_backend::PrefixAttentionExecutionBackend
        + ResidualExecutionBackend
        + atlas_backend::BlockScaledFp8LinearBackend
        + atlas_backend::UnweightedRmsNormalizationExecutionBackend
        + atlas_backend::TailRotaryExecutionBackend
        + atlas_backend::SinkAttentionExecutionBackend
        + atlas_backend::ActivationQuantizationExecutionBackend
        + atlas_backend::KvFakeQuantizationExecutionBackend
        + atlas_backend::Bf16RoundingExecutionBackend
        + atlas_backend::CompressorPoolExecutionBackend
        + atlas_backend::DeviceCopyExecutionBackend
        + RouterScoreReadbackBackend
        + SiluExecutionBackend
        + MultiplyExecutionBackend
        + ScaleExecutionBackend
        + atlas_backend::GatedProductExecutionBackend
        + PackedF4ExecutionBackend
        + HyperConnectionExecutionBackend
        + atlas_backend::OverlappedCompressorPoolExecutionBackend
        + atlas_backend::HadamardFp4ExecutionBackend
        + atlas_backend::IndexerScoreExecutionBackend
        + atlas_backend::RowAccumulationExecutionBackend
        + atlas_backend::RowGatherExecutionBackend
        + atlas_backend::GatedDeltaNetExecutionBackend
        + atlas_backend::GroupedAttentionExecutionBackend
        + atlas_backend::LowRankHyperConnectionExecutionBackend
        + atlas_backend::NgramEmbeddingExecutionBackend
        + atlas_backend::RoundedElementwiseExecutionBackend
        + atlas_backend::SequentialLinearExecutionBackend
        + atlas_backend::SequentialLinearGroupBackend
        + atlas_backend::GluLinearGatedAddBackend
        + atlas_backend::BlockScaledE2m1LinearBackend
        + atlas_backend::PackedRoutedExpertsBackend
        + atlas_backend::HostRowsBackend
        + atlas_backend::Qwen4RowsBackend
        + atlas_backend::AsyncF32ReadbackBackend
        + atlas_backend::BoundedF32ReadbackBackend
        + atlas_backend::HostCopyBackend,
{
    let kind = runtime.plan().operations()[operation].kind().clone();
    let mut outcome = None;
    for action in ok(runtime.next_actions(operation, Some(input), None)) {
        let result = match kind {
            OperationKind::Embedding => runtime.execute_embedding_scheduler_action(action),
            OperationKind::Attention { .. } => runtime.execute_attention_scheduler_action(action),
            OperationKind::StreamMix { .. }
            | OperationKind::StreamCombine { .. }
            | OperationKind::StreamCollapse => runtime.execute_stream_scheduler_action(action),
            OperationKind::FinalNormalization => {
                runtime.execute_final_normalization_scheduler_action(action)
            }
            OperationKind::LanguageModelHead => runtime.execute_linear_scheduler_action(action),
            _ => panic!("unexpected operation {kind:?}"),
        };
        let published = ok(result);
        if matches!(
            published,
            SchedulerActionOutcome::Executed { .. } | SchedulerActionOutcome::StreamMixed { .. }
        ) {
            outcome = Some(published);
        }
    }
    outcome.expect("one published outcome")
}

fn probe(runtime: &mut Runtime<ReferenceDeviceMemory>) -> StageTrace {
    let execution = context();
    let mut trace = StageTrace::default();
    let mut token = TokenExecution::new(execution);
    let (mut streams, mut coefficients, mut mixed, mut sublayer) = (None, None, None, None);
    let operations = runtime.plan().operations().len();
    let mut index = 0;
    while index < operations {
        let kind = runtime.plan().operations()[index].kind().clone();
        match kind {
            OperationKind::Embedding => {
                let outcome = execute_actions(runtime, index, OperationInput::Token { execution });
                let SchedulerActionOutcome::Executed { activation, .. } = outcome else {
                    panic!("embedding")
                };
                trace.embedding = read(runtime, activation);
                streams = Some(activation);
            }
            OperationKind::StreamMix { .. } => {
                let outcome = execute_actions(
                    runtime,
                    index,
                    OperationInput::Activation {
                        execution,
                        activation: streams.expect("streams"),
                    },
                );
                let SchedulerActionOutcome::StreamMixed {
                    mixed: m,
                    coefficients: c,
                    ..
                } = outcome
                else {
                    panic!("stream mix")
                };
                mixed = Some(m);
                coefficients = Some(c);
                let site = trace.sites.len();
                trace
                    .sites
                    .push((read(runtime, m), read(runtime, c), Vec::new(), Vec::new()));
                assert_eq!(trace.sites[site].1.len(), 8, "pre[2], post[2], comb[2][2]");
            }
            OperationKind::Attention { .. } => {
                let outcome = execute_actions(
                    runtime,
                    index,
                    OperationInput::Activation {
                        execution,
                        activation: mixed.take().expect("mixed"),
                    },
                );
                let SchedulerActionOutcome::Executed { activation, .. } = outcome else {
                    panic!("attention")
                };
                sublayer = Some(activation);
            }
            OperationKind::Routing { layer } => {
                let (_, outcome) = ok(token.route_and_execute(
                    runtime,
                    index,
                    index + 1,
                    mixed.take().expect("mixed"),
                ));
                let SchedulerActionOutcome::Executed { activation, .. } = outcome else {
                    panic!("experts {layer}")
                };
                sublayer = Some(activation);
                index += 1;
            }
            OperationKind::StreamCombine { .. } => {
                let sub = sublayer.take().expect("sublayer");
                let outcome = execute_actions(
                    runtime,
                    index,
                    OperationInput::StreamCombine {
                        execution,
                        streams: streams.expect("streams"),
                        coefficients: coefficients.take().expect("coefficients"),
                        sublayer: sub,
                    },
                );
                let SchedulerActionOutcome::Executed {
                    activation, shape, ..
                } = outcome
                else {
                    panic!("stream combine")
                };
                assert_eq!(shape, [2, 8]);
                let site = trace.sites.last_mut().expect("site");
                site.2 = read(runtime, sub);
                site.3 = read(runtime, activation);
                streams = Some(activation);
            }
            OperationKind::StreamCollapse => {
                let outcome = execute_actions(
                    runtime,
                    index,
                    OperationInput::Activation {
                        execution,
                        activation: streams.expect("streams"),
                    },
                );
                let SchedulerActionOutcome::Executed { activation, .. } = outcome else {
                    panic!("collapse")
                };
                trace.collapsed = read(runtime, activation);
                mixed = Some(activation);
            }
            OperationKind::FinalNormalization => {
                let outcome = execute_actions(
                    runtime,
                    index,
                    OperationInput::Activation {
                        execution,
                        activation: mixed.take().expect("collapsed"),
                    },
                );
                let SchedulerActionOutcome::Executed { activation, .. } = outcome else {
                    panic!("final norm")
                };
                trace.final_norm = read(runtime, activation);
                mixed = Some(activation);
            }
            OperationKind::LanguageModelHead => {
                let outcome = execute_actions(
                    runtime,
                    index,
                    OperationInput::Activation {
                        execution,
                        activation: mixed.take().expect("normalized"),
                    },
                );
                let SchedulerActionOutcome::Executed { activation, .. } = outcome else {
                    panic!("head")
                };
                trace.logits = read(runtime, activation);
            }
            other => panic!("unexpected {other:?}"),
        }
        index += 1;
    }
    trace
}

#[test]
fn the_hyper_connection_plan_has_the_documented_operation_order() {
    let config = SyntheticMoeConfig::tiny();
    let (_dir, checkpoint, _) = hc::build_hc_checkpoint(&config);
    let plan = hc::build_hc_plan(&config, &checkpoint);
    use atlas_core::HyperConnectionSite::{Attention as A, FeedForward as F};
    let layer = |l: u32| {
        vec![
            OperationKind::StreamMix { layer: l, site: A },
            OperationKind::Attention { layer: l },
            OperationKind::StreamCombine { layer: l, site: A },
            OperationKind::StreamMix { layer: l, site: F },
            OperationKind::Routing { layer: l },
            OperationKind::SparseExperts { layer: l },
            OperationKind::StreamCombine { layer: l, site: F },
        ]
    };
    let mut expected = vec![OperationKind::Embedding];
    expected.extend(layer(0));
    expected.extend(layer(1));
    expected.extend([
        OperationKind::StreamCollapse,
        OperationKind::FinalNormalization,
        OperationKind::LanguageModelHead,
    ]);
    let actual: Vec<_> = plan.operations().iter().map(|o| o.kind().clone()).collect();
    assert_eq!(actual, expected);
    assert_eq!(plan.residual_streams().get(), 2);
    assert_eq!(plan.validate_stream_topology(), Ok(()));
}

#[test]
fn cpu_hyper_connection_forward_matches_the_independent_oracle_at_every_stage() {
    let (_dir, mut runtime, weights) = hc_runtime(1 << 16);
    let oracle = run_independent_hc_cpu_oracle(
        &weights,
        3,
        hc::HC_ITERATIONS,
        hc::HC_NORM_EPS,
        hc::HC_EPS,
        hc::HC_SITE_NORM_EPS,
    );
    let trace = probe(&mut runtime);
    assert_eq!(trace.embedding.len(), 16);
    same_bits(
        "embedding stream 0",
        &trace.embedding[..8],
        &oracle.embedding,
    );
    same_bits(
        "embedding stream 1",
        &trace.embedding[8..],
        &oracle.embedding,
    );
    assert_eq!(trace.sites.len(), 4);
    for (index, (mixed, coefficients, sublayer, streams)) in trace.sites.iter().enumerate() {
        let (layer, site) = (index / 2, index % 2);
        let expected = &oracle.sites[layer][site];
        same_bits(
            &format!("layer {layer} site {site} mixed (site RMS)"),
            mixed,
            &expected.normed,
        );
        same_bits(
            &format!("layer {layer} site {site} coefficients"),
            coefficients,
            &expected.coefficients,
        );
        same_bits(
            &format!("layer {layer} site {site} sublayer"),
            sublayer,
            &expected.sublayer,
        );
        same_bits(
            &format!("layer {layer} site {site} streams"),
            streams,
            &expected.streams,
        );
    }
    same_bits("hc_head", &trace.collapsed, &oracle.collapsed);
    same_bits("final norm", &trace.final_norm, &oracle.final_norm);
    same_bits("logits", &trace.logits, &oracle.logits);
    assert_eq!(ok(select_next_token(&trace.logits)), oracle.selected_token);
    assert_eq!(oracle.selected[0].len(), 2);
}

#[test]
fn coordinator_forward_matches_the_oracle_and_leaves_only_logits_resident() {
    let (_dir, mut runtime, weights) = hc_runtime(1 << 16);
    let oracle = run_independent_hc_cpu_oracle(
        &weights,
        3,
        hc::HC_ITERATIONS,
        hc::HC_NORM_EPS,
        hc::HC_EPS,
        hc::HC_SITE_NORM_EPS,
    );
    let outcome = ok(runtime.execute_single_token_forward(context()));
    assert_eq!(outcome.selected_token(), oracle.selected_token);
    let logits = read(&runtime, outcome.logits());
    same_bits("coordinator logits", &logits, &oracle.logits);
    assert_eq!(runtime.activation_store().resident_bytes(), 64);
    assert_eq!(runtime.activation_store().reserved_bytes(), 0);
    assert_eq!(runtime.activation_store().quarantined_bytes(), 0);
    assert!(!outcome.summary().failed);
}

#[test]
fn the_runtime_rejects_hyper_connection_operations_without_matching_declared_streams() {
    let config = SyntheticMoeConfig::tiny();
    let (_dir, checkpoint, _) = hc::build_hc_checkpoint(&config);
    let plan = ok(SyntheticMoeAdapter.build_plan(&config, &checkpoint));
    let hc_plan = hc::build_hc_plan(&config, &checkpoint);
    // Rebuild without declaring the streams: operations carry two, the plan one.
    let mismatched = ok(ModelPlan::new(
        "undeclared",
        hc_plan.tensors().cloned().collect(),
        hc_plan.weight_groups().cloned().collect(),
        hc_plan.operations().to_vec(),
    ));
    let result = Runtime::new(
        mismatched,
        checkpoint,
        HostStoreCapacity::new(1 << 20),
        ok(RuntimeDeviceCapacity::new(
            DeviceStoreCapacity::new(1 << 20),
            ActivationStoreCapacity::new(1 << 16),
        )),
        ReferenceDeviceMemory::with_reported_capacity(1 << 22),
    );
    assert!(matches!(result, Err(RuntimeError::StreamTopology { .. })));
    drop(plan);
}

#[test]
fn stream_operations_reject_wrong_inputs_without_leaving_reservations() {
    let (_dir, mut runtime, _) = hc_runtime(1 << 16);
    let execution = context();
    let outcome = execute_actions(&mut runtime, 0, OperationInput::Token { execution });
    let SchedulerActionOutcome::Executed {
        activation: streams,
        ..
    } = outcome
    else {
        panic!("embedding")
    };
    let resident = runtime.activation_store().resident_bytes();
    let actions = ok(runtime.next_actions(
        1,
        Some(OperationInput::Activation {
            execution,
            activation: streams,
        }),
        None,
    ));
    for action in actions {
        if matches!(action, atlas_runtime::SchedulerAction::Execute { .. }) {
            continue;
        }
        ok(runtime.execute_scheduler_action(action));
    }
    let mixed_outcome = execute_actions(
        &mut runtime,
        1,
        OperationInput::Activation {
            execution,
            activation: streams,
        },
    );
    let SchedulerActionOutcome::StreamMixed {
        mixed,
        coefficients,
        ..
    } = mixed_outcome
    else {
        panic!("stream mix")
    };
    let bad = runtime.execute_stream_scheduler_action(atlas_runtime::SchedulerAction::Execute {
        operation_index: 1,
        input: OperationInput::Activation {
            execution,
            activation: mixed,
        },
    });
    assert!(matches!(
        bad,
        Err(RuntimeError::StreamContract { operation: 1 })
    ));
    let bad = runtime.execute_stream_scheduler_action(atlas_runtime::SchedulerAction::Execute {
        operation_index: 3,
        input: OperationInput::StreamCombine {
            execution,
            streams: coefficients,
            coefficients: streams,
            sublayer: mixed,
        },
    });
    assert!(matches!(
        bad,
        Err(RuntimeError::StreamContract { operation: 3 })
    ));
    assert!(
        runtime
            .next_actions(
                3,
                Some(OperationInput::Activation {
                    execution,
                    activation: streams
                }),
                None
            )
            .is_err()
    );
    assert_eq!(runtime.activation_store().reserved_bytes(), 0);
    // streams + the published mixed row and coefficients (with scratch) only.
    assert!(runtime.activation_store().resident_bytes() > resident);
    for id in [mixed, coefficients, streams] {
        ok(runtime.evict_activation(id));
    }
    assert_eq!(runtime.activation_store().resident_bytes(), 0);
}

#[test]
fn insufficient_activation_capacity_fails_stream_mix_without_leaks() {
    // Streams (64 bytes) fit; the coefficients (24) plus scratch row (32) do not.
    let (_dir, mut runtime, _) = hc_runtime(100);
    let execution = context();
    let outcome = execute_actions(&mut runtime, 0, OperationInput::Token { execution });
    let SchedulerActionOutcome::Executed {
        activation: streams,
        ..
    } = outcome
    else {
        panic!("embedding")
    };
    for action in ok(runtime.next_actions(
        1,
        Some(OperationInput::Activation {
            execution,
            activation: streams,
        }),
        None,
    )) {
        match action {
            atlas_runtime::SchedulerAction::Execute { .. } => {
                let result = runtime.execute_stream_scheduler_action(action);
                assert!(matches!(
                    result,
                    Err(RuntimeError::InsufficientActivationCapacity { .. })
                ));
            }
            other => {
                ok(runtime.execute_scheduler_action(other));
            }
        }
    }
    assert_eq!(runtime.activation_store().resident_bytes(), 64);
    assert_eq!(runtime.activation_store().reserved_bytes(), 0);
    assert_eq!(runtime.activation_store().quarantined_bytes(), 0);
}

#[test]
fn stream_mix_retains_exact_coefficients_and_no_temporary_row() {
    let (_dir, mut runtime, _) = hc_runtime(1 << 16);
    let execution = context();
    let SchedulerActionOutcome::Executed {
        activation: streams,
        ..
    } = execute_actions(&mut runtime, 0, OperationInput::Token { execution })
    else {
        panic!("embedding")
    };
    let SchedulerActionOutcome::StreamMixed {
        operation_index: _,
        mixed,
        coefficients,
        hidden,
        coefficient_features,
    } = execute_actions(
        &mut runtime,
        1,
        OperationInput::Activation {
            execution,
            activation: streams,
        },
    )
    else {
        panic!("stream mix")
    };
    // (2S + S^2) * 4 bytes for S = 2, in exactly one allocation of that size.
    assert_eq!((hidden, coefficient_features), (8, 8));
    let owner = runtime
        .activation_store()
        .activation(coefficients)
        .expect("coefficients resident");
    assert_eq!(owner.byte_len(), 32);
    assert_eq!(owner.shape(), [1, 8]);
    assert_eq!(owner.allocations().len(), 1);
    assert_eq!(owner.allocations()[0].byte_len(), 32);
    assert_eq!(runtime.activation_store().resident_bytes(), 64 + 32 + 32);
    assert_eq!(runtime.activation_store().reserved_bytes(), 0);
    assert_eq!(runtime.activation_store().quarantined_bytes(), 0);
    assert_eq!(coefficients.value(), streams.value() + 1);
    assert_eq!(mixed.value(), streams.value() + 3);
    assert!(
        runtime
            .activation_store()
            .activation(ActivationId::new(streams.value() + 2))
            .is_none()
    );
}
