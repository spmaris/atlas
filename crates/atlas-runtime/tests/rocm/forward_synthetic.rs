use std::time::Instant;

use atlas_backend::{
    DeviceDiscovery, DeviceId, DeviceMemoryBackend, DeviceSelection, EmbeddingExecutionBackend,
    LinearExecutionBackend, MultiplyExecutionBackend, PackedF4ExecutionBackend,
    ResidualExecutionBackend, RmsNormalizationExecutionBackend, RotaryExecutionBackend,
    RouterScoreReadbackBackend, ScaleExecutionBackend, SiluExecutionBackend,
    SingleTokenAttentionExecutionBackend, select_device,
};
use atlas_backend_cpu::ReferenceDeviceMemory;
use atlas_backend_rocm::{RocmBackend, RocmDeviceMemory};
use atlas_core::{
    ActivationId, ExecutionContext, ExecutionTraceId, OperationKind, RoutingDecision, TokenId,
    TokenPosition,
};
use atlas_models::{
    ModelAdapter,
    synthetic::{SyntheticMoeAdapter, SyntheticMoeConfig},
};
use atlas_runtime::{
    ActivationStoreCapacity, CleanupStatus, DeviceStoreCapacity, HostStoreCapacity, OperationInput,
    Runtime, RuntimeDeviceCapacity, SchedulerActionOutcome, TierState, TokenExecution,
};

use atlas_testkit::ok;

use atlas_testkit::forward_fixture::*;
include!("../runtime/support/forward_oracle.rs");

fn read_logits_cpu(runtime: &Runtime<ReferenceDeviceMemory>, id: ActivationId) -> Vec<f32> {
    let activation = runtime
        .activation_store()
        .activation(id)
        .expect("committed cpu logits activation");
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

fn read_logits_rocm(runtime: &Runtime<RocmDeviceMemory>, id: ActivationId) -> Vec<f32> {
    let activation = runtime
        .activation_store()
        .activation(id)
        .expect("committed rocm logits activation");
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

fn assert_close(stage: &str, actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len(), "{stage} length");
    for (index, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
        assert!(
            actual.is_finite()
                && expected.is_finite()
                && (actual - expected).abs() <= 1e-5 * (1.0 + expected.abs()),
            "{stage}[{index}]: {actual} vs {expected}"
        );
    }
}

struct StepTrace {
    outputs: Vec<(OperationKind, Vec<f32>)>,
    routing: Vec<RoutingDecision>,
}

fn probe_stages<B>(
    runtime: &mut Runtime<B>,
    execution: ExecutionContext,
    read: impl Fn(&Runtime<B>, ActivationId) -> Vec<f32>,
) -> StepTrace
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
        + atlas_backend::HostCopyBackend
        + atlas_backend::ModelBackend,
{
    let mut trace = StepTrace {
        outputs: Vec::with_capacity(9),
        routing: Vec::with_capacity(2),
    };
    let mut token = TokenExecution::new(execution);
    let mut current = None;
    let mut expert = None;
    for operation in 0..runtime.plan().operations().len() {
        let kind = runtime.plan().operations()[operation].kind().clone();
        if matches!(kind, OperationKind::SparseExperts { .. }) {
            continue;
        }
        let input = match kind {
            OperationKind::Embedding => OperationInput::Token { execution },
            OperationKind::Residual { .. } => OperationInput::Residual {
                execution,
                left: current.expect("attention input"),
                right: expert.expect("expert input"),
            },
            _ => OperationInput::Activation {
                execution,
                activation: current.expect("previous output"),
            },
        };
        if let OperationKind::Routing { layer } = kind {
            let (decision, outcome) = ok(token.route_and_execute(
                runtime,
                operation,
                operation + 1,
                current.expect("router input"),
            ));
            let activation = match outcome {
                SchedulerActionOutcome::Executed { activation, .. } => activation,
                other => panic!("expected expert output: {other:?}"),
            };
            trace.routing.push(decision);
            trace.outputs.push((
                OperationKind::SparseExperts { layer },
                read(runtime, activation),
            ));
            expert = Some(activation);
            continue;
        }
        let mut output = None;
        for action in ok(runtime.next_actions(operation, Some(input), None)) {
            let outcome = match kind {
                OperationKind::Embedding => runtime.execute_embedding_scheduler_action(action),
                OperationKind::Attention { .. } => {
                    runtime.execute_attention_scheduler_action(action)
                }
                OperationKind::Residual { .. } => runtime.execute_residual_scheduler_action(action),
                OperationKind::FinalNormalization => {
                    runtime.execute_final_normalization_scheduler_action(action)
                }
                OperationKind::LanguageModelHead => runtime.execute_linear_scheduler_action(action),
                _ => panic!("unexpected operation"),
            };
            if let SchedulerActionOutcome::Executed { activation, .. } = ok(outcome) {
                output = Some(activation);
            }
        }
        let output = output.expect("atomic publication");
        assert!(trace.outputs.len() < 9);
        trace.outputs.push((kind.clone(), read(runtime, output)));
        if let Some(old) = current.take() {
            ok(runtime.evict_activation(old));
        }
        if matches!(kind, OperationKind::Residual { .. }) {
            ok(runtime.evict_activation(expert.take().expect("expert output")));
        }
        current = Some(output);
    }
    ok(runtime.evict_activation(current.expect("logits")));
    let summary = token.finish();
    assert!(!summary.failed);
    assert_eq!(trace.outputs.len(), 9);
    assert_eq!(trace.routing.len(), 2);
    assert_eq!(runtime.activation_store().resident_bytes(), 0);
    assert_eq!(runtime.activation_store().reserved_bytes(), 0);
    assert_eq!(runtime.activation_store().quarantined_bytes(), 0);
    trace
}

#[test]
#[ignore = "requires ROCm ordinal 0 and /dev/kfd"]
fn rocm_synthetic_forward_pass_matches_cpu_reference() {
    let ordinal = std::env::var("ATLAS_ROCM_TEST_ORDINAL")
        .map(|s| ok(s.parse()))
        .unwrap_or(0);
    let devices = ok(RocmBackend::new().enumerate_devices());
    let device = ok(select_device(
        &devices,
        DeviceSelection::Exact(DeviceId::new(atlas_backend_rocm::ROCM_BACKEND, ordinal)),
    ));
    println!(
        "Atlas DeviceId={:?} ROCm ordinal={ordinal} device={} architecture={}",
        device.id(),
        device.name(),
        device.architecture().unwrap_or("unknown")
    );

    let config = SyntheticMoeConfig::tiny();
    let execution = ExecutionContext::new(
        ExecutionTraceId::new(6001),
        TokenId::new(3),
        TokenPosition::new(0),
    );

    let (_cpu_dir, cpu_checkpoint, weights) = build_synthetic_checkpoint(&config);
    let oracle = run_independent_cpu_oracle(&weights, 3, 0);
    let cpu_plan = ok(SyntheticMoeAdapter.build_plan(&config, &cpu_checkpoint));
    let mut cpu_runtime = ok(Runtime::new(
        cpu_plan,
        cpu_checkpoint,
        HostStoreCapacity::new(65536),
        ok(RuntimeDeviceCapacity::new(
            DeviceStoreCapacity::new(65536),
            ActivationStoreCapacity::new(256),
        )),
        ReferenceDeviceMemory::with_reported_capacity(131_072),
    ));
    let cpu_outcome = ok(cpu_runtime.execute_single_token_forward(execution));
    let cpu_logits = read_logits_cpu(&cpu_runtime, cpu_outcome.logits());
    assert_close("independent CPU logits", &cpu_logits, &oracle.logits);
    assert_eq!(cpu_outcome.selected_token(), oracle.selected_token);

    let (_gpu_dir, gpu_checkpoint, _) = build_synthetic_checkpoint(&config);
    let gpu_plan = ok(SyntheticMoeAdapter.build_plan(&config, &gpu_checkpoint));
    let rocm_memory = ok(RocmDeviceMemory::open(device));
    let mut gpu_runtime = ok(Runtime::new(
        gpu_plan,
        gpu_checkpoint,
        HostStoreCapacity::new(65536),
        ok(RuntimeDeviceCapacity::new(
            DeviceStoreCapacity::new(65536),
            ActivationStoreCapacity::new(256),
        )),
        rocm_memory,
    ));

    let started = Instant::now();
    let gpu_outcome = ok(gpu_runtime.execute_single_token_forward(execution));
    let elapsed_us = started.elapsed().as_micros();
    let gpu_logits = read_logits_rocm(&gpu_runtime, gpu_outcome.logits());

    assert_eq!(gpu_outcome.selected_token(), cpu_outcome.selected_token());
    assert_eq!(gpu_outcome.selected_token(), TokenId::new(11));

    for (index, (&actual, &expected)) in gpu_logits.iter().zip(cpu_logits.iter()).enumerate() {
        assert!(
            actual.is_finite()
                && expected.is_finite()
                && (actual - expected).abs() <= 1e-5 * (1.0 + expected.abs()),
            "logit {index}: gpu {actual} vs cpu {expected}"
        );
    }

    for group in cpu_runtime.plan().weight_groups() {
        assert_eq!(
            gpu_runtime.residency_state(group.id()),
            cpu_runtime.residency_state(group.id()),
            "residency mismatch for group {:?}",
            group.id()
        );
    }
    assert_eq!(gpu_runtime.activation_store().resident_bytes(), 64);
    assert_eq!(gpu_runtime.activation_store().reserved_bytes(), 0);
    assert_eq!(gpu_runtime.activation_store().quarantined_bytes(), 0);
    assert_eq!(gpu_runtime.device_store().quarantined_bytes(), 0);

    let summary = gpu_outcome.summary();
    assert_eq!(summary.execution, execution);
    assert_eq!(summary.selected_expert_count, 4);
    assert_eq!(summary.executed_expert_count, 4);
    assert_eq!(summary.storage_hits, 4);
    assert_eq!(summary.ram_hits, 0);
    assert_eq!(summary.vram_hits, 0);
    assert_eq!(summary.checkpoint_bytes, 6752);
    assert_eq!(summary.h2d_bytes, 6752);
    assert_eq!(summary.score_readback_bytes, 64);
    assert_eq!(summary.logits_readback_bytes_attempted, 64);
    assert_eq!(summary.logits_readback_bytes, 64);
    assert_eq!(summary.logits_readback_bytes_uncertain, 0);
    assert_eq!(summary.quarantined_bytes, 0);
    assert_eq!(summary.cleanup, CleanupStatus::Released);
    assert!(!summary.failed);
    assert_eq!(
        gpu_runtime
            .residency_state(
                gpu_runtime
                    .plan()
                    .weight_groups()
                    .next()
                    .expect("first group")
                    .id()
            )
            .expect("first state")
            .device(),
        TierState::Resident
    );

    println!(
        "rocm_synthetic_forward selected_token={} checkpoint_bytes={} h2d_bytes={} score_readback_bytes={} logits_readback_bytes={} bytes_processed={} elapsed_us={elapsed_us}",
        gpu_outcome.selected_token().value(),
        summary.checkpoint_bytes,
        summary.h2d_bytes,
        summary.score_readback_bytes,
        summary.logits_readback_bytes,
        summary.checkpoint_bytes
            + summary.h2d_bytes
            + summary.score_readback_bytes
            + summary.logits_readback_bytes
    );

    // Keep the cold coordinator measurement above separate from these explicit
    // diagnostic D2H reads, which are not token-latency benchmark work.
    ok(cpu_runtime.evict_activation(cpu_outcome.logits()));
    ok(gpu_runtime.evict_activation(gpu_outcome.logits()));
    let cpu_trace = probe_stages(&mut cpu_runtime, execution, read_logits_cpu);
    let probe_started = Instant::now();
    let gpu_trace = probe_stages(&mut gpu_runtime, execution, read_logits_rocm);
    let probe_elapsed_us = probe_started.elapsed().as_micros();
    let expected_stages = [
        (OperationKind::Embedding, &oracle.embedding),
        (
            OperationKind::Attention { layer: 0 },
            &oracle.layer_attention[0],
        ),
        (
            OperationKind::SparseExperts { layer: 0 },
            &oracle.layer_expert_out[0],
        ),
        (
            OperationKind::Residual { layer: 0 },
            &oracle.layer_residual[0],
        ),
        (
            OperationKind::Attention { layer: 1 },
            &oracle.layer_attention[1],
        ),
        (
            OperationKind::SparseExperts { layer: 1 },
            &oracle.layer_expert_out[1],
        ),
        (
            OperationKind::Residual { layer: 1 },
            &oracle.layer_residual[1],
        ),
        (OperationKind::FinalNormalization, &oracle.final_norm),
        (OperationKind::LanguageModelHead, &oracle.logits),
    ];
    for (((cpu_kind, cpu_values), (gpu_kind, gpu_values)), (expected_kind, expected)) in cpu_trace
        .outputs
        .iter()
        .zip(&gpu_trace.outputs)
        .zip(expected_stages)
    {
        assert_eq!(cpu_kind, &expected_kind);
        assert_eq!(gpu_kind, &expected_kind);
        let stage = format!("{expected_kind:?}");
        assert_close(&stage, cpu_values, expected);
        assert_close(&stage, gpu_values, cpu_values);
        assert_close(&stage, gpu_values, expected);
    }
    for layer in 0..2 {
        let candidates: Vec<_> = cpu_runtime.plan().operations()[3 + layer * 4]
            .routed_weight_groups()
            .expect("expert candidates")
            .candidates()
            .collect();
        let cpu_selections: Vec<_> = cpu_trace.routing[layer].selections().collect();
        let gpu_selections: Vec<_> = gpu_trace.routing[layer].selections().collect();
        assert_eq!(cpu_selections.len(), 2);
        assert_eq!(gpu_selections.len(), 2);
        for (rank, ((cpu, gpu), &(expert_index, raw, weight))) in cpu_selections
            .iter()
            .zip(&gpu_selections)
            .zip(&oracle.layer_selected_experts[layer])
            .enumerate()
        {
            assert_eq!(cpu.group(), candidates[expert_index]);
            assert_eq!(gpu.group(), cpu.group());
            assert_eq!(cpu.rank(), rank);
            assert_eq!(gpu.rank(), rank);
            assert_close("router raw CPU/oracle", &[cpu.raw_score()], &[raw]);
            assert_close("router raw GPU/CPU", &[gpu.raw_score()], &[cpu.raw_score()]);
            assert_close(
                "router weight CPU/oracle",
                &[cpu.normalized_weight().expect("selected softmax")],
                &[weight],
            );
            assert_close(
                "router weight GPU/CPU",
                &[gpu.normalized_weight().expect("selected softmax")],
                &[cpu.normalized_weight().expect("selected softmax")],
            );
        }
    }
    println!(
        "rocm_forward_probes compared_stages=9 routing_decisions=2 selected_experts=4 stage_snapshot_bytes=320 score_readback_bytes=64 bytes_processed=384 elapsed_us={probe_elapsed_us} (warm diagnostic GPU run, separate from cold coordinator measurement and CPU snapshots)"
    );
}

#[test]
#[ignore = "requires ROCm ordinal 0 and /dev/kfd"]
fn rocm_four_stream_embedding_rows_are_bit_identical_to_cpu() {
    let ordinal = std::env::var("ATLAS_ROCM_TEST_ORDINAL")
        .map(|s| ok(s.parse()))
        .unwrap_or(0);
    let devices = ok(RocmBackend::new().enumerate_devices());
    let device = ok(select_device(
        &devices,
        DeviceSelection::Exact(DeviceId::new(atlas_backend_rocm::ROCM_BACKEND, ordinal)),
    ));
    let streams = ok(atlas_core::ResidualStreams::new(4));
    let config = SyntheticMoeConfig::tiny();
    let execution = ExecutionContext::new(
        ExecutionTraceId::new(6203),
        TokenId::new(3),
        TokenPosition::new(0),
    );
    let row_bytes = u64::from(config.hidden_size()) * 4;

    let (_cpu_dir, cpu_checkpoint, _) = build_synthetic_checkpoint(&config);
    let cpu_plan =
        ok(SyntheticMoeAdapter.build_plan(&config, &cpu_checkpoint)).with_residual_streams(streams);
    let mut cpu_runtime = ok(Runtime::new(
        cpu_plan,
        cpu_checkpoint,
        HostStoreCapacity::new(65536),
        ok(RuntimeDeviceCapacity::new(
            DeviceStoreCapacity::new(65536),
            ActivationStoreCapacity::new(256),
        )),
        ReferenceDeviceMemory::with_reported_capacity(131_072),
    ));
    let mut cpu_activation = None;
    for action in ok(cpu_runtime.next_actions(0, Some(OperationInput::Token { execution }), None)) {
        if let SchedulerActionOutcome::Executed {
            activation, shape, ..
        } = ok(cpu_runtime.execute_embedding_scheduler_action(action))
        {
            assert_eq!(shape, [4, u64::from(config.hidden_size())]);
            cpu_activation = Some(activation);
        }
    }
    let cpu_bytes = {
        let id = cpu_activation.expect("cpu embedding activation");
        let activation = cpu_runtime
            .activation_store()
            .activation(id)
            .expect("committed cpu embedding");
        let span = activation.span();
        ok(cpu_runtime.device_memory().read_allocation_bytes(
            activation.allocations()[span.allocation_index()].allocation(),
            span.offset(),
            span.length(),
        ))
    };
    assert_eq!(cpu_bytes.len() as u64, 4 * row_bytes);

    let (_gpu_dir, gpu_checkpoint, _) = build_synthetic_checkpoint(&config);
    let gpu_plan =
        ok(SyntheticMoeAdapter.build_plan(&config, &gpu_checkpoint)).with_residual_streams(streams);
    let mut gpu_runtime = ok(Runtime::new(
        gpu_plan,
        gpu_checkpoint,
        HostStoreCapacity::new(65536),
        ok(RuntimeDeviceCapacity::new(
            DeviceStoreCapacity::new(65536),
            ActivationStoreCapacity::new(256),
        )),
        ok(RocmDeviceMemory::open(device)),
    ));
    let mut gpu_activation = None;
    for action in ok(gpu_runtime.next_actions(0, Some(OperationInput::Token { execution }), None)) {
        if let SchedulerActionOutcome::Executed {
            activation, shape, ..
        } = ok(gpu_runtime.execute_embedding_scheduler_action(action))
        {
            assert_eq!(shape, [4, u64::from(config.hidden_size())]);
            gpu_activation = Some(activation);
        }
    }
    let gpu_bytes = {
        let id = gpu_activation.expect("rocm embedding activation");
        let activation = gpu_runtime
            .activation_store()
            .activation(id)
            .expect("committed rocm embedding");
        let span = activation.span();
        ok(gpu_runtime.device_memory().read_allocation_bytes(
            activation.allocations()[span.allocation_index()].allocation(),
            span.offset(),
            span.length(),
        ))
    };
    assert_eq!(gpu_bytes, cpu_bytes);
    for row in gpu_bytes.chunks_exact(row_bytes as usize) {
        assert_eq!(row, &cpu_bytes[..row_bytes as usize]);
    }
    assert_eq!(
        gpu_runtime.activation_store().resident_bytes(),
        4 * row_bytes
    );
    assert_eq!(gpu_runtime.activation_store().quarantined_bytes(), 0);
}
