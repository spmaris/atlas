#![allow(
    dead_code,
    reason = "shared support files are included whole; this target uses a subset"
)]

#[allow(
    dead_code,
    reason = "this target uses a small part of the shared oracle"
)]
use atlas_oracle as oracle;
use atlas_testkit::latent_fixture as fixture;

use std::time::Instant;

use atlas_backend::{
    BackendError, BlockScaledFp8LinearBackend, BoundedF32ReadbackBackend, DeviceDiscovery,
    DeviceId, DeviceMemoryBackend, DeviceSelection, EmbeddingExecutionBackend,
    HyperConnectionExecutionBackend, LinearExecutionBackend, MultiplyExecutionBackend,
    PackedF4ExecutionBackend, ResidualExecutionBackend, RmsNormalizationExecutionBackend,
    RotaryExecutionBackend, RouterScoreReadbackBackend, ScaleExecutionBackend,
    SiluExecutionBackend, SingleTokenAttentionExecutionBackend, SinkAttentionExecutionBackend,
    TailRotaryExecutionBackend, UnweightedRmsNormalizationExecutionBackend, select_device,
};
use atlas_backend_cpu::ReferenceDeviceMemory;
use atlas_backend_rocm::{RocmBackend, RocmDeviceMemory};
use atlas_core::{ActivationId, ExecutionContext, ExecutionTraceId, TokenId, TokenPosition};
use atlas_runtime::{
    ActivationStoreCapacity, DeviceStoreCapacity, HostStoreCapacity, OperationInput, Runtime,
    RuntimeDeviceCapacity, SchedulerAction, SchedulerActionOutcome,
};
use fixture::{embedding_row, f32_values, ok, tiny, ulp_distance};
use oracle::config::NumericsMode;
use oracle::model::attention_stages;

trait Readable: DeviceMemoryBackend {
    fn read(&self, a: &Self::Allocation, offset: u64, length: u64)
    -> Result<Vec<u8>, BackendError>;
}

impl Readable for ReferenceDeviceMemory {
    fn read(
        &self,
        a: &Self::Allocation,
        offset: u64,
        length: u64,
    ) -> Result<Vec<u8>, BackendError> {
        self.read_allocation_bytes(a, offset, length)
    }
}

impl Readable for RocmDeviceMemory {
    fn read(
        &self,
        a: &Self::Allocation,
        offset: u64,
        length: u64,
    ) -> Result<Vec<u8>, BackendError> {
        self.read_allocation_bytes(a, offset, length)
    }
}

trait Backend:
    Readable
    + EmbeddingExecutionBackend
    + LinearExecutionBackend
    + RmsNormalizationExecutionBackend
    + RotaryExecutionBackend
    + SingleTokenAttentionExecutionBackend
    + atlas_backend::PrefixAttentionExecutionBackend
    + ResidualExecutionBackend
    + RouterScoreReadbackBackend
    + SiluExecutionBackend
    + MultiplyExecutionBackend
    + ScaleExecutionBackend
    + atlas_backend::GatedProductExecutionBackend
    + PackedF4ExecutionBackend
    + HyperConnectionExecutionBackend
    + BlockScaledFp8LinearBackend
    + UnweightedRmsNormalizationExecutionBackend
    + TailRotaryExecutionBackend
    + SinkAttentionExecutionBackend
    + atlas_backend::ActivationQuantizationExecutionBackend
    + atlas_backend::KvFakeQuantizationExecutionBackend
    + atlas_backend::Bf16RoundingExecutionBackend
    + atlas_backend::CompressorPoolExecutionBackend
    + atlas_backend::DeviceCopyExecutionBackend
    + BoundedF32ReadbackBackend
    + atlas_backend::HostCopyBackend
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
{
}

impl<T> Backend for T where
    T: Readable
        + EmbeddingExecutionBackend
        + LinearExecutionBackend
        + RmsNormalizationExecutionBackend
        + RotaryExecutionBackend
        + SingleTokenAttentionExecutionBackend
        + atlas_backend::PrefixAttentionExecutionBackend
        + ResidualExecutionBackend
        + RouterScoreReadbackBackend
        + SiluExecutionBackend
        + MultiplyExecutionBackend
        + ScaleExecutionBackend
        + atlas_backend::GatedProductExecutionBackend
        + PackedF4ExecutionBackend
        + HyperConnectionExecutionBackend
        + BlockScaledFp8LinearBackend
        + UnweightedRmsNormalizationExecutionBackend
        + TailRotaryExecutionBackend
        + SinkAttentionExecutionBackend
        + atlas_backend::ActivationQuantizationExecutionBackend
        + atlas_backend::KvFakeQuantizationExecutionBackend
        + atlas_backend::Bf16RoundingExecutionBackend
        + atlas_backend::CompressorPoolExecutionBackend
        + atlas_backend::DeviceCopyExecutionBackend
        + BoundedF32ReadbackBackend
        + atlas_backend::HostCopyBackend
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
{
}

fn context() -> ExecutionContext {
    ExecutionContext::new(
        ExecutionTraceId::new(6253),
        TokenId::new(0),
        TokenPosition::new(0),
    )
}

fn read_activation<B: Readable>(runtime: &Runtime<B>, id: ActivationId) -> Vec<f32> {
    let activation = match runtime.activation_store().activation(id) {
        Some(v) => v,
        None => panic!("activation {id:?} is not resident"),
    };
    let span = activation.span();
    f32_values(&ok(runtime.device_memory().read(
        activation.allocations()[span.allocation_index()].allocation(),
        span.offset(),
        span.length(),
    )))
}

fn capacity() -> RuntimeDeviceCapacity {
    ok(RuntimeDeviceCapacity::new(
        DeviceStoreCapacity::new(1 << 22),
        ActivationStoreCapacity::new(1 << 16),
    ))
}

fn attention_output<B: Backend>(layer: usize, memory: B) -> (Vec<f32>, u128) {
    let t = tiny(0x5eed_1a7e);
    let index = t.index();
    let plan = fixture::attention_model(&index, &t.args, layer);
    let mut runtime = ok(Runtime::new(
        plan,
        index,
        HostStoreCapacity::new(1 << 22),
        capacity(),
        memory,
    ));
    let mut input = None;
    for action in ok(runtime.next_actions(
        0,
        Some(OperationInput::Token {
            execution: context(),
        }),
        None,
    )) {
        if let SchedulerActionOutcome::Executed { activation, .. } =
            ok(runtime.execute_embedding_scheduler_action(action))
        {
            input = Some(activation);
        }
    }
    let input = match input {
        Some(v) => v,
        None => panic!("embedding"),
    };
    let mut output = None;
    let started = Instant::now();
    for action in ok(runtime.next_actions(
        1,
        Some(OperationInput::Activation {
            execution: context(),
            activation: input,
        }),
        None,
    )) {
        let is_execute = matches!(action, SchedulerAction::Execute { .. });
        let outcome = ok(runtime.execute_attention_scheduler_action(action));
        if is_execute && let SchedulerActionOutcome::Executed { activation, .. } = outcome {
            output = Some(activation);
        }
    }
    let elapsed = started.elapsed().as_micros();
    match output {
        Some(id) => (read_activation(&runtime, id), elapsed),
        None => panic!("the attention published no output"),
    }
}

fn compare(label: &str, actual: &[f32], reference: &[f32]) -> (f64, u64) {
    assert_eq!(actual.len(), reference.len(), "{label}");
    let mut max_abs = 0.0_f64;
    let mut max_ulp = 0;
    for (index, (a, e)) in actual.iter().zip(reference).enumerate() {
        let abs = (f64::from(*a) - f64::from(*e)).abs();
        assert!(
            abs <= 1e-5 * (1.0 + f64::from(e.abs())),
            "{label}[{index}]: {a} vs {e}"
        );
        max_abs = max_abs.max(abs);
        max_ulp = max_ulp.max(ulp_distance(*a, *e));
    }
    (max_abs, max_ulp)
}

#[test]
#[ignore = "requires ROCm ordinal 0 and /dev/kfd"]
fn rocm_latent_attention_matches_the_cpu_reference_and_the_oracle() {
    let ordinal = std::env::var("ATLAS_ROCM_TEST_ORDINAL")
        .map(|s| ok(s.parse()))
        .unwrap_or(0);
    let device = ok(select_device(
        &ok(RocmBackend::new().enumerate_devices()),
        DeviceSelection::Exact(DeviceId::new(atlas_backend_rocm::ROCM_BACKEND, ordinal)),
    ));
    println!(
        "Atlas DeviceId={:?} ROCm ordinal={ordinal} device={} architecture={}",
        device.id(),
        device.name(),
        device.architecture().unwrap_or("unknown")
    );
    for layer in [0, 1, 2] {
        let t = tiny(0x5eed_1a7e);
        let x = embedding_row(&t.oracle, &t.args, 0);
        let oracle = ok(attention_stages(
            &t.oracle,
            &t.args,
            layer,
            &x,
            NumericsMode::F32,
        ));
        let (cpu, cpu_us) = attention_output(
            layer,
            ReferenceDeviceMemory::with_reported_capacity(1 << 24),
        );
        fixture::same_bits(
            &cpu,
            &oracle.attn_out,
            &format!("layer {layer} cpu vs oracle"),
        );
        let gpu_memory = ok(RocmDeviceMemory::open(device.clone()));
        let (gpu, gpu_us) = attention_output(layer, gpu_memory);
        let (abs_cpu, ulp_cpu) = compare(&format!("layer {layer} rocm vs cpu"), &gpu, &cpu);
        let (abs_oracle, ulp_oracle) = compare(
            &format!("layer {layer} rocm vs oracle"),
            &gpu,
            &oracle.attn_out,
        );
        println!(
            "layer {layer}: values={} rocm_vs_cpu max_abs={abs_cpu:e} max_ulp={ulp_cpu}; rocm_vs_oracle max_abs={abs_oracle:e} max_ulp={ulp_oracle}; cpu_us={cpu_us} rocm_us={gpu_us} (end to end incl. staging; not a benchmark)",
            gpu.len()
        );
    }
}

fn forward_logits<B: Backend>(layer: usize, memory: B) -> (Vec<f32>, u128) {
    let t = tiny(0x5eed_1a7e);
    let index = t.index();
    let plan = fixture::forward_model(&index, &t.args, layer, true);
    let mut runtime = ok(Runtime::new(
        plan,
        index,
        HostStoreCapacity::new(1 << 22),
        capacity(),
        memory,
    ));
    let started = Instant::now();
    let outcome = ok(runtime.execute_single_token_forward(ExecutionContext::new(
        ExecutionTraceId::new(6254),
        TokenId::new(5),
        TokenPosition::new(0),
    )));
    let elapsed = started.elapsed().as_micros();
    (read_activation(&runtime, outcome.logits()), elapsed)
}

#[test]
#[ignore = "requires ROCm ordinal 0 and /dev/kfd"]
fn rocm_latent_attention_forward_matches_the_cpu_reference() {
    let ordinal = std::env::var("ATLAS_ROCM_TEST_ORDINAL")
        .map(|s| ok(s.parse()))
        .unwrap_or(0);
    let device = ok(select_device(
        &ok(RocmBackend::new().enumerate_devices()),
        DeviceSelection::Exact(DeviceId::new(atlas_backend_rocm::ROCM_BACKEND, ordinal)),
    ));
    for layer in [0, 1, 2] {
        let (cpu, cpu_us) = forward_logits(
            layer,
            ReferenceDeviceMemory::with_reported_capacity(1 << 24),
        );
        let (gpu, gpu_us) = forward_logits(layer, ok(RocmDeviceMemory::open(device.clone())));
        let (abs, ulp) = compare(&format!("layer {layer} forward rocm vs cpu"), &gpu, &cpu);
        println!(
            "layer {layer}: logits={} rocm_vs_cpu max_abs={abs:e} max_ulp={ulp}; cpu_us={cpu_us} rocm_us={gpu_us} (end to end incl. staging; not a benchmark)",
            gpu.len()
        );
    }
}
