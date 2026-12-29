#![allow(
    dead_code,
    reason = "shared support files are included whole; this target uses a subset"
)]

use atlas_testkit::deepseek_adapter_fixture as adapter_fixture;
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
use atlas_core::{
    DynamicBlockFp8Ue8m0Policy, ExecutionContext, ExecutionTraceId, OutputRounding,
    QuantizedInputPolicy, TokenId, TokenPosition,
};
use atlas_runtime::{
    ActivationStoreCapacity, DeviceStoreCapacity, HostStoreCapacity, Runtime, RuntimeDeviceCapacity,
};
use fixture::{f32_values, ok, ulp_distance};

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

const SEED: u64 = 0x5eed_adab;

fn forward<B: Backend>(
    t: &adapter_fixture::AdapterTiny,
    token: u64,
    memory: B,
    policy: Option<QuantizedInputPolicy>,
) -> (Vec<f32>, u64, u128) {
    let index = t.index();
    let mut plan = t.plan(&index);
    if let Some(policy) = policy {
        plan = plan.with_quantized_input_policy(policy);
    }
    let mut runtime = ok(Runtime::new(
        plan,
        index,
        HostStoreCapacity::new(1 << 26),
        ok(RuntimeDeviceCapacity::new(
            DeviceStoreCapacity::new(1 << 26),
            ActivationStoreCapacity::new(1 << 20),
        )),
        memory,
    ));
    let started = Instant::now();
    let outcome = ok(runtime.execute_single_token_forward(ExecutionContext::new(
        ExecutionTraceId::new(6281),
        TokenId::new(token),
        TokenPosition::new(0),
    )));
    let elapsed = started.elapsed().as_micros();
    let activation = match runtime.activation_store().activation(outcome.logits()) {
        Some(value) => value,
        None => panic!("the logits activation is not resident"),
    };
    let span = activation.span();
    let logits = f32_values(&ok(runtime.device_memory().read(
        activation.allocations()[span.allocation_index()].allocation(),
        span.offset(),
        span.length(),
    )));
    (logits, outcome.selected_token().value(), elapsed)
}

#[test]
#[ignore = "requires ROCm ordinal 0 and /dev/kfd"]
fn rocm_adapter_forward_matches_the_cpu_reference() {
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
    let t = adapter_fixture::adapter_tiny(SEED);
    let mut tokens_equal = 0;
    for token in 0..t.args.vocab_size as u64 {
        let (cpu, cpu_token, cpu_us) = forward(
            &t,
            token,
            ReferenceDeviceMemory::with_reported_capacity(1 << 28),
            None,
        );
        let (gpu, gpu_token, gpu_us) =
            forward(&t, token, ok(RocmDeviceMemory::open(device.clone())), None);
        assert_eq!(gpu.len(), cpu.len());
        let mut mismatches = 0_usize;
        let mut max_ulp = 0_u64;
        let mut max_abs = 0.0_f64;
        for (index, (g, c)) in gpu.iter().zip(&cpu).enumerate() {
            if g.to_bits() != c.to_bits() {
                mismatches += 1;
            }
            let abs = (f64::from(*g) - f64::from(*c)).abs();
            assert!(
                abs <= 1e-5 * (1.0 + f64::from(c.abs())),
                "token {token} logit {index}: rocm {g} vs cpu {c}"
            );
            max_abs = max_abs.max(abs);
            max_ulp = max_ulp.max(ulp_distance(*g, *c));
        }
        assert_eq!(
            gpu_token, cpu_token,
            "token {token}: selected token differs"
        );
        tokens_equal += 1;
        println!(
            "token {token}: logits={} selected={gpu_token} bit_mismatches={mismatches} max_ulp={max_ulp} max_abs={max_abs:e}; cpu_us={cpu_us} rocm_us={gpu_us} (end to end incl. staging; not a benchmark)",
            gpu.len()
        );
    }
    println!(
        "selected token equal on {tokens_equal} of {} tokens",
        t.args.vocab_size
    );
}

/// Upstream QAT parity of the whole tiny forward on ROCm against the CPU
/// reference. Quantization, BF16 rounding and every other op but the
/// transcendentals are exact on the GPU; the GPU `expf` (SiLU, sink attention,
/// sigmoid, softmax) can differ from the CPU libm by an ulp, and under this
/// policy an ulp flipping one BF16 rounding or E4M3 encode changes a value by
/// 2^-8 or 2^-4 relative, which later layers carry forward. The token must be
/// equal on every input and the logits must stay within the bound below.
const QAT_LOGIT_TOLERANCE: f64 = 5e-2;

#[test]
#[ignore = "requires ROCm ordinal 0 and /dev/kfd"]
fn rocm_qat_adapter_forward_matches_the_cpu_reference() {
    let ordinal = std::env::var("ATLAS_ROCM_TEST_ORDINAL")
        .map(|s| ok(s.parse()))
        .unwrap_or(0);
    let device = ok(select_device(
        &ok(RocmBackend::new().enumerate_devices()),
        DeviceSelection::Exact(DeviceId::new(atlas_backend_rocm::ROCM_BACKEND, ordinal)),
    ));
    let policy = QuantizedInputPolicy::DynamicBlockFp8Ue8m0(ok(DynamicBlockFp8Ue8m0Policy::new(
        128,
        64,
        OutputRounding::Bf16,
    )));
    let t = adapter_fixture::adapter_tiny(SEED);
    let mut tokens_equal = 0;
    let mut worst_scaled = 0.0_f64;
    for token in 0..t.args.vocab_size as u64 {
        let (cpu, cpu_token, _) = forward(
            &t,
            token,
            ReferenceDeviceMemory::with_reported_capacity(1 << 28),
            Some(policy),
        );
        let (gpu, gpu_token, _) = forward(
            &t,
            token,
            ok(RocmDeviceMemory::open(device.clone())),
            Some(policy),
        );
        assert_eq!(gpu.len(), cpu.len());
        let mut mismatches = 0_usize;
        let mut max_ulp = 0_u64;
        let mut max_abs = 0.0_f64;
        for (index, (g, c)) in gpu.iter().zip(&cpu).enumerate() {
            if g.to_bits() != c.to_bits() {
                mismatches += 1;
            }
            let abs = (f64::from(*g) - f64::from(*c)).abs();
            let scaled = abs / (1.0 + f64::from(c.abs()));
            assert!(
                scaled <= QAT_LOGIT_TOLERANCE,
                "token {token} logit {index}: rocm {g} vs cpu {c}"
            );
            worst_scaled = worst_scaled.max(scaled);
            max_abs = max_abs.max(abs);
            max_ulp = max_ulp.max(ulp_distance(*g, *c));
        }
        assert_eq!(
            gpu_token, cpu_token,
            "token {token}: selected token differs"
        );
        tokens_equal += 1;
        println!(
            "QAT token {token}: selected={gpu_token} bit_mismatches={mismatches}/{} max_ulp={max_ulp} max_abs={max_abs:e}",
            gpu.len()
        );
    }
    println!(
        "QAT selected token equal on {tokens_equal} of {} tokens; worst |d|/(1+|ref|) = {worst_scaled:e}",
        t.args.vocab_size
    );
}
