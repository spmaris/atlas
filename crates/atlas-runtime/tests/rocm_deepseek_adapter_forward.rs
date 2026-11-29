#![cfg(feature = "rocm")]
#![allow(
    dead_code,
    reason = "shared support files are included whole; this target uses a subset"
)]

#[path = "support/deepseek_adapter_fixture.rs"]
mod adapter_fixture;
#[path = "support/latent_fixture.rs"]
mod fixture;
#[allow(
    dead_code,
    reason = "this target uses a small part of the shared oracle"
)]
#[path = "support/deepseek_v4_oracle/mod.rs"]
mod oracle;

use std::time::Instant;

use atlas_backends::{
    BackendError, BackendKind, BlockScaledFp8LinearBackend, BoundedF32ReadbackBackend,
    DeviceDiscovery, DeviceId, DeviceMemoryBackend, DeviceSelection, EmbeddingExecutionBackend,
    HyperConnectionExecutionBackend, LinearExecutionBackend, MultiplyExecutionBackend,
    PackedF4ExecutionBackend, ReferenceDeviceMemory, ResidualExecutionBackend,
    RmsNormalizationExecutionBackend, RocmBackend, RocmDeviceMemory, RotaryExecutionBackend,
    RouterScoreReadbackBackend, ScaleExecutionBackend, SiluExecutionBackend,
    SingleTokenAttentionExecutionBackend, SinkAttentionExecutionBackend,
    TailRotaryExecutionBackend, UnweightedRmsNormalizationExecutionBackend, select_device,
};
use atlas_core::{ExecutionContext, ExecutionTraceId, TokenId, TokenPosition};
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
    + ResidualExecutionBackend
    + RouterScoreReadbackBackend
    + SiluExecutionBackend
    + MultiplyExecutionBackend
    + ScaleExecutionBackend
    + PackedF4ExecutionBackend
    + HyperConnectionExecutionBackend
    + BlockScaledFp8LinearBackend
    + UnweightedRmsNormalizationExecutionBackend
    + TailRotaryExecutionBackend
    + SinkAttentionExecutionBackend
    + BoundedF32ReadbackBackend
{
}

impl<T> Backend for T where
    T: Readable
        + EmbeddingExecutionBackend
        + LinearExecutionBackend
        + RmsNormalizationExecutionBackend
        + RotaryExecutionBackend
        + SingleTokenAttentionExecutionBackend
        + ResidualExecutionBackend
        + RouterScoreReadbackBackend
        + SiluExecutionBackend
        + MultiplyExecutionBackend
        + ScaleExecutionBackend
        + PackedF4ExecutionBackend
        + HyperConnectionExecutionBackend
        + BlockScaledFp8LinearBackend
        + UnweightedRmsNormalizationExecutionBackend
        + TailRotaryExecutionBackend
        + SinkAttentionExecutionBackend
        + BoundedF32ReadbackBackend
{
}

const SEED: u64 = 0x5eed_adab;

fn forward<B: Backend>(
    t: &adapter_fixture::AdapterTiny,
    token: u64,
    memory: B,
) -> (Vec<f32>, u64, u128) {
    let index = t.index();
    let plan = t.plan(&index);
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
        DeviceSelection::Exact(DeviceId::new(BackendKind::Rocm, ordinal)),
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
        );
        let (gpu, gpu_token, gpu_us) =
            forward(&t, token, ok(RocmDeviceMemory::open(device.clone())));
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
