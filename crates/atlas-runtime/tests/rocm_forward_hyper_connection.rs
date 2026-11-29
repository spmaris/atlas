#![cfg(feature = "rocm")]
#![allow(
    dead_code,
    reason = "shared support files are included whole; this target uses a subset"
)]

use std::fs;
use std::time::Instant;

use atlas_backends::{
    BackendKind, DeviceDiscovery, DeviceId, DeviceMemoryBackend, DeviceSelection,
    ReferenceDeviceMemory, RocmBackend, RocmDeviceMemory, select_device,
};
use atlas_checkpoint::{CheckpointIndex, CheckpointSource};
use atlas_core::{ActivationId, ExecutionContext, ExecutionTraceId, TokenId, TokenPosition};
use atlas_models::synthetic::SyntheticMoeConfig;
use atlas_runtime::{
    ActivationStoreCapacity, DeviceStoreCapacity, HostStoreCapacity, Runtime,
    RuntimeDeviceCapacity, select_next_token,
};

fn ok<T, E: std::fmt::Debug>(result: Result<T, E>) -> T {
    match result {
        Ok(value) => value,
        Err(error) => panic!("unexpected error: {error:?}"),
    }
}

mod fixtures {
    include!("support/forward_fixture.rs");
}
mod hc {
    include!("support/hc_fixture.rs");
}
include!("support/forward_oracle.rs");

fn logits<B: DeviceMemoryBackendReader>(runtime: &Runtime<B>, id: ActivationId) -> Vec<f32> {
    let activation = runtime.activation_store().activation(id).expect("logits");
    let span = activation.span();
    let bytes = ok(runtime.device_memory().read_bytes(
        activation.allocations()[span.allocation_index()].allocation(),
        span.offset(),
        span.length(),
    ));
    bytes
        .chunks_exact(4)
        .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
        .collect()
}

trait DeviceMemoryBackendReader: DeviceMemoryBackend {
    fn read_bytes(
        &self,
        allocation: &Self::Allocation,
        offset: u64,
        length: u64,
    ) -> Result<Vec<u8>, atlas_backends::BackendError>;
}

impl DeviceMemoryBackendReader for ReferenceDeviceMemory {
    fn read_bytes(
        &self,
        allocation: &Self::Allocation,
        offset: u64,
        length: u64,
    ) -> Result<Vec<u8>, atlas_backends::BackendError> {
        self.read_allocation_bytes(allocation, offset, length)
    }
}

impl DeviceMemoryBackendReader for RocmDeviceMemory {
    fn read_bytes(
        &self,
        allocation: &Self::Allocation,
        offset: u64,
        length: u64,
    ) -> Result<Vec<u8>, atlas_backends::BackendError> {
        self.read_allocation_bytes(allocation, offset, length)
    }
}

fn runtime<B: DeviceMemoryBackend>(memory: B) -> (tempfile::TempDir, Runtime<B>) {
    let config = SyntheticMoeConfig::tiny();
    let (dir, checkpoint, _) = hc::build_hc_checkpoint(&config);
    let plan = hc::build_hc_plan(&config, &checkpoint);
    let runtime = ok(Runtime::new(
        plan,
        checkpoint,
        HostStoreCapacity::new(1 << 20),
        ok(RuntimeDeviceCapacity::new(
            DeviceStoreCapacity::new(1 << 20),
            ActivationStoreCapacity::new(1 << 16),
        )),
        memory,
    ));
    (dir, runtime)
}

#[test]
#[ignore = "requires ROCm ordinal 0 and /dev/kfd"]
fn rocm_hyper_connection_forward_matches_cpu_within_the_documented_tolerance() {
    let ordinal = std::env::var("ATLAS_ROCM_TEST_ORDINAL")
        .map(|s| ok(s.parse()))
        .unwrap_or(0);
    let devices = ok(RocmBackend::new().enumerate_devices());
    let device = ok(select_device(
        &devices,
        DeviceSelection::Exact(DeviceId::new(BackendKind::Rocm, ordinal)),
    ));
    println!(
        "Atlas DeviceId={:?} ROCm ordinal={ordinal} device={} architecture={}",
        device.id(),
        device.name(),
        device.architecture().unwrap_or("unknown")
    );
    let execution = ExecutionContext::new(
        ExecutionTraceId::new(6242),
        TokenId::new(3),
        TokenPosition::new(4),
    );
    let (_cpu_dir, mut cpu) = runtime(ReferenceDeviceMemory::with_reported_capacity(1 << 22));
    let cpu_outcome = ok(cpu.execute_single_token_forward(execution));
    let cpu_logits = logits(&cpu, cpu_outcome.logits());
    let (_gpu_dir, mut gpu) = runtime(ok(RocmDeviceMemory::open(device)));
    let started = Instant::now();
    let gpu_outcome = ok(gpu.execute_single_token_forward(execution));
    let elapsed_us = started.elapsed().as_micros();
    let gpu_logits = logits(&gpu, gpu_outcome.logits());
    assert_eq!(gpu_outcome.selected_token(), cpu_outcome.selected_token());
    assert_eq!(
        ok(select_next_token(&gpu_logits)),
        ok(select_next_token(&cpu_logits))
    );
    let (mut max_abs, mut max_rel) = (0.0_f32, 0.0_f32);
    for (index, (a, e)) in gpu_logits.iter().zip(&cpu_logits).enumerate() {
        assert!(
            a.is_finite() && (a - e).abs() <= 1e-5 * (1.0 + e.abs()),
            "logit {index}: gpu {a} vs cpu {e}"
        );
        max_abs = max_abs.max((a - e).abs());
        max_rel = max_rel.max((a - e).abs() / e.abs().max(f32::MIN_POSITIVE));
    }
    println!(
        "rocm hc forward: selected={:?} max_abs={max_abs:e} max_rel={max_rel:e} elapsed_us={elapsed_us}",
        gpu_outcome.selected_token()
    );
    assert_eq!(gpu.activation_store().resident_bytes(), 64);
    assert_eq!(gpu.activation_store().reserved_bytes(), 0);
    assert_eq!(gpu.activation_store().quarantined_bytes(), 0);
}
