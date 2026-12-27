use atlas_backend_cpu::ReferenceDeviceMemory;
use atlas_checkpoint::{CheckpointIndex, CheckpointSource, PayloadBuffer};
use atlas_core::ModelPlan;
use atlas_models::{
    ModelAdapter,
    qwen4::{Qwen4Adapter, Qwen4Config},
};
use atlas_testkit::deepseek_adapter_fixture::adapter_tiny;
use atlas_testkit::qwen4_fixture::{tiny_config_json, write_packed_qwen4_checkpoint};

use super::payload_buffer_pool::PayloadBufferPool;
use super::{Runtime, RuntimeDeviceCapacity};
use crate::{ActivationStoreCapacity, DeviceStoreCapacity, HostStoreCapacity};

fn require_ok<T, E: std::fmt::Debug>(result: Result<T, E>) -> T {
    match result {
        Ok(value) => value,
        Err(error) => panic!("unexpected error: {error:?}"),
    }
}

fn buffer_of(length: usize) -> PayloadBuffer {
    let directory = require_ok(tempfile::tempdir());
    let bytes = vec![7_u8; length];
    let header = format!(
        "{{\"t\":{{\"dtype\":\"U8\",\"shape\":[{length}],\"data_offsets\":[0,{length}]}}}}"
    );
    let mut file = (header.len() as u64).to_le_bytes().to_vec();
    file.extend_from_slice(header.as_bytes());
    file.extend_from_slice(&bytes);
    let path = directory.path().join("m.safetensors");
    require_ok(std::fs::write(&path, file));
    let index = require_ok(CheckpointIndex::open(CheckpointSource::SingleFile(path)));
    let (payload, _) = require_ok(index.read_tensor_payload_exact_timed("t", length as u64));
    payload.into_buffer()
}

#[test]
fn the_pool_never_holds_more_than_its_cap_and_drops_the_excess() {
    let first = buffer_of(100);
    let capacity = first.capacity();
    let mut pool = PayloadBufferPool::with_cap(2 * capacity);
    pool.give(first);
    pool.give(buffer_of(100));
    assert_eq!(pool.bytes(), 2 * capacity);
    pool.give(buffer_of(100));
    assert_eq!(pool.bytes(), 2 * capacity);
}

#[test]
fn take_returns_only_an_exact_capacity_buffer_and_releases_its_bytes() {
    let small = buffer_of(100);
    let large = buffer_of(10_000);
    let (small_capacity, large_capacity) = (small.capacity(), large.capacity());
    let mut pool = PayloadBufferPool::with_cap(small_capacity + large_capacity);
    pool.give(large);
    pool.give(small);

    let taken = pool.take(100);
    assert_eq!(taken.map(|buffer| buffer.capacity()), Some(small_capacity));
    assert_eq!(pool.bytes(), large_capacity);
    assert_eq!(pool.recycled(), 1);
    let taken = pool.take(10_000);
    assert_eq!(taken.map(|buffer| buffer.capacity()), Some(large_capacity));
    assert_eq!(pool.bytes(), 0);
    assert_eq!(pool.recycled(), 2);
    assert!(pool.take(10_000).is_none());
}

#[test]
fn a_larger_pooled_buffer_is_not_returned_for_a_smaller_request() {
    let large = buffer_of(10_000);
    let large_capacity = large.capacity();
    let mut pool = PayloadBufferPool::with_cap(large_capacity);
    pool.give(large);

    assert!(pool.take(100).is_none());
    assert_eq!(pool.bytes(), large_capacity);
    assert_eq!(pool.recycled(), 0);
    assert!(pool.take(1_000_000).is_none());
    assert_eq!(pool.bytes(), large_capacity);
}

/// The pool cap of a runtime built from `plan`.
fn cap_of(plan: ModelPlan, checkpoint: CheckpointIndex) -> usize {
    let capacity = require_ok(RuntimeDeviceCapacity::new(
        DeviceStoreCapacity::new(1 << 26),
        ActivationStoreCapacity::new(1 << 20),
    ));
    let runtime = require_ok(Runtime::new(
        plan,
        checkpoint,
        HostStoreCapacity::new(1 << 26),
        capacity,
        ReferenceDeviceMemory::with_reported_capacity(1 << 28),
    ));
    runtime.payloads.pool.cap_bytes()
}

#[test]
fn a_runtime_that_pages_experts_keeps_up_to_1_gib_of_buffers() {
    let tiny = adapter_tiny(1);
    let index = tiny.index();
    let plan = tiny.plan(&index);
    assert!(plan.pages_experts());
    assert_eq!(cap_of(plan, index), 1 << 30);
}

#[test]
fn a_runtime_with_packed_experts_keeps_up_to_224_mib_of_buffers() {
    let mut json = tiny_config_json();
    json["text_config"]["hidden_size"] = 32.into();
    json["text_config"]["moe_intermediate_size"] = 16.into();
    json["text_config"]["shared_expert_intermediate_size"] = 16.into();
    let directory = require_ok(tempfile::tempdir());
    require_ok(write_packed_qwen4_checkpoint(directory.path(), &json));
    let config: Qwen4Config = require_ok(serde_json::from_value(json));
    let index = require_ok(CheckpointIndex::open(CheckpointSource::Manifest(
        directory.path().join("model.safetensors.index.json"),
    )));
    let plan = require_ok(Qwen4Adapter.build_plan(&config, &index));
    assert!(plan.holds_packed_experts() && !plan.pages_experts());
    assert_eq!(cap_of(plan, index), 224 << 20);
}
