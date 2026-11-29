#![cfg(feature = "rocm")]

use std::{fs, path::PathBuf, time::Instant};

use atlas_backends::{
    BackendKind, DeviceDiscovery, DeviceId, DeviceSelection, RocmBackend, RocmDeviceMemory,
    select_device,
};
use atlas_checkpoint::{CheckpointIndex, CheckpointSource};
use atlas_core::{StoredDType, TokenId};
use atlas_models::{
    ModelAdapter,
    deepseek_v4::{DeepSeekV4FlashAdapter, DeepSeekV4FlashConfig},
};
use atlas_runtime::{
    ActivationStoreCapacity, DeviceStoreCapacity, HostStoreCapacity, OperationInput, Runtime,
    RuntimeDeviceCapacity, SchedulerAction, SchedulerActionOutcome,
};

fn require_ok<T, E: std::fmt::Debug>(result: Result<T, E>) -> T {
    match result {
        Ok(value) => value,
        Err(error) => panic!("unexpected error: {error:?}"),
    }
}

fn intended_device() -> DeviceId {
    let ordinal = match std::env::var("ATLAS_ROCM_TEST_ORDINAL") {
        Ok(value) => match value.parse::<u32>() {
            Ok(parsed) => parsed,
            Err(error) => panic!("invalid ROCm ordinal {value:?}: {error:?}"),
        },
        Err(_) => 0,
    };
    DeviceId::new(BackendKind::Rocm, ordinal)
}

fn bf16_prefix_to_f32(bytes: &[u8]) -> Vec<u8> {
    bytes
        .chunks_exact(2)
        .flat_map(|pair| {
            let bits = u32::from(u16::from_le_bytes([pair[0], pair[1]])) << 16;
            f32::from_bits(bits).to_le_bytes()
        })
        .collect()
}

#[test]
#[ignore = "requires the local 149 GiB DeepSeek-V4-Flash checkpoint and an accessible ROCm device"]
fn real_deepseek_embedding_executes_one_bf16_row_through_runtime() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../models/DeepSeek-V4-Flash");
    let index_started = Instant::now();
    let checkpoint = require_ok(CheckpointIndex::open(CheckpointSource::Manifest(
        root.join("model.safetensors.index.json"),
    )));
    let index_elapsed = index_started.elapsed();
    let build_started = Instant::now();
    let config_bytes = require_ok(fs::read(root.join("config.json")));
    let config: DeepSeekV4FlashConfig = require_ok(serde_json::from_slice(&config_bytes));
    let plan = require_ok(DeepSeekV4FlashAdapter.build_plan(&config, &checkpoint));
    let build_elapsed = build_started.elapsed();
    let operation = match plan.operations().first() {
        Some(value) => value,
        None => panic!("DeepSeek plan has no embedding operation"),
    };
    let group = match operation.required_weight_groups().next() {
        Some(value) => value,
        None => panic!("DeepSeek embedding operation has no weight group"),
    };
    let tensor = match plan
        .weight_group(group)
        .and_then(|value| value.tensors().next())
    {
        Some(value) => match plan.tensor(value) {
            Some(tensor) => tensor,
            None => panic!("DeepSeek embedding tensor is absent from the plan"),
        },
        None => panic!("DeepSeek embedding group has no tensor"),
    };
    assert_eq!(tensor.stored_dtype(), StoredDType::Bf16);
    assert_eq!(tensor.shape().len(), 2);
    let vocabulary = tensor.shape()[0];
    let hidden_size = tensor.shape()[1];
    let weight_bytes = match vocabulary
        .checked_mul(hidden_size)
        .and_then(|elements| elements.checked_mul(2))
    {
        Some(value) => value,
        None => panic!("DeepSeek embedding byte geometry overflowed"),
    };
    // The adapter declares the residual streams: the embedding is replicated into
    // each stream, so the activation holds `streams` rows of `hidden_size` F32.
    let streams = u64::from(plan.residual_streams().get());
    let activation_bytes = match hidden_size
        .checked_mul(4)
        .and_then(|row_bytes| row_bytes.checked_mul(streams))
    {
        Some(value) => value,
        None => panic!("DeepSeek activation byte geometry overflowed"),
    };
    let tensor_id = tensor.id();

    let devices = require_ok(RocmBackend::new().enumerate_devices());
    let device = require_ok(select_device(
        &devices,
        DeviceSelection::Exact(intended_device()),
    ));
    let selected_name = device.name().to_owned();
    let selected_ordinal = device.ordinal();
    let selected_architecture = device.architecture().unwrap_or("-").to_owned();
    let backend = require_ok(RocmDeviceMemory::open(device));
    let capacity = require_ok(RuntimeDeviceCapacity::new(
        DeviceStoreCapacity::new(weight_bytes),
        ActivationStoreCapacity::new(activation_bytes),
    ));
    let mut runtime = require_ok(Runtime::new(
        plan,
        checkpoint,
        HostStoreCapacity::new(weight_bytes),
        capacity,
        backend,
    ));

    let host_started = Instant::now();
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
    let host_elapsed = host_started.elapsed();
    let token = TokenId::new(1);
    let prefix_elements = usize::try_from(hidden_size.min(8)).unwrap_or(8);
    let row_start_u64 = match token
        .value()
        .checked_mul(hidden_size)
        .and_then(|elements| elements.checked_mul(2))
    {
        Some(value) => value,
        None => panic!("DeepSeek oracle row offset overflowed"),
    };
    let row_start = match usize::try_from(row_start_u64) {
        Ok(value) => value,
        Err(error) => panic!("DeepSeek oracle row offset is not host-sized: {error:?}"),
    };
    let prefix_bytes = prefix_elements * 2;
    let host_tensor = match runtime.host_store().tensor(group, tensor_id) {
        Some(value) => value,
        None => panic!("host-staged DeepSeek embedding tensor is absent"),
    };
    let expected = bf16_prefix_to_f32(&host_tensor.bytes()[row_start..row_start + prefix_bytes]);

    let device_started = Instant::now();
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
    let device_elapsed = device_started.elapsed();
    let execution_started = Instant::now();
    let activation = match require_ok(runtime.execute_embedding_scheduler_action(
        SchedulerAction::Execute {
            operation_index: 0,
            input: OperationInput::Token {
                execution: atlas_core::ExecutionContext::new(
                    atlas_core::ExecutionTraceId::new(1),
                    token,
                    atlas_core::TokenPosition::new(0),
                ),
            },
        },
    )) {
        SchedulerActionOutcome::Executed { activation, .. } => activation,
        other => panic!("unexpected DeepSeek embedding outcome: {other:?}"),
    };
    let execution_elapsed = execution_started.elapsed();
    let stored = match runtime.activation_store().activation(activation) {
        Some(value) => value,
        None => panic!("DeepSeek embedding activation was not published"),
    };
    let span = stored.span();
    let allocation = match stored.allocations().get(span.allocation_index()) {
        Some(value) => value.allocation(),
        None => panic!("DeepSeek activation allocation is absent"),
    };
    assert_eq!(span.length(), activation_bytes);
    let mut actual = Vec::new();
    for stream in 0..streams {
        actual = require_ok(runtime.device_memory().read_allocation_bytes(
            allocation,
            span.offset() + stream * hidden_size * 4,
            u64::try_from(expected.len()).unwrap_or(u64::MAX),
        ));
        assert_eq!(actual, expected, "stream {stream}");
    }

    require_ok(runtime.evict_activation(activation));
    require_ok(runtime.evict_device_group(group));
    println!(
        "real DeepSeek embedding: device={selected_name} ordinal={selected_ordinal} architecture={selected_architecture} index_us={} build_us={} ensure_host_us={} ensure_device_us={} execute_us={} weight_bytes={weight_bytes} activation_bytes={activation_bytes} compared_bytes={}",
        index_elapsed.as_micros(),
        build_elapsed.as_micros(),
        host_elapsed.as_micros(),
        device_elapsed.as_micros(),
        execution_elapsed.as_micros(),
        actual.len()
    );
}
