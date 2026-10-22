#![cfg(feature = "rocm")]

use std::fs;
use std::time::Instant;

use atlas_backends::{
    BackendKind, DeviceDiscovery, DeviceId, DeviceSelection, ReferenceDeviceMemory, RocmBackend,
    RocmDeviceMemory, select_device,
};
use atlas_checkpoint::{CheckpointIndex, CheckpointSource};
use atlas_core::{ActivationId, ExecutionContext, ExecutionTraceId, TokenId, TokenPosition};
use atlas_models::{
    ModelAdapter,
    synthetic::{SyntheticMoeAdapter, SyntheticMoeConfig},
};
use atlas_runtime::{
    ActivationStoreCapacity, CleanupStatus, DeviceStoreCapacity, HostStoreCapacity, Runtime,
    RuntimeDeviceCapacity, TierState,
};

fn ok<T, E: std::fmt::Debug>(result: Result<T, E>) -> T {
    match result {
        Ok(value) => value,
        Err(error) => panic!("unexpected error: {error:?}"),
    }
}

fn synthetic_tensor_values(name: &str, shape: &[u64]) -> Vec<f32> {
    let count = shape.iter().product::<u64>() as usize;
    let mut values = Vec::with_capacity(count);
    if name == "token_embedding.weight" {
        for index in 0..count {
            let token = (index / 8) as f32;
            let dim = (index % 8) as f32;
            values.push((token + 1.0) * 0.125 + (dim - 3.5) * 0.25);
        }
    } else if name.ends_with(".attention.norm.weight") {
        for index in 0..count {
            let layer = if name.starts_with("layers.0.") {
                0.0_f32
            } else {
                1.0_f32
            };
            values.push(1.0 + 0.05 * (index as f32 + layer));
        }
    } else if name.contains(".attention.") {
        let proj_bias = if name.contains(".query.") {
            0.1_f32
        } else if name.contains(".key.") {
            -0.05_f32
        } else if name.contains(".value.") {
            0.15_f32
        } else {
            0.2_f32
        };
        let layer_scale = if name.starts_with("layers.0.") {
            1.0_f32
        } else {
            0.75_f32
        };
        for index in 0..count {
            let row = index / 8;
            let col = index % 8;
            let diag = if row == col { 0.5_f32 } else { 0.0_f32 };
            let off = (((row * 3 + col * 5) % 7) as f32 - 3.0) * 0.02;
            values.push(layer_scale * (diag + off + proj_bias * 0.05));
        }
    } else if name == "layers.0.router.weight" {
        for expert in 0..8 {
            let boost = match expert {
                5 => 3.0_f32,
                2 => 2.0_f32,
                7 => 0.5_f32,
                _ => -0.25_f32 * (expert as f32 + 1.0),
            };
            for col in 0..8 {
                values.push(if col == 0 {
                    boost
                } else {
                    0.01 * (col as f32) * (expert as f32 + 1.0)
                });
            }
        }
    } else if name == "layers.1.router.weight" {
        for expert in 0..8 {
            let boost = match expert {
                6 => 3.5_f32,
                1 => 1.75_f32,
                4 => 0.25_f32,
                _ => -0.3_f32 * (expert as f32 + 1.0),
            };
            for col in 0..8 {
                values.push(if col == 1 {
                    boost
                } else {
                    0.015 * (col as f32) * (expert as f32 + 1.0)
                });
            }
        }
    } else if name.contains(".experts.") {
        let layer = if name.starts_with("layers.0.") {
            0_usize
        } else {
            1_usize
        };
        let expert = name
            .split(".experts.")
            .nth(1)
            .and_then(|rest| rest.split('.').next())
            .and_then(|digits| digits.parse::<usize>().ok())
            .unwrap_or(0);
        let proj = if name.ends_with(".gate.weight") {
            1.0_f32
        } else if name.ends_with(".up.weight") {
            1.25_f32
        } else {
            0.8_f32
        };
        for index in 0..count {
            let row = index / 8;
            let col = index % 8;
            let diag = if row == col {
                0.2_f32 * proj * (1.0 + 0.1 * expert as f32 + 0.05 * layer as f32)
            } else {
                0.01_f32 * (((row + col + expert + layer) % 5) as f32 - 2.0)
            };
            values.push(diag);
        }
    } else if name == "final_norm.weight" {
        for index in 0..count {
            values.push(1.0 + 0.1 * (index as f32));
        }
    } else if name == "lm_head.weight" {
        for vocab in 0..16 {
            for col in 0..8 {
                let scale = if vocab == 11 {
                    2.5_f32
                } else {
                    ((vocab as f32) - 8.0) * 0.15
                };
                values.push(scale * (1.0 + 0.05 * col as f32));
            }
        }
    } else {
        values.resize(count, 0.0);
    }
    values
}

fn synthetic_tensor_declarations(config: &SyntheticMoeConfig) -> Vec<(String, Vec<u64>)> {
    let h = u64::from(config.hidden_size());
    let v = u64::from(config.vocabulary_size());
    let e = u64::from(config.experts());
    let mut specs = vec![("token_embedding.weight".to_owned(), vec![v, h])];
    for layer in 0..config.layers() {
        specs.push((format!("layers.{layer}.attention.norm.weight"), vec![h]));
        for proj in ["query", "key", "value", "output"] {
            specs.push((
                format!("layers.{layer}.attention.{proj}.weight"),
                vec![h, h],
            ));
        }
        specs.push((format!("layers.{layer}.router.weight"), vec![e, h]));
        for expert in 0..config.experts() {
            for proj in ["gate", "up", "down"] {
                specs.push((
                    format!("layers.{layer}.experts.{expert}.{proj}.weight"),
                    vec![h, h],
                ));
            }
        }
    }
    specs.push(("final_norm.weight".to_owned(), vec![h]));
    specs.push(("lm_head.weight".to_owned(), vec![v, h]));
    specs
}

fn build_synthetic_checkpoint(config: &SyntheticMoeConfig) -> (tempfile::TempDir, CheckpointIndex) {
    let dir = ok(tempfile::tempdir());
    let mut header = serde_json::Map::new();
    let mut payload = Vec::new();
    for (name, shape) in synthetic_tensor_declarations(config) {
        let values = synthetic_tensor_values(&name, &shape);
        let start = payload.len();
        for &value in &values {
            payload.extend_from_slice(&value.to_le_bytes());
        }
        let end = payload.len();
        header.insert(
            name,
            serde_json::json!({
                "dtype": "F32",
                "shape": shape,
                "data_offsets": [start, end]
            }),
        );
    }
    let header_bytes = ok(serde_json::to_vec(&header));
    let mut file_bytes = (header_bytes.len() as u64).to_le_bytes().to_vec();
    file_bytes.extend_from_slice(&header_bytes);
    file_bytes.extend_from_slice(&payload);
    let path = dir.path().join("model.safetensors");
    ok(fs::write(&path, file_bytes));
    let index = ok(CheckpointIndex::open(CheckpointSource::SingleFile(path)));
    (dir, index)
}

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
        .chunks_exact(4)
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
        .chunks_exact(4)
        .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
        .collect()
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
        DeviceSelection::Exact(DeviceId::new(BackendKind::Rocm, ordinal)),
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
        TokenPosition::new(4),
    );

    let (_cpu_dir, cpu_checkpoint) = build_synthetic_checkpoint(&config);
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

    let (_gpu_dir, gpu_checkpoint) = build_synthetic_checkpoint(&config);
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
        "rocm_synthetic_forward selected_token={} checkpoint_bytes={} h2d_bytes={} score_readback_bytes={} logits_readback_bytes=64 bytes_processed={} elapsed_us={elapsed_us}",
        gpu_outcome.selected_token().value(),
        summary.checkpoint_bytes,
        summary.h2d_bytes,
        summary.score_readback_bytes,
        summary.checkpoint_bytes + summary.h2d_bytes + summary.score_readback_bytes + 64
    );
}
