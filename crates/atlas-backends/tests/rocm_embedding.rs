#![cfg(feature = "rocm")]

use std::time::Instant;

use atlas_backends::{
    BackendKind, DeviceAllocationView, DeviceAllocationViewMut, DeviceDiscovery, DeviceId,
    DeviceMemoryBackend, DeviceSelection, EmbeddingExecutionBackend, RocmBackend, RocmDeviceMemory,
    select_device,
};
use atlas_core::{StoredDType, TokenId};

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

fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

#[ignore = "requires an accessible ROCm device and /dev/kfd"]
#[test]
fn rocm_embedding_f32_and_bf16_first_last_rows_match_cpu_oracle() {
    let devices = require_ok(RocmBackend::new().enumerate_devices());
    let device = require_ok(select_device(
        &devices,
        DeviceSelection::Exact(intended_device()),
    ));
    let ordinal = device.ordinal();
    let architecture = device.architecture().unwrap_or("-").to_owned();
    let name = device.name().to_owned();
    let mut backend = require_ok(RocmDeviceMemory::open(device));
    let started = Instant::now();

    for (dtype, source, row_bytes) in [
        (
            StoredDType::F32,
            f32_bytes(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
            8_u64,
        ),
        (
            StoredDType::Bf16,
            [0x3f80_u16, 0x4000, 0x4040, 0x4080, 0x40a0, 0x40c0]
                .into_iter()
                .flat_map(u16::to_le_bytes)
                .collect(),
            4_u64,
        ),
    ] {
        let mut weights = require_ok(backend.allocate_device_bytes(row_bytes * 3));
        require_ok(backend.populate_device_allocation_from_host(&mut weights, 0, &source));
        require_ok(backend.synchronize_device_transfers());
        for token in [0_u64, 2] {
            let mut output = require_ok(backend.allocate_device_bytes(8));
            require_ok(backend.execute_embedding_to_f32(
                require_ok(DeviceAllocationView::new(&weights, 0, row_bytes * 3)),
                &[3, 2],
                dtype,
                TokenId::new(token),
                require_ok(DeviceAllocationViewMut::new(&mut output, 0, 8)),
            ));
            require_ok(backend.synchronize_embedding_execution());
            let expected = if token == 0 {
                f32_bytes(&[1.0, 2.0])
            } else {
                f32_bytes(&[5.0, 6.0])
            };
            assert_eq!(
                require_ok(backend.read_allocation_bytes(&output, 0, 8)),
                expected
            );
            require_ok(backend.release_device_allocation(&mut output));
        }
        require_ok(backend.release_device_allocation(&mut weights));
    }
    println!(
        "rocm embedding: ordinal={ordinal} name={name} architecture={architecture} output_bytes=8 elapsed_us={}",
        started.elapsed().as_micros()
    );
}
