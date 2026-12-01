#![cfg(feature = "rocm")]
#[path = "../../atlas-backend-cpu/tests/support/block_scaled_fp8.rs"]
mod support;

use atlas_backend::*;
use atlas_backend_cpu::*;
use atlas_backend_rocm::*;
use support::*;

#[test]
#[ignore = "requires ROCm ordinal 0 and /dev/kfd"]
fn rocm_block_scaled_fp8_matches_cpu_bit_for_bit() {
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
    let mut gpu = ok(RocmDeviceMemory::open(device));
    let mut cpu = ReferenceDeviceMemory::new();
    let started = std::time::Instant::now();
    let mut bytes_processed = 0_u64;
    let mut max_ulp = 0_u32;
    let mut mismatches = 0_u32;
    let fixtures = all_fixtures();
    for fixture in &fixtures {
        let expected = evaluate(&mut cpu, fixture);
        let actual = evaluate(&mut gpu, fixture);
        let geometry = ok(BlockScaledFp8Geometry::new(
            fixture.in_features,
            fixture.out_features,
        ));
        bytes_processed += geometry.input_bytes()
            + geometry.weight_bytes()
            + geometry.scale_bytes()
            + geometry.output_bytes();
        assert_eq!(actual.len(), expected.len());
        for (i, (a, e)) in actual.iter().zip(&expected).enumerate() {
            if e.is_nan() && a.is_nan() {
                continue;
            }
            if a.to_bits() != e.to_bits() {
                mismatches += 1;
                let distance = if a.is_finite() && e.is_finite() {
                    ordered_bits(*a).abs_diff(ordered_bits(*e))
                } else {
                    u32::MAX
                };
                max_ulp = max_ulp.max(distance);
                println!(
                    "MISMATCH {}[{i}]: rocm {a:e} cpu {e:e} ulp {distance}",
                    fixture.name
                );
            }
        }
    }
    println!(
        "rocm_block_scaled_fp8 fixtures={} bytes_processed={bytes_processed} mismatches={mismatches} max_ulp={max_ulp} elapsed_us={}",
        fixtures.len(),
        started.elapsed().as_micros()
    );
    assert_eq!(
        mismatches, 0,
        "ROCm must be bit-identical to the CPU reference"
    );
}

fn ordered_bits(value: f32) -> u32 {
    let bits = value.to_bits();
    if bits & 0x8000_0000 != 0 {
        !bits
    } else {
        bits | 0x8000_0000
    }
}
