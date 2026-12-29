use atlas_backend::DeviceMemoryBackend;
use atlas_backend_cpu::{ReferenceAllocation, ReferenceDeviceMemory};
use atlas_core::ActivationPrecision;
pub use atlas_testkit::ok;
pub fn bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|v| v.to_le_bytes()).collect()
}
pub fn allocation(b: &mut ReferenceDeviceMemory, v: &[u8]) -> ReferenceAllocation {
    let mut a = ok(b.allocate_device_bytes(v.len() as u64));
    ok(b.populate_device_allocation_from_host(&mut a, 0, v));
    a
}
pub fn data(seed: u32, count: usize) -> Vec<f32> {
    (0..count)
        .map(|i| {
            let x = (i as u32)
                .wrapping_mul(2_654_435_761)
                .wrapping_add(seed.wrapping_mul(40_503));
            ((x >> 8) % 2001) as f32 / 250.0 - 4.0
        })
        .collect()
}
pub fn floats(raw: &[u8]) -> Vec<f32> {
    raw.as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}
/// Stored attention row elements widened to F32: a BF16 element is the upper half
/// of the F32 bits.
pub fn widened(raw: &[u8], precision: ActivationPrecision) -> Vec<f32> {
    match precision {
        ActivationPrecision::F32 => floats(raw),
        ActivationPrecision::Bf16 => raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| f32::from_bits(u32::from(u16::from_le_bytes(*c)) << 16))
            .collect(),
    }
}
#[track_caller]
pub fn assert_bits(actual: &[f32], expected: &[f32], context: &str) {
    assert_eq!(actual.len(), expected.len(), "{context}");
    for (i, (a, e)) in actual.iter().zip(expected).enumerate() {
        assert_eq!(
            a.to_bits(),
            e.to_bits(),
            "{context}: element {i}: {a} vs {e}"
        );
    }
}
