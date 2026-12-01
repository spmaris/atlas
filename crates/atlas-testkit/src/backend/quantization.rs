use atlas_backend::*;
use atlas_core::StoredDType;

pub use crate::ok;

pub fn bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|v| v.to_le_bytes()).collect()
}

pub fn same_bits(actual: &[f32], expected: &[f32], name: &str) {
    assert_eq!(actual.len(), expected.len(), "{name}");
    for (index, (a, e)) in actual.iter().zip(expected).enumerate() {
        let equal = a.to_bits() == e.to_bits() || (a.is_nan() && e.is_nan());
        assert!(
            equal,
            "{name}[{index}]: {a} ({:#x}) vs {e} ({:#x})",
            a.to_bits(),
            e.to_bits()
        );
    }
}

pub fn values(seed: u64, count: usize, amplitude: f32) -> Vec<f32> {
    let mut state = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    (0..count)
        .map(|_| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let unit = ((state >> 40) as f32) / ((1u64 << 24) as f32);
            (unit * 2.0 - 1.0) * amplitude
        })
        .collect()
}

mod drivers;
mod oracle;
mod probes;

pub use drivers::*;
pub use oracle::*;
pub use probes::*;
