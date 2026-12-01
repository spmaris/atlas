use super::*;

/// A 128-element block whose first element is 448 (so the scale is exactly 1)
/// followed by `probe` values and zero padding: the decoded output reads back
/// `decode(encode(probe))` directly.
pub fn unit_scale_block(probe: &[f32]) -> Vec<f32> {
    let mut block = vec![0.0_f32; 128];
    block[0] = 448.0;
    block[1..=probe.len()].copy_from_slice(probe);
    block
}

pub fn encode_probe_values() -> Vec<f32> {
    let table: Vec<f32> = (0..0x7f).map(oracle_e4m3_decode).collect();
    let mut probes = vec![];
    for pair in table.windows(2) {
        let midpoint = (pair[0] + pair[1]) / 2.0;
        for value in [
            pair[0],
            midpoint,
            f32::from_bits(midpoint.to_bits() - 1),
            f32::from_bits(midpoint.to_bits() + 1),
        ] {
            probes.push(value);
            probes.push(-value);
        }
    }
    probes.push(448.0);
    probes
}

pub fn bf16_probe_values() -> Vec<f32> {
    let mut bits = vec![
        0x3F80_0000_u32,
        0x3F80_8000,
        0x3F81_8000,
        0x3F80_7FFF,
        0x3F80_8001,
        0x3F81_7FFF,
        0x3F81_8001,
        0x0000_0001,
        0x0000_7FFF,
        0x0000_8000,
        0x0001_8000,
        0x0000_8001,
        0x007F_FFFF,
        0x0080_0000,
        0x7F7F_FFFF,
        0x7F7F_8000,
        0x7F7F_7FFF,
        0x7F80_0000,
        0xFF80_0000,
        0x7FC0_0000,
        0x7F80_0001,
        0xFFC0_1234,
        0x8000_0000,
        0x0000_0000,
        0x8000_8000,
        0x8001_8000,
        0xFF7F_FFFF,
        0x4049_0FDB,
        0xC2F6_E979,
    ];
    let mut state = 0x2545_f491_u32;
    for _ in 0..4096 {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        bits.push(state);
    }
    bits.into_iter().map(f32::from_bits).collect()
}
