/// Unscaled E2M1 value of one nibble. The block scale is applied to the whole
/// 32-column partial sum, not to each element.
pub(crate) fn decode_e2m1(nibble: u8) -> f32 {
    let magnitude = [0., 0.5, 1., 1.5, 2., 3., 4., 6.][usize::from(nibble & 7)];
    if nibble & 8 == 0 {
        magnitude
    } else {
        -magnitude
    }
}

/// UE8M0 scale byte: 2^(byte-127), with byte 0 as 2^-127 and 255 as NaN.
pub(crate) fn decode_ue8m0(scale: u8) -> f32 {
    match scale {
        0 => f32::from_bits(0x00400000),
        255 => f32::NAN,
        s => f32::from_bits(u32::from(s) << 23),
    }
}
