/// E4M3 (sign, 4-bit exponent with bias 7, 3-bit mantissa, subnormals, no
/// infinities): `0x7f` and `0xff` are NaN, the largest finite magnitude is 448.
pub(crate) fn decode_e4m3(code: u8) -> f32 {
    if code & 0x7f == 0x7f {
        return f32::NAN;
    }
    let exponent = u32::from(code >> 3) & 15;
    let mantissa = u32::from(code & 7);
    let sign = u32::from(code & 0x80) << 24;
    if exponent == 0 {
        // mantissa/8 * 2^-6, exact in f32 (2^-9 is f32 bit pattern 0x3b000000).
        let magnitude = mantissa as f32 * f32::from_bits(0x3b00_0000);
        f32::from_bits(magnitude.to_bits() | sign)
    } else {
        f32::from_bits(sign | ((exponent + 120) << 23) | (mantissa << 20))
    }
}
