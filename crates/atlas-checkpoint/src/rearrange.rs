//! Lossless changes between ggml's blocks and the layouts the Atlas kernels
//! read. No value is rounded, except as [`decode_q5_k_blocks`] says.

use atlas_core::{Q8_BLOCK_BYTES, Q8_BLOCK_COLUMNS, f16_to_f32};

/// A ggml MXFP4 block: one scale byte, then 32 four-bit codes, code `j` in the
/// low and code `j + 16` in the high nibble of byte `j`.
pub(crate) const MXFP4_BLOCK_BYTES: usize = 17;
/// The codes of one block in the Atlas order: codes `2i` and `2i + 1` in the
/// low and high nibble of byte `i`.
pub(crate) const MXFP4_CODE_BYTES: usize = 16;

const Q8_BLOCK: usize = Q8_BLOCK_BYTES as usize;
const Q8_COLUMNS: usize = Q8_BLOCK_COLUMNS as usize;

/// Joins the low nibbles of eight bytes to four bytes, the earlier byte in the
/// low nibble.
const fn pack_low_nibbles(bytes: u64) -> u64 {
    let low = bytes & 0x0f0f_0f0f_0f0f_0f0f;
    let pairs = (low | (low >> 4)) & 0x00ff_00ff_00ff_00ff;
    let words = (pairs | (pairs >> 8)) & 0x0000_ffff_0000_ffff;
    (words | (words >> 16)) & 0x0000_0000_ffff_ffff
}

const fn reorder_mxfp4_codes(block: &[u8; MXFP4_CODE_BYTES]) -> [u8; MXFP4_CODE_BYTES] {
    // Byte 0 is the least significant byte of the number.
    let bytes = u128::from_le_bytes(*block);
    let (first, second) = (bytes as u64, (bytes >> 64) as u64);
    let low = pack_low_nibbles(first) | (pack_low_nibbles(second) << 32);
    let high = pack_low_nibbles(first >> 4) | (pack_low_nibbles(second >> 4) << 32);
    (low as u128 | ((high as u128) << 64)).to_le_bytes()
}

/// Writes the codes of whole MXFP4 blocks to `codes`, 16 bytes per block.
pub(crate) fn extract_mxfp4_codes(blocks: &[u8], codes: &mut [u8]) {
    let (blocks, _) = blocks.as_chunks::<MXFP4_BLOCK_BYTES>();
    let (targets, _) = codes.as_chunks_mut::<MXFP4_CODE_BYTES>();
    for ([_, packed @ ..], target) in blocks.iter().zip(targets) {
        *target = reorder_mxfp4_codes(packed);
    }
}

/// Writes the scale bytes of whole MXFP4 blocks to `scales`, one per block.
pub(crate) fn extract_mxfp4_scales(blocks: &[u8], scales: &mut [u8]) {
    let (blocks, _) = blocks.as_chunks::<MXFP4_BLOCK_BYTES>();
    for (block, scale) in blocks.iter().zip(scales) {
        *scale = block[0];
    }
}

/// Turns rows of Q8_0 blocks (F16 scale, 32 codes) into rows that hold all
/// codes and then all scales. `target` has the length of `blocks`, which is a
/// whole number of rows of `row_blocks` blocks.
pub(crate) fn split_q8_rows(blocks: &[u8], row_blocks: usize, target: &mut [u8]) {
    let row_bytes = row_blocks * Q8_BLOCK;
    if row_bytes == 0 {
        return;
    }
    for (row, target) in blocks
        .chunks_exact(row_bytes)
        .zip(target.chunks_exact_mut(row_bytes))
    {
        let (codes, scales) = target.split_at_mut(row_blocks * Q8_COLUMNS);
        let (row, _) = row.as_chunks::<Q8_BLOCK>();
        let (codes, _) = codes.as_chunks_mut::<Q8_COLUMNS>();
        let (scales, _) = scales.as_chunks_mut::<2>();
        for (([low, high, values @ ..], codes), scale) in row.iter().zip(codes).zip(scales) {
            *codes = *values;
            *scale = [*low, *high];
        }
    }
}

/// Writes the F32 values of whole Q8_0 blocks: code times scale, which F32 holds
/// exactly.
pub(crate) fn decode_q8_blocks(blocks: &[u8], values: &mut [u8]) {
    let (blocks, _) = blocks.as_chunks::<Q8_BLOCK>();
    let (targets, _) = values.as_chunks_mut::<{ Q8_COLUMNS * 4 }>();
    for ([low, high, codes @ ..], target) in blocks.iter().zip(targets) {
        let scale = f16_to_f32(u16::from_le_bytes([*low, *high]));
        let (target, _) = target.as_chunks_mut::<4>();
        for (code, value) in codes.iter().zip(target) {
            *value = (f32::from(i8::from_le_bytes([*code])) * scale).to_le_bytes();
        }
    }
}

/// A ggml Q5_K block: eight 4-bit scales and minima of 32 columns packed into 12
/// bytes, the low four bits of all codes, their fifth bits, and the F16 factors
/// of the scales and of the minima. The order here is that of the file: F16
/// scale factor, F16 minimum factor, packed scales and minima, fifth bits, low
/// bits.
pub(crate) const Q5_K_BLOCK_BYTES: usize = 176;
pub(crate) const Q5_K_COLUMNS: usize = 256;

/// The eight 6-bit scales and the eight 6-bit minima of a Q5_K block.
const fn unpack_q5_k_scales(packed: &[u8; 12]) -> ([u8; 8], [u8; 8]) {
    let mut scales = [0; 8];
    let mut minima = [0; 8];
    let mut at = 0;
    while at < 4 {
        // Four scales, four minima, then the low nibbles of the other eight,
        // whose upper two bits are the upper two bits of the first eight.
        let (scale, minimum, low) = (packed[at], packed[at + 4], packed[at + 8]);
        scales[at] = scale & 0x3f;
        minima[at] = minimum & 0x3f;
        scales[at + 4] = (low & 0x0f) | ((scale >> 6) << 4);
        minima[at + 4] = (low >> 4) | ((minimum >> 6) << 4);
        at += 1;
    }
    (scales, minima)
}

/// Writes the F32 values of whole Q5_K blocks, `code * scale - minimum`. Both
/// products are exact, so the difference is rounded once, as in ggml.
pub(crate) fn decode_q5_k_blocks(blocks: &[u8], values: &mut [u8]) {
    let (blocks, _) = blocks.as_chunks::<Q5_K_BLOCK_BYTES>();
    let (targets, _) = values.as_chunks_mut::<{ Q5_K_COLUMNS * 4 }>();
    for (block, target) in blocks.iter().zip(targets) {
        let [a, b, c, d, rest @ ..] = block;
        let scale_factor = f16_to_f32(u16::from_le_bytes([*a, *b]));
        let minimum_factor = f16_to_f32(u16::from_le_bytes([*c, *d]));
        let (packed, codes) = rest.split_at(12);
        let (fifth_bits, low_bits) = codes.split_at(32);
        let mut twelve = [0; 12];
        twelve.copy_from_slice(packed);
        let (scales, minima) = unpack_q5_k_scales(&twelve);
        let (target, _) = target.as_chunks_mut::<4>();
        for (group, target) in target.as_chunks_mut::<32>().0.iter_mut().enumerate() {
            let scale = scale_factor * f32::from(scales[group]);
            let minimum = minimum_factor * f32::from(minima[group]);
            // Two groups share 32 bytes of low bits, the second in the high nibbles.
            let low = &low_bits[group / 2 * 32..][..32];
            for ((low, fifth), value) in low.iter().zip(fifth_bits).zip(target) {
                let code = ((low >> (4 * (group % 2))) & 0x0f) | (((fifth >> group) & 1) << 4);
                *value = (scale * f32::from(code) - minimum).to_le_bytes();
            }
        }
    }
}

/// Widens little-endian BF16 values to F32.
pub(crate) fn widen_bf16(values: &[u8], target: &mut [u8]) {
    let (values, _) = values.as_chunks::<2>();
    let (targets, _) = target.as_chunks_mut::<4>();
    for ([low, high], target) in values.iter().zip(targets) {
        *target = [0, 0, *low, *high];
    }
}

/// Sign-extends little-endian I32 values to I64.
pub(crate) fn widen_i32(values: &[u8], target: &mut [u8]) {
    let (values, _) = values.as_chunks::<4>();
    let (targets, _) = target.as_chunks_mut::<8>();
    for (value, target) in values.iter().zip(targets) {
        *target = i64::from(i32::from_le_bytes(*value)).to_le_bytes();
    }
}

#[cfg(test)]
mod tests;
