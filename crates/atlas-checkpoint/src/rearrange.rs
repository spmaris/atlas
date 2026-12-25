//! Lossless changes between ggml's blocks and the layouts the Atlas kernels
//! read. No value is rounded.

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
