//! Decoding of one stored matrix row to F32, exact for every accepted type.

use atlas_backend::BackendError;
use atlas_core::{Q8_BLOCK_COLUMNS, StoredDType};

/// The F32 value of an F16 bit pattern. Every F16 value is an F32 value.
fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits >> 15) << 31;
    let exponent = u32::from(bits >> 10) & 0x1f;
    let mantissa = u32::from(bits) & 0x3ff;
    match exponent {
        // Zero and subnormals: `mantissa * 2^-24`, exact in F32.
        0 => {
            let magnitude = f32::from(bits & 0x3ff) * f32::from_bits((127 - 24) << 23);
            f32::from_bits(sign | magnitude.to_bits())
        }
        0x1f => f32::from_bits(sign | 0x7f80_0000 | (mantissa << 13)),
        _ => f32::from_bits(sign | ((exponent + 112) << 23) | (mantissa << 13)),
    }
}

/// Appends the elements of `row` to `values`. A Q8Block32 row is its codes
/// followed by one little-endian F16 scale per 32 codes; an element is the
/// product `code * scale`, whose at most 19 significant bits F32 holds exactly.
pub(super) fn decode_row(
    row: &[u8],
    dtype: StoredDType,
    values: &mut Vec<f32>,
) -> Result<(), BackendError> {
    match dtype {
        StoredDType::F32 => values.extend(
            row.as_chunks::<4>()
                .0
                .iter()
                .map(|bytes| f32::from_le_bytes(*bytes)),
        ),
        StoredDType::Bf16 => values.extend(
            row.as_chunks::<2>()
                .0
                .iter()
                .map(|bytes| f32::from_bits(u32::from(u16::from_le_bytes(*bytes)) << 16)),
        ),
        StoredDType::Q8Block32 => {
            const BLOCK: usize = Q8_BLOCK_COLUMNS as usize;
            let blocks = row.len() / (BLOCK + 2);
            let (codes, scales) = row.split_at(blocks * BLOCK);
            for (codes, scale) in codes
                .as_chunks::<BLOCK>()
                .0
                .iter()
                .zip(scales.as_chunks::<2>().0)
            {
                let scale = f16_to_f32(u16::from_le_bytes(*scale));
                values.extend(
                    codes
                        .iter()
                        .map(|code| f32::from(code.cast_signed()) * scale),
                );
            }
        }
        _ => {
            return Err(BackendError::UnsupportedLinearDType {
                stored_dtype: dtype,
            });
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests;
