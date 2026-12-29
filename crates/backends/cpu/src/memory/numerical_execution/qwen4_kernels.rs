use super::*;
use crate::qwen4::{Matrix, Rounding, Weights};

mod attention;
mod attention_sums;
mod block_scaled_e2m1;
mod elementwise;
mod gated_delta_net;
mod hyper;
mod linear;
mod linear_arithmetic;
mod ngram;
mod packed_routed_experts;
mod recurrence_arithmetic;
mod summation;

fn rounding(precision: atlas_core::ActivationPrecision) -> Rounding {
    Rounding::new(numerical::rounds_to_bf16(precision))
}

fn read_f32(
    view: &DeviceAllocationView<'_, ReferenceAllocation>,
) -> Result<Vec<f32>, BackendError> {
    match source(view) {
        Ok(bytes) => Ok(f32_vec(bytes)),
        Err(e) => Err(e),
    }
}

fn read_weights<'a>(
    view: &'a DeviceAllocationView<'_, ReferenceAllocation>,
    dtype: StoredDType,
) -> Result<Weights<'a>, BackendError> {
    match source(view) {
        Ok(bytes) => Weights::new(bytes, dtype),
        Err(e) => Err(e),
    }
}

/// A weight matrix: I8 codes when `row_scales` is present, else `dtype` floats.
fn read_matrix<'a>(
    view: &'a DeviceAllocationView<'_, ReferenceAllocation>,
    row_scales: Option<&'a DeviceAllocationView<'_, ReferenceAllocation>>,
    dtype: StoredDType,
) -> Result<Matrix<'a>, BackendError> {
    let scales = match row_scales {
        Some(scales) => scales,
        None => {
            return match read_weights(view, dtype) {
                Ok(weights) => Ok(Matrix::from(weights)),
                Err(e) => Err(e),
            };
        }
    };
    match (source(view), source(scales)) {
        (Ok(codes), Ok(scales)) => Ok(Matrix::int8(codes, scales)),
        (Err(e), _) | (_, Err(e)) => Err(e),
    }
}

fn read_f32_weights(
    view: &DeviceAllocationView<'_, ReferenceAllocation>,
    dtype: StoredDType,
) -> Result<Vec<f32>, BackendError> {
    match read_weights(view, dtype) {
        Ok(weights) => Ok(weights.to_vec()),
        Err(e) => Err(e),
    }
}

fn write_f32(
    view: &mut DeviceAllocationViewMut<'_, ReferenceAllocation>,
    values: &[f32],
) -> Result<(), BackendError> {
    match destination(view) {
        Ok(bytes) => {
            put_all(bytes, values);
            Ok(())
        }
        Err(e) => Err(e),
    }
}

fn read_mut_f32(
    view: &mut DeviceAllocationViewMut<'_, ReferenceAllocation>,
) -> Result<Vec<f32>, BackendError> {
    match destination(view) {
        Ok(bytes) => Ok(f32_vec(bytes)),
        Err(e) => Err(e),
    }
}

/// The elements of a stored attention row, widened to F32: a BF16 element is the
/// upper half of the F32 bits.
fn stored_vec(bytes: &[u8], precision: atlas_core::ActivationPrecision) -> Vec<f32> {
    match precision {
        atlas_core::ActivationPrecision::F32 => f32_vec(bytes),
        atlas_core::ActivationPrecision::Bf16 => {
            let (chunks, _) = bytes.as_chunks::<2>();
            chunks
                .iter()
                .map(|c| f32::from_bits(u32::from(u16::from_le_bytes(*c)) << 16))
                .collect()
        }
    }
}

/// The bytes of `values` as `precision` stores them. Nothing is rounded: under
/// BF16 a value with any of its low 16 bits set is refused.
fn stored_bytes_of(
    values: &[f32],
    precision: atlas_core::ActivationPrecision,
) -> Result<Vec<u8>, BackendError> {
    match precision {
        atlas_core::ActivationPrecision::F32 => {
            Ok(values.iter().flat_map(|v| v.to_le_bytes()).collect())
        }
        atlas_core::ActivationPrecision::Bf16 => {
            let mut bytes = Vec::with_capacity(values.len() * 2);
            for value in values {
                let bits = value.to_bits();
                if bits & 0xFFFF != 0 {
                    return Err(BackendError::NotExactBf16);
                }
                bytes.extend_from_slice(&((bits >> 16) as u16).to_le_bytes());
            }
            Ok(bytes)
        }
    }
}

fn read_stored(
    view: &DeviceAllocationView<'_, ReferenceAllocation>,
    precision: atlas_core::ActivationPrecision,
) -> Result<Vec<f32>, BackendError> {
    match source(view) {
        Ok(bytes) => Ok(stored_vec(bytes, precision)),
        Err(e) => Err(e),
    }
}

fn read_mut_stored(
    view: &mut DeviceAllocationViewMut<'_, ReferenceAllocation>,
    precision: atlas_core::ActivationPrecision,
) -> Result<Vec<f32>, BackendError> {
    match destination(view) {
        Ok(bytes) => Ok(stored_vec(bytes, precision)),
        Err(e) => Err(e),
    }
}

/// `read_mut_stored` of attention keys or values, in either placement.
fn read_cache_rows(
    view: &mut DeviceAllocationViewMut<'_, ReferenceAllocation>,
    precision: atlas_core::ActivationPrecision,
) -> Result<Vec<f32>, BackendError> {
    match rows_destination(view) {
        Ok(bytes) => Ok(stored_vec(bytes, precision)),
        Err(e) => Err(e),
    }
}

/// `write_bytes` of attention keys or values, in either placement.
fn write_cache_rows(
    view: &mut DeviceAllocationViewMut<'_, ReferenceAllocation>,
    bytes: &[u8],
) -> Result<(), BackendError> {
    match rows_destination(view) {
        Ok(target) => {
            target.copy_from_slice(bytes);
            Ok(())
        }
        Err(e) => Err(e),
    }
}

/// Writes bytes that `stored_bytes_of` made from a span of the view's own length.
fn write_bytes(
    view: &mut DeviceAllocationViewMut<'_, ReferenceAllocation>,
    bytes: &[u8],
) -> Result<(), BackendError> {
    match destination(view) {
        Ok(target) => {
            target.copy_from_slice(bytes);
            Ok(())
        }
        Err(e) => Err(e),
    }
}

fn usize_of(value: u64) -> Result<usize, BackendError> {
    device_length_to_usize(value)
}
