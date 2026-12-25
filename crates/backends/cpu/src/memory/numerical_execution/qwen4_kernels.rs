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

fn usize_of(value: u64) -> Result<usize, BackendError> {
    device_length_to_usize(value)
}
