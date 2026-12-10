use super::*;
use crate::qwen4::{Rounding, Weights};

mod attention;
mod block_scaled_e2m1;
mod elementwise;
mod gated_delta_net;
mod hyper;
mod linear;
mod ngram;
mod packed_routed_experts;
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
        Ok(bytes) => Ok(Weights::new(bytes, dtype)),
        Err(e) => Err(e),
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
