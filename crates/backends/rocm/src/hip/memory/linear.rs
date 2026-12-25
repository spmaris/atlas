use std::os::raw::c_void;

use atlas_backend::{LinearExecutionBackend, LinearExecutionOperation, LinearGeometry};

use super::*;

/// Width of the partial sums of a product without activation scales.
const ACCUMULATION_COLUMNS: u64 = 128;

impl LinearExecutionBackend for RocmDeviceMemory {
    fn execute_linear_to_f32(
        &mut self,
        input: DeviceAllocationView<'_, Self::Allocation>,
        weights: DeviceAllocationView<'_, Self::Allocation>,
        columns: u64,
        rows: u64,
        dtype: StoredDType,
        mut output: DeviceAllocationViewMut<'_, Self::Allocation>,
    ) -> Result<(), BackendError> {
        let dtype_code = match dtype {
            StoredDType::F32 => 1,
            StoredDType::Bf16 => 2,
            _ => {
                return self.launch_wide_linear(
                    &input,
                    None,
                    &weights,
                    [columns, rows],
                    dtype,
                    &mut output,
                );
            }
        };
        let geometry = match LinearGeometry::new(columns, rows, dtype) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        match geometry.validate_views(self.device.id(), &input, &weights, dtype, &output) {
            Ok(()) => {}
            Err(error) => return Err(error),
        }
        let i = match input.allocation().resource.as_ref() {
            Some(value) => value,
            None => {
                return Err(BackendError::AllocationAlreadyReleased {
                    device: input.device_id(),
                });
            }
        };
        let w = match weights.allocation().resource.as_ref() {
            Some(value) => value,
            None => {
                return Err(BackendError::AllocationAlreadyReleased {
                    device: weights.device_id(),
                });
            }
        };
        let offset = output.offset();
        let device = output.device_id();
        let o = match output.allocation_mut().resource.as_ref() {
            Some(value) => value,
            None => return Err(BackendError::AllocationAlreadyReleased { device }),
        };
        match bind_device(self.ordinal) {
            Ok(()) => {}
            Err(error) => return Err(error),
        }
        // SAFETY: checked views prove live allocations, same device, aligned
        // exact spans and checked geometry. Immutable inputs and unique staged
        // output stay owned through launch; runtime synchronizes before publish.
        let status = unsafe {
            super::super::ffi::atlas_hip_linear_to_f32_v1(
                i.pointer,
                input.offset(),
                w.pointer,
                weights.offset(),
                columns,
                rows,
                dtype_code,
                o.pointer,
                offset,
            )
        };
        linear_status(LinearExecutionOperation::Execute, status)
    }

    fn execute_linear_with_activation_scales_to_f32(
        &mut self,
        input: DeviceAllocationView<'_, Self::Allocation>,
        activation_scales: DeviceAllocationView<'_, Self::Allocation>,
        weights: DeviceAllocationView<'_, Self::Allocation>,
        activation_block: u64,
        columns: u64,
        rows: u64,
        dtype: StoredDType,
        mut output: DeviceAllocationViewMut<'_, Self::Allocation>,
    ) -> Result<(), BackendError> {
        self.launch_wide_linear(
            &input,
            Some((&activation_scales, activation_block)),
            &weights,
            [columns, rows],
            dtype,
            &mut output,
        )
    }
}

fn live(
    view: &DeviceAllocationView<'_, RocmAllocation>,
) -> Result<(*mut c_void, u64), BackendError> {
    match view.allocation().resource.as_ref() {
        Some(value) => Ok((value.pointer, view.offset())),
        None => Err(BackendError::AllocationAlreadyReleased {
            device: view.device_id(),
        }),
    }
}

impl RocmDeviceMemory {
    /// The kernel that also takes Q8Block32 weights and activation scales. It
    /// is separate so that the plain F32/BF16 kernel keeps its own code.
    fn launch_wide_linear(
        &mut self,
        input: &DeviceAllocationView<'_, RocmAllocation>,
        activation_scales: Option<(&DeviceAllocationView<'_, RocmAllocation>, u64)>,
        weights: &DeviceAllocationView<'_, RocmAllocation>,
        [columns, rows]: [u64; 2],
        dtype: StoredDType,
        output: &mut DeviceAllocationViewMut<'_, RocmAllocation>,
    ) -> Result<(), BackendError> {
        let dtype_code = match dtype {
            StoredDType::F32 => 1,
            StoredDType::Bf16 => 2,
            StoredDType::Q8Block32 => 3,
            _ => {
                return Err(BackendError::UnsupportedLinearDType {
                    stored_dtype: dtype,
                });
            }
        };
        let geometry = match LinearGeometry::new(columns, rows, dtype) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        match geometry.validate_views(self.device.id(), input, weights, dtype, output) {
            Ok(()) => {}
            Err(error) => return Err(error),
        }
        let (scales, scales_offset, block) = match activation_scales {
            Some((view, block)) => {
                match geometry.validate_activation_scales(self.device.id(), view, block) {
                    Ok(()) => {}
                    Err(error) => return Err(error),
                }
                match live(view) {
                    Ok((scales, offset)) => (scales, offset, block),
                    Err(error) => return Err(error),
                }
            }
            None => (std::ptr::null_mut(), 0, ACCUMULATION_COLUMNS),
        };
        let ((x, x_offset), (w, w_offset)) = match (live(input), live(weights)) {
            (Ok(x), Ok(w)) => (x, w),
            (Err(error), _) | (_, Err(error)) => return Err(error),
        };
        let (y, y_offset) = match live(&output.as_view()) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        match bind_device(self.ordinal) {
            Ok(()) => {}
            Err(error) => return Err(error),
        }
        // SAFETY: checked views prove live allocations, same device, aligned
        // exact spans and checked geometry; a null `scales` means none.
        // Immutable inputs and the unique staged output stay owned through
        // launch; the runtime synchronizes before it publishes the output.
        let status = unsafe {
            super::super::ffi::atlas_hip_wide_linear_to_f32_v1(
                x,
                x_offset,
                scales,
                scales_offset,
                block,
                w,
                w_offset,
                columns,
                rows,
                dtype_code,
                y,
                y_offset,
            )
        };
        linear_status(LinearExecutionOperation::Execute, status)
    }
}

fn linear_status(operation: LinearExecutionOperation, status: i32) -> Result<(), BackendError> {
    if status == 0 {
        return Ok(());
    }
    let (name, message) = hip_error_text(status);
    Err(BackendError::HipLinearStatus {
        operation,
        status,
        name,
        message,
    })
}
