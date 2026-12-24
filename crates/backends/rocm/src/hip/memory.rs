use std::os::raw::c_void;

use crate::{
    hip::ffi::{atlas_hip_copy_d2h_v1, atlas_hip_embedding_to_f32_v1, atlas_hip_set_device_v1},
    hip_error_text,
};
use atlas_backend::{
    BackendError, DeviceAllocation, DeviceAllocationView, DeviceAllocationViewMut, DeviceId,
    DeviceInfo, DeviceMemoryOperation, EmbeddingExecutionBackend, EmbeddingExecutionOperation,
    LinearExecutionBackend, LinearExecutionOperation, LinearGeometry,
    implementer::{
        device_memory::{checked_span_end, device_length_to_usize},
        embedding::validate_embedding_geometry,
    },
};
use atlas_core::{StoredDType, TokenId};
mod async_readback;
mod device_memory_backend;
mod greedy_rows;
mod numerical_execution;
mod release;
mod routing_readback;
mod top1_rows;

use release::{ReleaseFailure, release_resource};

fn hip_memory_status(operation: DeviceMemoryOperation, status: i32) -> BackendError {
    let (name, message) = hip_error_text(status);
    BackendError::HipMemoryStatus {
        operation,
        status,
        name,
        message,
    }
}

fn hip_embedding_status(operation: EmbeddingExecutionOperation, status: i32) -> BackendError {
    let (name, message) = hip_error_text(status);
    BackendError::HipEmbeddingStatus {
        operation,
        status,
        name,
        message,
    }
}

/// HIP tracks the current device per thread, so every operation binds before
/// acting rather than assuming the binding performed when the backend opened.
fn bind_device(ordinal: u32) -> Result<(), BackendError> {
    // SAFETY: `atlas_hip_set_device_v1` receives no pointers. It validates the
    // ordinal's width against `int` itself and only mutates HIP's thread-local
    // current-device selection, so there is no memory to invalidate here.
    let status = unsafe { atlas_hip_set_device_v1(ordinal) };
    if status != 0 {
        return Err(hip_memory_status(DeviceMemoryOperation::Bind, status));
    }
    Ok(())
}

/// This type is private and is never cloned or copied, so at most one owner of
/// a given device pointer can exist. It deliberately has no `Drop`: release is
/// fallible and must be reportable, so [`RocmAllocation`] drives it.
struct RocmResource {
    pointer: *mut c_void,
    ordinal: u32,
}

pub struct RocmAllocation {
    device: DeviceId,
    byte_len: u64,
    /// `None` means the allocation owns nothing: it was released, or a failed
    /// `hipFree` leaked it (see [`ReleaseFailure::Leaked`]). It is `Some` only
    /// while `hipFree` has never been attempted on the pointer, which is the
    /// one state in which explicit release or the `Drop` fallback may free it.
    resource: Option<RocmResource>,
}

impl DeviceAllocation for RocmAllocation {
    fn device_id(&self) -> DeviceId {
        self.device
    }

    fn byte_len(&self) -> u64 {
        self.byte_len
    }

    fn is_released(&self) -> bool {
        self.resource.is_none()
    }
}

impl Drop for RocmAllocation {
    fn drop(&mut self) {
        // `take` runs before any release attempt, so a fallback can neither
        // repeat nor recurse: after this the allocation owns nothing.
        let resource = match self.resource.take() {
            None => return,
            Some(value) => value,
        };
        let ordinal = resource.ordinal;
        // Either failure leaks: a resource that was never freed has no later
        // owner to free it, and one whose `hipFree` failed must not be freed.
        let error = match release_resource(resource) {
            Ok(()) => return,
            Err(ReleaseFailure::NotAttempted(_, error)) => error,
            Err(ReleaseFailure::Leaked(error)) => error,
        };
        tracing::error!(
            device_ordinal = ordinal,
            byte_len = self.byte_len,
            error = %error,
            "ROCm device allocation drop fallback failed and leaked device memory"
        );
    }
}

pub struct RocmDeviceMemory {
    device: DeviceInfo,
    ordinal: u32,
    /// Device scratch for kernels that run as several launches; grown on demand, reused by every
    /// later launch on the same (in-order) stream.
    scratch: Option<RocmAllocation>,
    /// Order of long reductions in the Qwen4 kernels (`SummationOrderBackend`).
    summation: atlas_core::Summation,
    linear_arithmetic: atlas_core::LinearArithmetic,
    attention_sums: atlas_core::AttentionSums,
    /// The fast linear kernel's scratch, within the activation reserve of the
    /// device budget.
    fast_scratch: Option<RocmAllocation>,
    /// The fast hyper-connection mix's scratch, likewise within that reserve.
    fast_mix_scratch: Option<RocmAllocation>,
    /// The fast routed experts' scratch, likewise within that reserve.
    fast_experts_scratch: Option<RocmAllocation>,
    /// The split attention's part records, likewise within that reserve.
    split_attention_scratch: numerical_execution::SplitAttentionScratch,
    /// The fast attention's scratch, likewise within that reserve.
    fast_attention_scratch: Option<RocmAllocation>,
    async_readback: async_readback::AsyncReadbackState,
}

impl RocmDeviceMemory {
    pub fn open(device: DeviceInfo) -> Result<Self, BackendError> {
        let backend = device.backend();
        if backend != crate::ROCM_BACKEND {
            return Err(BackendError::UnsupportedMemoryBackend { backend });
        }
        let ordinal = device.ordinal();
        match bind_device(ordinal) {
            Ok(()) => {}
            Err(error) => return Err(error),
        }
        Ok(Self {
            device,
            ordinal,
            scratch: None,
            summation: atlas_core::Summation::Sequential,
            linear_arithmetic: atlas_core::LinearArithmetic::Precise,
            attention_sums: atlas_core::AttentionSums::Ordered,
            fast_scratch: None,
            fast_mix_scratch: None,
            fast_experts_scratch: None,
            split_attention_scratch: numerical_execution::SplitAttentionScratch::Unrequested,
            fast_attention_scratch: None,
            async_readback: async_readback::AsyncReadbackState::new(ordinal),
        })
    }

    /// This exists so backend tests can prove a transfer landed correctly. It
    /// is intentionally not part of the [`DeviceMemoryBackend`] contract and
    /// must not become a runtime data path.
    pub fn read_allocation_bytes(
        &self,
        allocation: &RocmAllocation,
        offset: u64,
        length: u64,
    ) -> Result<Vec<u8>, BackendError> {
        match self.validate_allocation_device(allocation) {
            Ok(()) => {}
            Err(error) => return Err(error),
        }
        let resource = match allocation.resource.as_ref() {
            Some(value) => value,
            None => {
                return Err(BackendError::AllocationAlreadyReleased {
                    device: allocation.device,
                });
            }
        };
        match checked_span_end(offset, length, allocation.byte_len) {
            Ok(_) => {}
            Err(error) => return Err(error),
        }
        let host_length = match device_length_to_usize(length) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        let mut bytes = Vec::new();
        if let Err(source) = bytes.try_reserve_exact(host_length) {
            return Err(BackendError::HostBufferAllocationFailed {
                byte_len: length,
                source,
            });
        }
        bytes.resize(host_length, 0);
        match bind_device(self.ordinal) {
            Ok(()) => {}
            Err(error) => return Err(error),
        }
        // SAFETY: `bytes` is uniquely borrowed and holds exactly `host_length`
        // initialised bytes, which equals `length`. The source span
        // `offset..offset + length` was proven to lie inside the allocation by
        // `checked_span_end`, and `resource.pointer` is live because the
        // allocation still owns it.
        let status =
            unsafe { atlas_hip_copy_d2h_v1(bytes.as_mut_ptr(), resource.pointer, offset, length) };
        if status != 0 {
            return Err(hip_memory_status(
                DeviceMemoryOperation::VerificationReadback,
                status,
            ));
        }
        Ok(bytes)
    }

    fn validate_allocation_device(&self, allocation: &RocmAllocation) -> Result<(), BackendError> {
        if allocation.device == self.device.id() {
            return Ok(());
        }
        Err(BackendError::AllocationDeviceMismatch {
            expected: self.device.id(),
            actual: allocation.device,
        })
    }
}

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
                return Err(BackendError::UnsupportedLinearDType {
                    stored_dtype: dtype,
                });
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
            super::ffi::atlas_hip_linear_to_f32_v1(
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

impl EmbeddingExecutionBackend for RocmDeviceMemory {
    fn execute_embedding_to_f32(
        &mut self,
        weights: DeviceAllocationView<'_, Self::Allocation>,
        shape: &[u64],
        stored_dtype: StoredDType,
        token: TokenId,
        mut output: DeviceAllocationViewMut<'_, Self::Allocation>,
    ) -> Result<(), BackendError> {
        let geometry = match validate_embedding_geometry(
            self.device.id(),
            &weights,
            shape,
            stored_dtype,
            token,
            &output,
        ) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        let input_resource = match weights.allocation().resource.as_ref() {
            Some(value) => value,
            None => {
                return Err(BackendError::AllocationAlreadyReleased {
                    device: weights.device_id(),
                });
            }
        };
        let output_offset = output.offset();
        let output_device = output.device_id();
        let output_resource = match output.allocation_mut().resource.as_ref() {
            Some(value) => value,
            None => {
                return Err(BackendError::AllocationAlreadyReleased {
                    device: output_device,
                });
            }
        };
        let row_offset = match weights.offset().checked_add(geometry.row_offset) {
            Some(value) => value,
            None => return Err(BackendError::EmbeddingGeometryOverflow),
        };
        let dtype = match stored_dtype {
            StoredDType::F32 => 1_u32,
            StoredDType::Bf16 => 2_u32,
            _ => return Err(BackendError::UnsupportedEmbeddingDType { stored_dtype }),
        };
        match bind_device(self.ordinal) {
            Ok(()) => {}
            Err(error) => return Err(error),
        }
        // SAFETY: both pointers remain owned and live for the call; safe views
        // proved device identity and all input/output spans. Shape, token,
        // dtype, and offset arithmetic were checked before crossing the ABI.
        let status = unsafe {
            atlas_hip_embedding_to_f32_v1(
                input_resource.pointer,
                row_offset,
                shape[0],
                shape[1],
                dtype,
                token.value(),
                output_resource.pointer,
                output_offset,
            )
        };
        if status != 0 {
            return Err(hip_embedding_status(
                EmbeddingExecutionOperation::Execute,
                status,
            ));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
