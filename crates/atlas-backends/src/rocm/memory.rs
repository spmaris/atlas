use std::os::raw::c_void;

use crate::{
    BackendError, BackendKind, DeviceAllocation, DeviceId, DeviceInfo, DeviceMemoryBackend,
    DeviceMemoryOperation,
    device_memory::{checked_span_end, device_length_to_usize},
    rocm::{
        ffi::{
            atlas_hip_allocate_v1, atlas_hip_copy_d2h_v1, atlas_hip_copy_h2d_v1,
            atlas_hip_release_v1, atlas_hip_set_device_v1, atlas_hip_synchronize_v1,
        },
        hip_error_text,
    },
};

fn hip_memory_status(operation: DeviceMemoryOperation, status: i32) -> BackendError {
    let (name, message) = hip_error_text(status);
    BackendError::HipMemoryStatus {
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

fn release_resource(resource: &RocmResource) -> Result<(), BackendError> {
    match bind_device(resource.ordinal) {
        Ok(()) => {}
        Err(error) => return Err(error),
    }
    // SAFETY: `resource.pointer` came from `atlas_hip_allocate_v1`, which
    // returns only non-null pointers, and `RocmResource` is neither cloneable
    // nor copyable, so this is the single owner of that pointer. The caller
    // discards the resource only after this call reports success, so the
    // pointer is never passed to `hipFree` twice.
    let status = unsafe { atlas_hip_release_v1(resource.pointer) };
    if status != 0 {
        return Err(hip_memory_status(DeviceMemoryOperation::Release, status));
    }
    Ok(())
}

pub struct RocmAllocation {
    device: DeviceId,
    byte_len: u64,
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
        match self.resource.take() {
            None => {}
            Some(resource) => match release_resource(&resource) {
                Ok(()) => {}
                Err(error) => atlas_utils::error!(
                    device_ordinal = resource.ordinal,
                    byte_len = self.byte_len,
                    error = %error,
                    "ROCm device allocation drop fallback failed and leaked device memory"
                ),
            },
        }
    }
}

pub struct RocmDeviceMemory {
    device: DeviceInfo,
    ordinal: u32,
}

impl RocmDeviceMemory {
    pub fn open(device: DeviceInfo) -> Result<Self, BackendError> {
        let backend = device.backend();
        if backend != BackendKind::Rocm {
            return Err(BackendError::UnsupportedMemoryBackend { backend });
        }
        let ordinal = device.ordinal();
        match bind_device(ordinal) {
            Ok(()) => {}
            Err(error) => return Err(error),
        }
        Ok(Self { device, ordinal })
    }

    /// This exists so backend tests can prove a transfer landed correctly. It
    /// is intentionally not part of the [`DeviceMemoryBackend`] contract and
    /// must not become a runtime data path.
    pub fn read_allocation_bytes(
        &mut self,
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

impl DeviceMemoryBackend for RocmDeviceMemory {
    type Allocation = RocmAllocation;

    fn device(&self) -> &DeviceInfo {
        &self.device
    }

    fn allocate_device_bytes(&mut self, byte_len: u64) -> Result<Self::Allocation, BackendError> {
        if byte_len == 0 {
            return Err(BackendError::ZeroByteDeviceAllocation);
        }
        match bind_device(self.ordinal) {
            Ok(()) => {}
            Err(error) => return Err(error),
        }
        let mut pointer: *mut c_void = std::ptr::null_mut();
        // SAFETY: `pointer` is a valid, uniquely borrowed out-parameter for the
        // duration of the call. The bridge writes it only after `hipMalloc`
        // succeeds and rejects a null result, so a successful status implies a
        // live, non-null device pointer of `byte_len` bytes.
        let status = unsafe { atlas_hip_allocate_v1(byte_len, &mut pointer) };
        if status != 0 {
            return Err(hip_memory_status(DeviceMemoryOperation::Allocate, status));
        }
        if pointer.is_null() {
            return Err(BackendError::NullDeviceAllocation { byte_len });
        }
        Ok(RocmAllocation {
            device: self.device.id(),
            byte_len,
            resource: Some(RocmResource {
                pointer,
                ordinal: self.ordinal,
            }),
        })
    }

    fn populate_device_allocation_from_host(
        &mut self,
        allocation: &mut Self::Allocation,
        destination_offset: u64,
        source: &[u8],
    ) -> Result<(), BackendError> {
        match self.validate_allocation_device(allocation) {
            Ok(()) => {}
            Err(error) => return Err(error),
        }
        let source_len = match u64::try_from(source.len()) {
            Ok(value) => value,
            Err(_) => {
                return Err(BackendError::DeviceLengthConversion { byte_len: u64::MAX });
            }
        };
        if source_len == 0 {
            return Ok(());
        }
        let resource = match allocation.resource.as_ref() {
            Some(value) => value,
            None => {
                return Err(BackendError::AllocationAlreadyReleased {
                    device: allocation.device,
                });
            }
        };
        match checked_span_end(destination_offset, source_len, allocation.byte_len) {
            Ok(_) => {}
            Err(error) => return Err(error),
        }
        match bind_device(self.ordinal) {
            Ok(()) => {}
            Err(error) => return Err(error),
        }
        // SAFETY: `source` is borrowed for the whole call and is readable for
        // exactly `source_len` bytes. The destination span
        // `destination_offset..destination_offset + source_len` was proven to
        // lie inside the allocation by `checked_span_end`, and
        // `resource.pointer` is live because the allocation still owns it. The
        // copy is synchronous, so neither buffer moves during the transfer.
        let status = unsafe {
            atlas_hip_copy_h2d_v1(
                resource.pointer,
                destination_offset,
                source.as_ptr(),
                source_len,
            )
        };
        if status != 0 {
            return Err(hip_memory_status(
                DeviceMemoryOperation::PopulateFromHost,
                status,
            ));
        }
        Ok(())
    }

    fn synchronize_device_transfers(&mut self) -> Result<(), BackendError> {
        match bind_device(self.ordinal) {
            Ok(()) => {}
            Err(error) => return Err(error),
        }
        // SAFETY: `atlas_hip_synchronize_v1` takes no arguments and only waits
        // for work already submitted on the bound device to complete.
        let status = unsafe { atlas_hip_synchronize_v1() };
        if status != 0 {
            return Err(hip_memory_status(
                DeviceMemoryOperation::Synchronize,
                status,
            ));
        }
        Ok(())
    }

    fn release_device_allocation(
        &mut self,
        allocation: &mut Self::Allocation,
    ) -> Result<(), BackendError> {
        match self.validate_allocation_device(allocation) {
            Ok(()) => {}
            Err(error) => return Err(error),
        }
        match allocation.resource.as_ref() {
            None => {
                return Err(BackendError::AllocationAlreadyReleased {
                    device: allocation.device,
                });
            }
            Some(resource) => match release_resource(resource) {
                Ok(()) => {}
                Err(error) => return Err(error),
            },
        }
        allocation.resource = None;
        Ok(())
    }
}
