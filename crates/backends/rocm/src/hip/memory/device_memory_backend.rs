use super::host_rows::atlas_hip_host_rows_copy_in_v1;
use super::*;
use crate::hip::ffi::{
    atlas_hip_allocate_v1, atlas_hip_copy_h2d_idle_v1, atlas_hip_copy_h2d_v1,
    atlas_hip_order_copies_v1, atlas_hip_synchronize_v1,
};
use atlas_backend::DeviceMemoryBackend;

/// A host-to-device copy that passed every check, on the bound device.
struct CheckedUpload {
    pointer: *mut c_void,
    byte_len: u64,
    placement: AllocationPlacement,
}

impl RocmDeviceMemory {
    /// The checks of both uploads; `None` for an empty source, which copies
    /// nothing.
    fn checked_upload(
        &self,
        allocation: &RocmAllocation,
        destination_offset: u64,
        source: &[u8],
    ) -> Result<Option<CheckedUpload>, BackendError> {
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
            return Ok(None);
        }
        let pointer = match allocation.address() {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        match checked_span_end(destination_offset, source_len, allocation.byte_len) {
            Ok(_) => {}
            Err(error) => return Err(error),
        }
        match bind_device(self.ordinal) {
            Ok(()) => {}
            Err(error) => return Err(error),
        }
        Ok(Some(CheckedUpload {
            pointer,
            byte_len: source_len,
            placement: allocation.placement,
        }))
    }

    /// The one copy into pinned host rows, whether or not launched work runs:
    /// it waits for all of it.
    fn copy_into_host_rows(
        upload: &CheckedUpload,
        destination_offset: u64,
        source: &[u8],
    ) -> Result<(), BackendError> {
        // SAFETY: `source` is borrowed for the whole call and is readable for
        // exactly `upload.byte_len` bytes. `checked_upload` proved the
        // destination span inside the allocation, which still owns the pinned
        // rows at `upload.pointer`. The call keeps neither pointer.
        let status = unsafe {
            atlas_hip_host_rows_copy_in_v1(
                upload.pointer,
                destination_offset,
                source.as_ptr(),
                upload.byte_len,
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
}

impl DeviceMemoryBackend for RocmDeviceMemory {
    type Allocation = RocmAllocation;

    fn device(&self) -> &DeviceInfo {
        &self.device
    }

    /// The driver maps device memory in fragments of 2 MiB: a longer allocation
    /// takes whole ones, shorter ones share one in equal pages of 4 KiB.
    /// Counted with ROCm on a Radeon RX 7900 XTX for lengths from 20 KB to
    /// 19 MB. In a run of DeepSeek V4.1 the sum came out about 0.35 GB above what
    /// the card counted, so it errs to the safe side.
    fn allocation_footprint(byte_len: u64) -> u64 {
        const FRAGMENT: u64 = 2 << 20;
        const PAGE: u64 = 4 << 10;
        let pages = byte_len.max(1).div_ceil(PAGE).saturating_mul(PAGE);
        if pages >= FRAGMENT {
            pages.div_ceil(FRAGMENT).saturating_mul(FRAGMENT)
        } else {
            FRAGMENT / (FRAGMENT / pages)
        }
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
            placement: AllocationPlacement::Device,
            resource: Some(RocmResource {
                pointer,
                ordinal: self.ordinal,
            }),
            host_rows: None,
        })
    }

    fn populate_device_allocation_from_host(
        &mut self,
        allocation: &mut Self::Allocation,
        destination_offset: u64,
        source: &[u8],
    ) -> Result<(), BackendError> {
        let upload = match self.checked_upload(allocation, destination_offset, source) {
            Ok(Some(value)) => value,
            Ok(None) => return Ok(()),
            Err(error) => return Err(error),
        };
        if upload.placement == AllocationPlacement::PinnedHost {
            return Self::copy_into_host_rows(&upload, destination_offset, source);
        }
        // SAFETY: `source` is borrowed for the whole call and is readable for
        // exactly `upload.byte_len` bytes. `checked_upload` proved the
        // destination span inside the allocation, which still owns
        // `upload.pointer`. The bridge returns only when it no longer reads
        // `source`.
        let status = unsafe {
            atlas_hip_copy_h2d_v1(
                upload.pointer,
                destination_offset,
                source.as_ptr(),
                upload.byte_len,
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

    fn populate_idle_allocation_from_host(
        &mut self,
        allocation: &mut Self::Allocation,
        destination_offset: u64,
        source: &[u8],
    ) -> Result<(), BackendError> {
        let upload = match self.checked_upload(allocation, destination_offset, source) {
            Ok(Some(value)) => value,
            Ok(None) => return Ok(()),
            Err(error) => return Err(error),
        };
        if upload.placement == AllocationPlacement::PinnedHost {
            return Self::copy_into_host_rows(&upload, destination_offset, source);
        }
        // SAFETY: `source` is borrowed for the whole call, is readable for
        // exactly `upload.byte_len` bytes, and the call blocks until the copy
        // no longer reads it. `checked_upload` proved the destination span
        // inside the allocation, which still owns `upload.pointer`. That no
        // launched work uses the allocation is the caller's contract; breaking
        // it gives wrong numbers in device memory, not a host memory error.
        let status = unsafe {
            atlas_hip_copy_h2d_idle_v1(
                upload.pointer,
                destination_offset,
                source.as_ptr(),
                upload.byte_len,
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

    fn order_launches_after_copies(&mut self) -> Result<(), BackendError> {
        match bind_device(self.ordinal) {
            Ok(()) => {}
            Err(error) => return Err(error),
        }
        // SAFETY: `atlas_hip_order_copies_v1` takes no arguments and only
        // enqueues a wait for the copy stream of the bound device.
        let status = unsafe { atlas_hip_order_copies_v1() };
        if status != 0 {
            return Err(hip_memory_status(
                DeviceMemoryOperation::Synchronize,
                status,
            ));
        }
        Ok(())
    }

    fn wait(&mut self) -> Result<(), BackendError> {
        match bind_device(self.ordinal) {
            Ok(()) => {}
            Err(error) => return Err(error),
        }
        // SAFETY: `atlas_hip_synchronize_v1` takes no arguments and only waits
        // for all work already submitted on the bound device (transfers and
        // kernel launches of every operation) to complete.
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
        if let Some(rows) = allocation.host_rows.take() {
            return match release_host_rows(rows) {
                Ok(()) => Ok(()),
                // As below: `hipHostFree` never ran.
                Err(ReleaseFailure::NotAttempted(rows, error)) => {
                    allocation.host_rows = Some(rows);
                    Err(error)
                }
                Err(ReleaseFailure::Leaked(error)) => Err(error),
            };
        }
        let resource = match allocation.resource.take() {
            Some(value) => value,
            None => {
                return Err(BackendError::AllocationAlreadyReleased {
                    device: allocation.device,
                });
            }
        };
        match release_resource(resource) {
            Ok(()) => Ok(()),
            // `hipFree` never ran, so the memory is still live and owned: hand
            // it back so release can be retried and `Drop` still owes one try.
            Err(ReleaseFailure::NotAttempted(resource, error)) => {
                allocation.resource = Some(resource);
                Err(error)
            }
            // `hipFree` ran and failed. The allocation now owns nothing, so it
            // reports released and `Drop` never frees the pointer a second
            // time; the error says the memory was leaked.
            Err(ReleaseFailure::Leaked(error)) => Err(error),
        }
    }
}
