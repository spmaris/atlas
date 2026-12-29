//! Rows in pinned host memory that the kernels address directly.

use super::*;
use atlas_backend::HostRowsBackend;

// Native contract as in `crate::hip::ffi`.
unsafe extern "C" {
    fn atlas_hip_host_rows_allocate_v1(
        byte_len: u64,
        out_pointer: *mut *mut c_void,
        out_global_flags: *mut u32,
    ) -> i32;
    pub(super) fn atlas_hip_host_rows_copy_in_v1(
        destination: *mut c_void,
        destination_offset: u64,
        source: *const u8,
        byte_len: u64,
    ) -> i32;
    pub(super) fn atlas_hip_host_rows_copy_out_v1(
        destination: *mut u8,
        source: *const c_void,
        source_offset: u64,
        byte_len: u64,
    ) -> i32;
}

/// The one owner of a pinned host pointer: never cloned or copied, and without
/// `Drop`, as [`RocmResource`]; [`RocmAllocation`] drives its release.
pub(super) struct HostRows {
    pub(super) pointer: *mut c_void,
    pub(super) ordinal: u32,
    /// HSA's global flags of the memory, as it was given.
    global_flags: u32,
}

impl RocmAllocation {
    /// HSA's global memory pool flags of live host rows, for the test of what
    /// kind of memory was given.
    #[doc(hidden)]
    #[must_use]
    pub fn host_rows_flags(&self) -> Option<u32> {
        self.host_rows.as_ref().map(|rows| rows.global_flags)
    }
}

impl HostRowsBackend for RocmDeviceMemory {
    fn allocate_host_rows(&mut self, byte_len: u64) -> Result<Self::Allocation, BackendError> {
        if byte_len == 0 {
            return Err(BackendError::ZeroByteDeviceAllocation);
        }
        match bind_device(self.ordinal) {
            Ok(()) => {}
            Err(error) => return Err(error),
        }
        let mut pointer: *mut c_void = std::ptr::null_mut();
        let mut global_flags = 0_u32;
        // SAFETY: both out-parameters are valid and uniquely borrowed for the
        // call. The bridge returns success only with a live, non-null
        // `hipHostMalloc` pointer of `byte_len` zeroed bytes, and frees what it
        // allocated before it returns any failure.
        let status =
            unsafe { atlas_hip_host_rows_allocate_v1(byte_len, &mut pointer, &mut global_flags) };
        if status != 0 {
            return Err(hip_memory_status(DeviceMemoryOperation::Allocate, status));
        }
        if pointer.is_null() {
            return Err(BackendError::NullDeviceAllocation { byte_len });
        }
        Ok(RocmAllocation {
            device: self.device.id(),
            byte_len,
            placement: AllocationPlacement::PinnedHost,
            resource: None,
            host_rows: Some(HostRows {
                pointer,
                ordinal: self.ordinal,
                global_flags,
            }),
        })
    }
}
