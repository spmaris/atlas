use super::*;

impl HostRowsBackend for ReferenceDeviceMemory {
    fn allocate_host_rows(&mut self, byte_len: u64) -> Result<Self::Allocation, BackendError> {
        if byte_len == 0 {
            return Err(BackendError::ZeroByteDeviceAllocation);
        }
        self.allocate(byte_len, AllocationPlacement::PinnedHost)
    }
}
