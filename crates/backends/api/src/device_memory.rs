use crate::{BackendError, DeviceId, DeviceInfo};

/// Where the bytes of an allocation live.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum AllocationPlacement {
    /// Device memory, from `DeviceMemoryBackend::allocate_device_bytes`.
    Device,
    /// Pinned host memory that kernels address, from
    /// `HostRowsBackend::allocate_host_rows`.
    PinnedHost,
}

/// An implementation must own at most one live native resource and must provide
/// an idempotent `Drop` fallback. This trait is deliberately not permission to
/// share native ownership: cloning a live allocation would make double release
/// representable, so no implementation may be `Clone` while live.
pub trait DeviceAllocation {
    fn device_id(&self) -> DeviceId;
    fn byte_len(&self) -> u64;
    fn is_released(&self) -> bool;
    /// Stays the same after release.
    fn placement(&self) -> AllocationPlacement {
        AllocationPlacement::Device
    }
}

pub trait DeviceMemoryBackend {
    type Allocation: DeviceAllocation;

    fn device(&self) -> &DeviceInfo;

    fn allocate_device_bytes(&mut self, byte_len: u64) -> Result<Self::Allocation, BackendError>;

    /// Device memory that one allocation of `byte_len` bytes takes, on average
    /// over many of that length. A backend whose allocator hands out more than
    /// was asked for says so here, so that a memory budget can count it. Pinned
    /// host rows (`HostRowsBackend`) take no device memory and none of this.
    #[must_use]
    fn allocation_footprint(byte_len: u64) -> u64
    where
        Self: Sized,
    {
        byte_len
    }

    fn populate_device_allocation_from_host(
        &mut self,
        allocation: &mut Self::Allocation,
        destination_offset: u64,
        source: &[u8],
    ) -> Result<(), BackendError>;

    /// Like `populate_device_allocation_from_host`, but the copy may run beside
    /// launched work. The caller guarantees that no launched, unfinished work
    /// reads or writes the allocation, and that no launch uses it before
    /// `order_launches_after_copies` returned `Ok`. Returns when `source` is no
    /// longer read. Into pinned host rows it is the same copy as
    /// `populate_device_allocation_from_host`.
    fn populate_idle_allocation_from_host(
        &mut self,
        allocation: &mut Self::Allocation,
        destination_offset: u64,
        source: &[u8],
    ) -> Result<(), BackendError> {
        self.populate_device_allocation_from_host(allocation, destination_offset, source)
    }

    /// Makes every later launch see all bytes of the idle copies made before.
    /// It need not wait for earlier launches and reports no failure of theirs;
    /// the default waits, which is stronger.
    fn order_launches_after_copies(&mut self) -> Result<(), BackendError> {
        self.wait()
    }

    /// Blocks until every operation submitted on this backend (host-to-device
    /// transfers and the launches of every operation trait) has completed, and
    /// reports a device failure deferred from any of them. This is the only
    /// wait in the backend contract: operation traits launch work, the caller
    /// decides where to wait.
    fn wait(&mut self) -> Result<(), BackendError>;

    /// Releases the allocation. A release must not return memory to the device
    /// while previously launched work that may read or write it is
    /// outstanding: a backend that executes asynchronously must wait for that
    /// work inside the release. Callers rely on this after a failed
    /// synchronization and in `Drop`, where no barrier can be trusted.
    fn release_device_allocation(
        &mut self,
        allocation: &mut Self::Allocation,
    ) -> Result<(), BackendError>;
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DeviceMemoryOperation {
    Bind,
    Allocate,
    PopulateFromHost,
    CopyToHost,
    Synchronize,
    Release,
    VerificationReadback,
}

pub fn checked_span_end(offset: u64, length: u64, byte_len: u64) -> Result<u64, BackendError> {
    let end = match offset.checked_add(length) {
        Some(value) => value,
        None => return Err(BackendError::DeviceSpanOverflow { offset, length }),
    };
    if end > byte_len {
        return Err(BackendError::DeviceSpanOutOfBounds {
            offset,
            length,
            byte_len,
        });
    }
    Ok(end)
}

pub fn device_length_to_usize(byte_len: u64) -> Result<usize, BackendError> {
    match byte_len.try_into() {
        Ok(value) => Ok(value),
        Err(_) => Err(BackendError::DeviceLengthConversion { byte_len }),
    }
}

#[cfg(test)]
mod tests;
