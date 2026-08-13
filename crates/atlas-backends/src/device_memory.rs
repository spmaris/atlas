use crate::{BackendError, DeviceId, DeviceInfo};

/// An implementation must own at most one live native resource and must provide
/// an idempotent `Drop` fallback. This trait is deliberately not permission to
/// share native ownership: cloning a live allocation would make double release
/// representable, so no implementation may be `Clone` while live.
pub trait DeviceAllocation {
    fn device_id(&self) -> DeviceId;
    fn byte_len(&self) -> u64;
    fn is_released(&self) -> bool;
}

pub trait DeviceMemoryBackend {
    type Allocation: DeviceAllocation;

    fn device(&self) -> &DeviceInfo;

    fn allocate_device_bytes(&mut self, byte_len: u64) -> Result<Self::Allocation, BackendError>;

    fn populate_device_allocation_from_host(
        &mut self,
        allocation: &mut Self::Allocation,
        destination_offset: u64,
        source: &[u8],
    ) -> Result<(), BackendError>;

    fn synchronize_device_transfers(&mut self) -> Result<(), BackendError>;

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
    Synchronize,
    Release,
    VerificationReadback,
}

pub(crate) fn checked_span_end(
    offset: u64,
    length: u64,
    byte_len: u64,
) -> Result<u64, BackendError> {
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

pub(crate) fn device_length_to_usize(byte_len: u64) -> Result<usize, BackendError> {
    match byte_len.try_into() {
        Ok(value) => Ok(value),
        Err(_) => Err(BackendError::DeviceLengthConversion { byte_len }),
    }
}

#[cfg(test)]
mod tests {
    use super::checked_span_end;
    use crate::BackendError;

    #[test]
    fn span_validation_rejects_overflow_and_out_of_bounds_before_any_access() {
        assert!(matches!(checked_span_end(3, 5, 8), Ok(8)));
        assert!(matches!(
            checked_span_end(u64::MAX, 1, 8),
            Err(BackendError::DeviceSpanOverflow {
                offset: u64::MAX,
                length: 1,
            })
        ));
        assert!(matches!(
            checked_span_end(6, 4, 8),
            Err(BackendError::DeviceSpanOutOfBounds {
                offset: 6,
                length: 4,
                byte_len: 8,
            })
        ));
    }
}
