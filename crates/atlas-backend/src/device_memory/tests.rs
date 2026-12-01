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
