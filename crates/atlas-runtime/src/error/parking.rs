use super::*;

/// Why a conversation could not leave the device for host memory or come back.
/// None of these fails a request: the prompt is read in full instead.
#[derive(Debug, Error)]
pub enum ParkingError {
    #[error(
        "the conversation takes {needed} bytes of host memory, but only {limit} may be used and the returning one holds {returning} of them"
    )]
    OverLimit {
        needed: u64,
        returning: u64,
        limit: u64,
    },
    #[error(
        "the short conversation takes {needed} bytes of host memory, which do not fit beside the {long} bytes of long ones within {limit}"
    )]
    LongOnesStay { needed: u64, long: u64, limit: u64 },
    #[error("host memory for {bytes} bytes of a parked conversation could not be reserved")]
    HostMemory {
        bytes: u64,
        #[source]
        source: std::collections::TryReserveError,
    },
    #[error("the sequence state does not have the shape its plan or its parked copy gives it")]
    Shape,
    #[error("copying a conversation's state failed")]
    Copy(#[source] BackendError),
    #[error("putting a returned conversation back to its mark failed")]
    Mark(#[source] Box<RuntimeError>),
}
