use super::*;

/// A barrier over deferred launches failed. The activations
/// retiring behind it stay withheld: their device allocations are not freed
/// and their bytes still count against activation capacity.
#[derive(Debug, Error)]
#[error(
    "deferred synchronization of operations {first_operation}..={last_operation} failed with {retiring_bytes} bytes retiring"
)]
pub struct DeferredSynchronizeFailure {
    pub first_operation: usize,
    pub last_operation: usize,
    pub retiring_bytes: u64,
    #[source]
    pub source: BackendError,
}
