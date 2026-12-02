use super::*;
use crate::{KvCacheGeometry, KvCacheGeometryFactor};

#[derive(Clone, Debug, Error, Eq, PartialEq)]
pub enum KvCacheStoreError {
    #[error("KV-cache geometry has a zero {factor:?}")]
    ZeroGeometry { factor: KvCacheGeometryFactor },
    #[error("KV-cache geometry byte size overflowed")]
    GeometryOverflow,
    #[error("KV-cache logical dtype must be F32, received {actual:?}")]
    UnsupportedDType { actual: StoredDType },
    #[error(
        "KV-cache capacity {capacity} cannot reserve {requested} bytes with {resident} resident, {reserved} reserved and {quarantined} quarantined"
    )]
    CapacityExceeded {
        requested: u64,
        resident: u64,
        reserved: u64,
        quarantined: u64,
        capacity: u64,
    },
    #[error("KV-cache byte accounting overflowed")]
    AccountingOverflow,
    #[error("KV-cache identity allocation overflowed")]
    IdentityOverflow,
    #[error("KV-cache reservation {active:?} is already active")]
    ReservationInProgress { active: KvCacheId },
    #[error("KV cache {id:?} has no active reservation")]
    MissingReservation { id: KvCacheId },
    #[error("KV-cache reservation belongs to {active:?}, not {requested:?}")]
    ReservationMismatch {
        requested: KvCacheId,
        active: KvCacheId,
    },
    #[error("staged KV cache {staged:?} does not match requested {requested:?}")]
    StagedIdentityMismatch {
        requested: KvCacheId,
        staged: KvCacheId,
    },
    #[error("KV-cache logical dtype must be F32, received {actual:?}")]
    LogicalDTypeMismatch { actual: StoredDType },
    #[error("staged KV-cache geometry {actual:?} does not match the reserved {expected:?}")]
    GeometryMismatch {
        expected: KvCacheGeometry,
        actual: KvCacheGeometry,
    },
    #[error("staged KV cache is on {actual:?} but the store owns {expected:?}")]
    DeviceMismatch {
        expected: DeviceId,
        actual: DeviceId,
    },
    #[error("staged KV-cache allocation {index} is already released")]
    AllocationReleased { index: usize },
    #[error("staged KV-cache allocation {index} is on {actual:?}, expected {expected:?}")]
    AllocationDeviceMismatch {
        index: usize,
        expected: DeviceId,
        actual: DeviceId,
    },
    #[error("staged KV-cache allocation {index} owns {actual} bytes, expected {expected}")]
    AllocationByteMismatch {
        index: usize,
        expected: u64,
        actual: u64,
    },
    #[error("KV-cache reservation covers {reserved} bytes but {staged} bytes were staged")]
    ReservationByteMismatch { reserved: u64, staged: u64 },
    #[error("KV-cache span names missing allocation {index}")]
    MissingAllocation { index: usize },
    #[error("KV-cache span covers {actual} bytes, expected {expected}")]
    SpanLengthMismatch { expected: u64, actual: u64 },
    #[error("KV-cache span offset plus length overflowed")]
    SpanOverflow,
    #[error("KV-cache row offset {offset} is not 4-byte aligned")]
    MisalignedOffset { offset: u64 },
    #[error(
        "KV-cache span at {offset} of {length} bytes exceeds its {allocation_bytes}-byte allocation"
    )]
    SpanOutOfBounds {
        offset: u64,
        length: u64,
        allocation_bytes: u64,
    },
    #[error("KV cache {id:?} is not resident")]
    UnknownCache { id: KvCacheId },
    #[error("a KV-cache extension must append at least one row")]
    ZeroExtensionRows,
    #[error(
        "KV cache {id:?} holds {committed} of {capacity} rows and cannot append {requested} more"
    )]
    SequenceCapacityExceeded {
        id: KvCacheId,
        committed: u64,
        requested: u64,
        capacity: u64,
    },
    #[error("KV-cache extension for {active:?} is already outstanding")]
    ExtensionInProgress { active: KvCacheId },
    #[error("KV cache {id:?} has no outstanding extension")]
    MissingExtension { id: KvCacheId },
    #[error("KV cache {id:?} is listed twice in one commit")]
    DuplicateCommit { id: KvCacheId },
    #[error("KV cache {id:?} cannot be evicted while its extension is outstanding")]
    EvictionWithExtension { id: KvCacheId },
    #[error("removing KV cache {id:?} underflowed resident accounting")]
    ResidentAccountingUnderflow { id: KvCacheId },
    #[error("KV cache {id:?} is not a two-plane cache")]
    TwoPlaneRoleRequired { id: KvCacheId },
    #[error("KV cache {id:?} is a two-plane cache; use the plane views")]
    TwoPlaneRoleUnsupported { id: KvCacheId },
    #[error("KV cache {id:?} is not a shared key-value cache")]
    KeyValueRoleRequired { id: KvCacheId },
    #[error(
        "KV cache {id:?} window starts at row {first_row}, after its pending row {pending_row}"
    )]
    RowRangeInvalid {
        id: KvCacheId,
        first_row: u64,
        pending_row: u64,
    },
    #[error(
        "KV cache {id:?} holds {committed_rows} committed rows, fewer than the {rows} requested from row {first_row}"
    )]
    CommittedRowRangeExceeded {
        id: KvCacheId,
        first_row: u64,
        rows: u64,
        committed_rows: u64,
    },
    #[error("KV cache {id:?} extension holds {rows} rows, plane access needs exactly one")]
    PendingRowCount { id: KvCacheId, rows: u64 },
    #[error("KV-cache quarantine accounting overflowed")]
    QuarantineOverflow,
}

#[derive(Debug, Error)]
pub enum KvCacheViewError {
    #[error("KV-cache store refused the view")]
    Store(#[source] KvCacheStoreError),
    #[error("KV-cache allocation view failed")]
    View(#[source] BackendError),
}

#[derive(Debug, Error)]
pub enum KvCacheFailure {
    #[error("KV-cache store operation failed")]
    Store {
        cache: Option<KvCacheId>,
        #[source]
        source: KvCacheStoreError,
    },
    #[error("device allocation failed for KV cache {cache:?}")]
    Allocation {
        cache: KvCacheId,
        #[source]
        source: BackendError,
    },
    #[error("KV-cache release failed for {cache:?} with {additional_failures} further failures")]
    Release {
        cache: KvCacheId,
        additional_failures: usize,
        #[source]
        source: BackendError,
    },
    #[error(
        "KV-cache cleanup for {cache:?} failed after {primary}; release={release:?}, additional_release_failures={additional_release_failures}, store={store:?}, additional_store_failures={additional_store_failures}"
    )]
    Cleanup {
        cache: KvCacheId,
        #[source]
        primary: Box<KvCacheFailure>,
        release: Option<Box<BackendError>>,
        additional_release_failures: usize,
        store: Option<Box<KvCacheStoreError>>,
        additional_store_failures: usize,
    },
}
