use std::collections::TryReserveError;

use crate::{BackendKind, DeviceId, DeviceMemoryOperation, EmbeddingExecutionOperation};
use atlas_core::{StoredDType, TokenId};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum BackendError {
    #[error("backend has no implementation of {primitive:?}")]
    UnsupportedPrimitive {
        primitive: crate::NumericalPrimitive,
    },
    #[error("n-gram hash geometry is inconsistent or the hash overflows")]
    NgramRowGeometry,
    #[error("packed F4 dimensions are zero, odd on the packed axis, or overflow byte geometry")]
    PackedF4Geometry,
    #[error("expert pointwise scalar is invalid")]
    ExpertScalar,
    #[error("row {row} is outside the {rows} rows of the block")]
    ExpertRowOutOfRange { row: u32, rows: u64 },
    #[error("sum row {row} is named twice in one accumulation")]
    RepeatedSumRow { row: u32 },
    #[error("router score count is zero or overflows byte geometry")]
    RouterScoreGeometry,
    #[error("reference router readback {operation:?} failed on call {call}")]
    ReferenceRouterReadbackFault {
        operation: crate::RouterReadbackOperation,
        call: u64,
    },
    #[error("HIP router readback {operation:?} failed: {name} ({status}): {message}")]
    HipRouterReadbackStatus {
        operation: crate::RouterReadbackOperation,
        status: i32,
        name: String,
        message: String,
    },
    #[error("HIP asynchronous readback {operation:?} failed: {name} ({status}): {message}")]
    HipAsyncReadbackStatus {
        operation: crate::AsyncReadbackOperation,
        status: i32,
        name: String,
        message: String,
    },
    #[error(
        "asynchronous readback ticket is not the latest begun readback or the output length differs"
    )]
    AsyncReadbackTicket,
    #[error("HIP {primitive:?} failed during {operation:?}: {name} ({status}): {message}")]
    HipNumericalStatus {
        primitive: crate::NumericalPrimitive,
        operation: crate::NumericalExecutionOperation,
        status: i32,
        name: String,
        message: String,
    },
    #[error("{primitive:?} has invalid geometry: {reason:?}")]
    NumericalGeometry {
        primitive: crate::NumericalPrimitive,
        reason: crate::NumericalGeometryFailure,
    },
    #[error("{operand:?} span has {actual} bytes; expected {expected}")]
    NumericalSpan {
        operand: crate::NumericalOperand,
        expected: u64,
        actual: u64,
    },
    #[error("{operand:?} offset {offset} must align to {alignment}")]
    NumericalAlignment {
        operand: crate::NumericalOperand,
        offset: u64,
        alignment: u64,
    },
    #[error("unsupported normalization stored dtype {dtype:?}")]
    NormalizationDType { dtype: StoredDType },
    #[error("unsupported sink logit stored dtype {dtype:?}")]
    SinkDType { dtype: StoredDType },
    #[error("unsupported compressor position bias stored dtype {dtype:?}")]
    CompressorBiasDType { dtype: StoredDType },
    #[error("row gather index {index} at position {position} is outside the {rows} source rows")]
    RowGatherIndexOutOfRange {
        position: u64,
        index: u32,
        rows: u64,
    },
    #[error("row gather received {actual} indices for {expected} rows")]
    RowGatherIndexCount { expected: u64, actual: u64 },
    #[error("reference {primitive:?} {operation:?} failed on call {call}")]
    ReferenceNumericalFault {
        primitive: crate::NumericalPrimitive,
        operation: crate::NumericalExecutionOperation,
        call: u64,
    },
    #[error("group selection met a NaN score")]
    NanGroupScore,
    #[error("a value to be stored in BF16 is not exactly a BF16 number")]
    NotExactBf16,
    #[error("reference numerical call counter overflowed")]
    NumericalCallCounterOverflow,
    #[error("HIP linear operation {operation:?} failed with {name} ({status}): {message}")]
    HipLinearStatus {
        operation: crate::LinearExecutionOperation,
        status: i32,
        name: String,
        message: String,
    },
    #[error("linear dimensions must be nonzero: input={input_features}, output={output_features}")]
    LinearZeroDimension {
        input_features: u64,
        output_features: u64,
    },
    #[error("linear geometry arithmetic overflowed")]
    LinearGeometryOverflow,
    #[error("linear execution does not support {stored_dtype:?} weights")]
    UnsupportedLinearDType { stored_dtype: StoredDType },
    #[error("a row of {columns} columns ends inside a 32-column quantized block")]
    PartialQuantizedBlock { columns: u64 },
    #[error("linear execution takes activation groups of 32 or 128 columns, not {block}")]
    UnsupportedLinearActivationBlock { block: u64 },
    #[error("linear execution takes no row scales with {stored_dtype:?} weights")]
    UnexpectedLinearRowScales { stored_dtype: StoredDType },
    #[error("linear {span:?} span offset {offset} is not aligned to {alignment}")]
    LinearSpanMisaligned {
        span: crate::LinearSpan,
        offset: u64,
        alignment: u64,
    },
    #[error("linear {span:?} span has {actual} bytes, expected {expected}")]
    LinearByteLengthMismatch {
        span: crate::LinearSpan,
        expected: u64,
        actual: u64,
    },
    #[error("reference linear operation {operation:?} failed on call {call}")]
    ReferenceLinearFault {
        operation: crate::LinearExecutionOperation,
        call: u64,
    },
    #[error("linear call counter overflowed")]
    LinearCallCounterOverflow,
    #[error("backend {backend:?} does not provide device memory")]
    UnsupportedMemoryBackend { backend: BackendKind },
    /// The scratch of the fast prompt attention could not be allocated, or the
    /// smaller one not released. `byte_len` is the size of that scratch.
    #[error("{}", working_copy_text(.operation, .byte_len))]
    PromptAttentionCopy {
        byte_len: u64,
        operation: DeviceMemoryOperation,
        #[source]
        source: Box<BackendError>,
    },
    #[error("a device allocation of zero bytes is not meaningful")]
    ZeroByteDeviceAllocation,
    #[error("the device reported success but returned no allocation for {byte_len} bytes")]
    NullDeviceAllocation { byte_len: u64 },
    #[error("HIP device-memory operation {operation:?} failed with {name} ({status}): {message}")]
    HipMemoryStatus {
        operation: DeviceMemoryOperation,
        status: i32,
        name: String,
        message: String,
    },
    #[error("HIP embedding operation {operation:?} failed with {name} ({status}): {message}")]
    HipEmbeddingStatus {
        operation: EmbeddingExecutionOperation,
        status: i32,
        name: String,
        message: String,
    },
    #[error("device span {offset}..+{length} overflowed the address space")]
    DeviceSpanOverflow { offset: u64, length: u64 },
    #[error("device span {offset}..+{length} does not fit an allocation of {byte_len} bytes")]
    DeviceSpanOutOfBounds {
        offset: u64,
        length: u64,
        byte_len: u64,
    },
    #[error("device byte length {byte_len} cannot be represented on this host")]
    DeviceLengthConversion { byte_len: u64 },
    #[error("device allocation on {device:?} has already been released")]
    AllocationAlreadyReleased { device: DeviceId },
    #[error(
        "the allocation on {device:?} is pinned host rows, which only grouped attention keys and \
         values, the indexer append key, population, copy to host and release accept"
    )]
    HostRowsNotAccepted { device: DeviceId },
    #[error("device allocation belongs to {actual:?}, not the bound device {expected:?}")]
    AllocationDeviceMismatch {
        expected: DeviceId,
        actual: DeviceId,
    },
    #[error("cannot copy {source_bytes} device bytes to {destination_bytes} host bytes")]
    HostCopyLength {
        source_bytes: u64,
        destination_bytes: usize,
    },
    #[error("reference device memory failed {operation:?} on call {call} by configuration")]
    ReferenceMemoryFault {
        operation: DeviceMemoryOperation,
        call: u64,
    },
    #[error("reference embedding execution failed {operation:?} on call {call} by configuration")]
    ReferenceEmbeddingFault {
        operation: EmbeddingExecutionOperation,
        call: u64,
    },
    #[error("failed to allocate a {byte_len} byte host buffer")]
    HostBufferAllocationFailed {
        byte_len: u64,
        #[source]
        source: TryReserveError,
    },
    #[error("the reference device-memory journal is already borrowed")]
    ReferenceJournalUnavailable,
    #[error("reference device-memory call counter for {operation:?} overflowed")]
    ReferenceCallCounterOverflow { operation: DeviceMemoryOperation },
    #[error("reference embedding call counter for {operation:?} overflowed")]
    ReferenceEmbeddingCallCounterOverflow {
        operation: EmbeddingExecutionOperation,
    },
    #[error("no devices were discovered")]
    NoDevices,
    #[error("device {id:?} was not found")]
    DeviceNotFound { id: DeviceId },
    #[error("HIP operation {operation} failed with {name} ({status}): {message}")]
    HipStatus {
        operation: &'static str,
        status: i32,
        name: String,
        message: String,
    },
    #[error("ROCm device field {field} is not valid UTF-8")]
    InvalidDeviceText { field: &'static str },
    #[error("ROCm bridge ABI mismatch: expected {expected}, received {actual}")]
    AbiMismatch { expected: u32, actual: u32 },
    #[error("ROCm device count does not fit in host memory")]
    DeviceCountOverflow,
    #[error("embedding weights must have rank 2, received rank {actual}")]
    EmbeddingRankMismatch { actual: usize },
    #[error("embedding lookup does not support stored dtype {stored_dtype:?}")]
    UnsupportedEmbeddingDType { stored_dtype: StoredDType },
    #[error("embedding {dimension} dimension must be nonzero")]
    EmbeddingZeroDimension { dimension: &'static str },
    #[error("embedding {span} span offset {offset} is not aligned to {alignment} bytes")]
    EmbeddingSpanMisaligned {
        span: &'static str,
        offset: u64,
        alignment: u64,
    },
    #[error("embedding geometry arithmetic overflowed")]
    EmbeddingGeometryOverflow,
    #[error("embedding token {token:?} is outside vocabulary size {vocabulary}")]
    EmbeddingTokenOutOfBounds { token: TokenId, vocabulary: u64 },
    #[error("embedding input span has {actual} bytes instead of exactly {expected}")]
    EmbeddingInputByteLengthMismatch { expected: u64, actual: u64 },
    #[error("embedding output span has {actual} bytes instead of exactly {expected}")]
    EmbeddingOutputByteLengthMismatch { expected: u64, actual: u64 },
}

fn working_copy_text(operation: &DeviceMemoryOperation, byte_len: &u64) -> String {
    match operation {
        DeviceMemoryOperation::Release => format!(
            "the card did not take back the old working copy of the prompt attention \
             ({byte_len} bytes), so no new one was made"
        ),
        _ => format!(
            "the card had no memory for this prompt: the working copy of the prompt attention \
             needs {byte_len} bytes"
        ),
    }
}
