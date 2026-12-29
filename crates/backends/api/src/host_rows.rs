use crate::{BackendError, DeviceMemoryBackend};

/// Rows kept in pinned host memory that kernels address directly, for state
/// that does not fit on the device.
///
/// Such an allocation reports `AllocationPlacement::PinnedHost` and takes no
/// device memory. It is accepted as:
///
/// - the keys and values of `GroupedAttentionCache`, by
///   `execute_grouped_attention`, `execute_grouped_attention_selected`,
///   `execute_grouped_attention_rows`, `execute_grouped_attention_sequence` and
///   `execute_grouped_attention_selected_sequence`, whichever arithmetic and
///   attention sums are set;
/// - the `key` operand of `execute_qwen4_indexer_append`,
///   `execute_qwen4_indexer_append_rows` and
///   `execute_qwen4_indexer_append_sequence`.
///
/// Every other operation refuses it with `BackendError::HostRowsNotAccepted`.
/// Population, `HostCopyBackend::copy_device_bytes_to_host` and release work on
/// it. Its copies and its release first wait for all launched work, so none of
/// them runs beside a launch.
pub trait HostRowsBackend: DeviceMemoryBackend {
    /// `byte_len` zero-filled bytes of pinned host memory.
    fn allocate_host_rows(&mut self, byte_len: u64) -> Result<Self::Allocation, BackendError>;
}
