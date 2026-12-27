use super::{hip_embedding_status, hip_memory_status};
use atlas_backend::{BackendError, DeviceMemoryOperation, EmbeddingExecutionOperation};

#[test]
fn hip_embedding_status_translation_preserves_status_and_execution_boundary() {
    let execute = hip_embedding_status(EmbeddingExecutionOperation::Execute, 1);
    let synchronize = hip_embedding_status(EmbeddingExecutionOperation::Synchronize, 2);
    let memory = hip_memory_status(DeviceMemoryOperation::Synchronize, 3);

    assert!(matches!(
        execute,
        BackendError::HipEmbeddingStatus {
            operation: EmbeddingExecutionOperation::Execute,
            status: 1,
            ..
        }
    ));
    assert!(matches!(
        synchronize,
        BackendError::HipEmbeddingStatus {
            operation: EmbeddingExecutionOperation::Synchronize,
            status: 2,
            ..
        }
    ));
    assert!(matches!(
        memory,
        BackendError::HipMemoryStatus {
            operation: DeviceMemoryOperation::Synchronize,
            status: 3,
            ..
        }
    ));
}

/// Lengths of the expert tensors of DeepSeek V4.1 and V4, and the bytes the
/// card counted for each of many such allocations.
#[test]
fn allocation_footprints_are_those_the_card_counted() {
    let footprint =
        <super::RocmDeviceMemory as atlas_backend::DeviceMemoryBackend>::allocation_footprint;
    assert_eq!(footprint(5_898_240), 3 << 21);
    assert_eq!(footprint(368_640), (2 << 20) / 5);
    assert_eq!(footprint(4 << 20), 4 << 20);
    assert_eq!(footprint(256 << 10), 256 << 10);
    assert_eq!(footprint((1 << 20) + 1), 2 << 20);
    assert_eq!(footprint(2 << 20), 2 << 20);
    assert_eq!(footprint((2 << 20) - 1), 2 << 20);
    assert_eq!(footprint(1), 4 << 10);
    for byte_len in (1..40 << 20).step_by(77_777) {
        assert!(footprint(byte_len) >= byte_len);
    }
}
