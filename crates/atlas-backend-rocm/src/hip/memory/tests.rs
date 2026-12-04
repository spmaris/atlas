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
