use super::*;

mod embedding_execution;
mod embedding_row;
mod embedding_staging;
mod embedding_validation;

use self::embedding_execution::{
    commit_embedding_activation, execute_embedding_rows, publish_embedding_outcome,
    synchronize_embedding,
};
use self::embedding_staging::{reserve_embedding_activation, stage_embedding_output};
use self::embedding_validation::{EmbeddingRequest, check_embedding};

/// The runtime's mutable device-side fields, borrowed disjointly from the
/// read-only stores the checked embedding views point into.
struct EmbeddingDevice<'a, B: DeviceMemoryBackend> {
    activation_store: &'a mut DeviceActivationStore<B::Allocation>,
    device_memory: &'a mut B,
}

impl<B: DeviceMemoryBackend> Runtime<B> {
    pub(super) fn execute_operation(
        &mut self,
        operation_index: usize,
        input: OperationInput,
        measurements: &mut crate::observability::ExecutionMeasurements,
    ) -> Result<SchedulerActionOutcome, RuntimeError>
    where
        B: EmbeddingExecutionBackend,
    {
        let started = Instant::now();
        if self.reads_checkpoint_row(operation_index) {
            match self.load_embedding_row(operation_index, input) {
                Ok(()) => {}
                Err(error) => return Err(error),
            }
        }
        let operation = match self.plan.operations().get(operation_index) {
            Some(value) => value,
            None => {
                return Err(RuntimeError::Scheduler(
                    crate::SchedulerError::UnknownOperation { operation_index },
                ));
            }
        };
        if operation.kind() != &OperationKind::Embedding {
            return Err(RuntimeError::UnsupportedOperation {
                operation: operation_index,
                kind: operation.kind().clone(),
            });
        }
        let context = match check_embedding(EmbeddingRequest {
            plan: &self.plan,
            operation,
            operation_index,
            input,
            expected_groups: &self.weights.expected_groups,
            residency: &self.weights.residency,
            device_store: &self.weights.device_store,
            device_id: self.device_memory.device().id(),
            row: self.embedding.active_row(),
        }) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        let mut device = EmbeddingDevice {
            activation_store: &mut self.activation_store,
            device_memory: &mut self.device_memory,
        };
        let activation = match reserve_embedding_activation(&mut device, &context) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        let (staged, output_index) = match stage_embedding_output(&mut device, &context, activation)
        {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        let staged = match execute_embedding_rows(
            &mut device,
            &context,
            activation,
            staged,
            output_index,
            measurements,
        ) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        let staged =
            match synchronize_embedding(&mut device, &context, activation, staged, measurements) {
                Ok(value) => value,
                Err(error) => return Err(error),
            };
        match commit_embedding_activation(&mut device, &context, activation, staged) {
            Ok(()) => {}
            Err(error) => return Err(error),
        }
        Ok(publish_embedding_outcome(
            &device, &context, activation, started,
        ))
    }
}
