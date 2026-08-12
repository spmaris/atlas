use atlas_checkpoint::{CheckpointIndex, IndexedTensor};
use atlas_core::{ModelPlan, WeightGroupId};

use crate::{
    ResidencyManager, ResidencyState, ResidencyTransition, RoutingDecision, RuntimeError,
    Scheduler, SchedulerAction,
};

pub struct Runtime {
    plan: ModelPlan,
    checkpoint: CheckpointIndex,
    residency: ResidencyManager,
}

impl Runtime {
    pub fn new(plan: ModelPlan, checkpoint: CheckpointIndex) -> Result<Self, RuntimeError> {
        for tensor in plan.tensors() {
            let indexed = match checkpoint.tensor_by_name(tensor.name()) {
                Some(value) => value,
                None => {
                    return Err(RuntimeError::UnresolvedTensor {
                        tensor: tensor.id(),
                        name: tensor.name().to_owned(),
                    });
                }
            };
            if tensor.stored_dtype() != indexed.dtype() {
                return Err(RuntimeError::TensorDTypeMismatch {
                    tensor: tensor.id(),
                    plan_dtype: tensor.stored_dtype(),
                    checkpoint_dtype: indexed.dtype(),
                });
            }
            if tensor.shape() != indexed.shape() {
                return Err(RuntimeError::TensorShapeMismatch {
                    tensor: tensor.id(),
                    plan_shape: tensor.shape().to_vec(),
                    checkpoint_shape: indexed.shape().to_vec(),
                });
            }
        }
        let residency = ResidencyManager::new(plan.weight_groups().map(|group| group.id()));
        Ok(Self {
            plan,
            checkpoint,
            residency,
        })
    }

    #[must_use]
    pub const fn plan(&self) -> &ModelPlan {
        &self.plan
    }

    pub fn next_actions(
        &self,
        operation_index: usize,
        routing: Option<&RoutingDecision>,
    ) -> Result<Vec<SchedulerAction>, RuntimeError> {
        match Scheduler::next_actions(&self.plan, operation_index, &self.residency, routing) {
            Ok(value) => Ok(value),
            Err(source) => Err(RuntimeError::Scheduler(source)),
        }
    }

    pub fn apply_residency_transition(
        &mut self,
        group: WeightGroupId,
        transition: ResidencyTransition,
    ) -> Result<(), RuntimeError> {
        match self.residency.apply(group, transition) {
            Ok(()) => Ok(()),
            Err(source) => Err(RuntimeError::Residency(source)),
        }
    }

    #[must_use]
    pub fn residency_state(&self, group: WeightGroupId) -> Option<ResidencyState> {
        self.residency.state(group)
    }

    #[must_use]
    pub fn indexed_tensor(&self, logical_name: &str) -> Option<&IndexedTensor> {
        self.checkpoint.tensor_by_name(logical_name)
    }
}
