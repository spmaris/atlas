use atlas_checkpoint::CheckpointIndex;
use atlas_core::ModelPlan;

use crate::ModelError;

pub trait ModelAdapter<C> {
    fn build_plan(&self, config: &C, checkpoint: &CheckpointIndex)
    -> Result<ModelPlan, ModelError>;
}
