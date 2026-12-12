use std::collections::BTreeSet;

use atlas_checkpoint::CheckpointIndex;
use atlas_core::{TensorSpec, WeightGroup};
use atlas_model_api::{
    ModelError,
    tensor_spec::{ModelTensorDeclaration, resolve_tensor_spec},
};

use crate::{
    Qwen4Config, Qwen4DenseInt8, Qwen4ExpertFormat, Qwen4TensorEntry, declare::Declaration,
    names::DRAFT_PREFIX,
};

/// Checkpoint tensors the text runtime never loads. Anything else the
/// inventory does not declare is an error.
pub const NON_TEXT_PREFIXES: [&str; 1] = ["model.visual."];

/// Every text tensor the checkpoint must hold, including the n-gram table
/// shards.
pub fn tensor_inventory(config: &Qwen4Config) -> Result<Vec<Qwen4TensorEntry>, ModelError> {
    tensor_inventory_for(config, Qwen4ExpertFormat::Bf16)
}

/// [`tensor_inventory`] for a given expert storage format.
pub fn tensor_inventory_for(
    config: &Qwen4Config,
    format: Qwen4ExpertFormat,
) -> Result<Vec<Qwen4TensorEntry>, ModelError> {
    tensor_inventory_with_int8(config, format, &Qwen4DenseInt8::none())
}

/// [`tensor_inventory_for`] with the `int8` dense matrices stored as I8 codes
/// and F32 row scales.
pub fn tensor_inventory_with_int8(
    config: &Qwen4Config,
    format: Qwen4ExpertFormat,
    int8: &Qwen4DenseInt8,
) -> Result<Vec<Qwen4TensorEntry>, ModelError> {
    match Declaration::with_int8(config, format, int8) {
        Ok(declaration) => Ok(declaration.entries),
        Err(error) => Err(error),
    }
}

/// [`tensor_inventory_with_int8`] followed by the draft head's tensors.
pub fn draft_tensor_inventory_with_int8(
    config: &Qwen4Config,
    format: Qwen4ExpertFormat,
    int8: &Qwen4DenseInt8,
) -> Result<Vec<Qwen4TensorEntry>, ModelError> {
    match Declaration::build(config, format, int8, true) {
        Ok(declaration) => Ok(declaration.entries),
        Err(error) => Err(error),
    }
}

/// The weight groups of the model: one group per routed expert, always-resident
/// groups for everything else except the n-gram table shards, which belong to
/// no group.
pub fn weight_groups(config: &Qwen4Config) -> Result<Vec<WeightGroup>, ModelError> {
    weight_groups_for(config, Qwen4ExpertFormat::Bf16)
}

/// [`weight_groups`] for a given expert storage format.
pub fn weight_groups_for(
    config: &Qwen4Config,
    format: Qwen4ExpertFormat,
) -> Result<Vec<WeightGroup>, ModelError> {
    weight_groups_with_int8(config, format, &Qwen4DenseInt8::none())
}

/// [`weight_groups_for`] with the `int8` dense matrices stored as I8 codes
/// and F32 row scales.
pub fn weight_groups_with_int8(
    config: &Qwen4Config,
    format: Qwen4ExpertFormat,
    int8: &Qwen4DenseInt8,
) -> Result<Vec<WeightGroup>, ModelError> {
    match Declaration::with_int8(config, format, int8) {
        Ok(declaration) => Ok(declaration.weight_groups()),
        Err(error) => Err(error),
    }
}

/// Whether `checkpoint` carries any draft-head tensor.
pub(crate) fn has_draft_head(checkpoint: &CheckpointIndex) -> bool {
    checkpoint
        .tensors()
        .any(|tensor| tensor.name().starts_with(DRAFT_PREFIX))
}

/// Resolves the whole inventory against `checkpoint` and refuses missing,
/// mis-shaped or mis-typed tensors and any checkpoint tensor that is neither
/// declared nor under a [`NON_TEXT_PREFIXES`] prefix. A checkpoint with any
/// `mtp.` tensor must hold the complete draft head.
pub fn resolve_tensor_inventory(
    config: &Qwen4Config,
    checkpoint: &CheckpointIndex,
) -> Result<Vec<TensorSpec>, ModelError> {
    resolve_tensor_inventory_for(config, Qwen4ExpertFormat::Bf16, checkpoint)
}

/// [`resolve_tensor_inventory`] for a given expert storage format.
pub fn resolve_tensor_inventory_for(
    config: &Qwen4Config,
    format: Qwen4ExpertFormat,
    checkpoint: &CheckpointIndex,
) -> Result<Vec<TensorSpec>, ModelError> {
    resolve_tensor_inventory_with_int8(config, format, &Qwen4DenseInt8::none(), checkpoint)
}

/// [`resolve_tensor_inventory_for`] with the `int8` dense matrices stored as
/// I8 codes and F32 row scales.
pub fn resolve_tensor_inventory_with_int8(
    config: &Qwen4Config,
    format: Qwen4ExpertFormat,
    int8: &Qwen4DenseInt8,
    checkpoint: &CheckpointIndex,
) -> Result<Vec<TensorSpec>, ModelError> {
    let entries = match Declaration::build(config, format, int8, has_draft_head(checkpoint)) {
        Ok(declaration) => declaration.entries,
        Err(error) => return Err(error),
    };
    for entry in &entries {
        if entry.name().starts_with(DRAFT_PREFIX)
            && checkpoint.tensor_by_name(entry.name()).is_none()
        {
            return Err(ModelError::IncompleteDraftHead {
                missing: entry.name().to_owned(),
            });
        }
    }
    let mut specs = Vec::with_capacity(entries.len());
    let mut declared = BTreeSet::new();
    for entry in &entries {
        let declaration = match entry.packed_layout() {
            Some(layout) => ModelTensorDeclaration::new_packed(
                entry.name(),
                entry.shape().to_vec(),
                entry.dtype(),
                entry.quantization().cloned(),
                layout.clone(),
            ),
            None => ModelTensorDeclaration::new(
                entry.name(),
                entry.shape().to_vec(),
                entry.dtype(),
                entry.quantization().cloned(),
            ),
        };
        match resolve_tensor_spec(checkpoint, declaration) {
            Ok(spec) => specs.push(spec),
            Err(error) => return Err(error),
        }
        declared.insert(entry.name());
    }
    for tensor in checkpoint.tensors() {
        let excluded = NON_TEXT_PREFIXES
            .iter()
            .any(|prefix| tensor.name().starts_with(prefix));
        if !excluded && !declared.contains(tensor.name()) {
            return Err(ModelError::UnexpectedTensor {
                name: tensor.name().to_owned(),
            });
        }
    }
    Ok(specs)
}
