use atlas_checkpoint::CheckpointIndex;
use atlas_core::{PackedTensorLayout, QuantizationMetadata, StoredDType, TensorId, TensorSpec};

use crate::ModelError;

pub(crate) struct ModelTensorDeclaration {
    name: String,
    stored_shape: Vec<u64>,
    stored_dtype: StoredDType,
    quantization: Option<QuantizationMetadata>,
    packed_layout: Option<PackedTensorLayout>,
}

impl ModelTensorDeclaration {
    pub(crate) fn new(
        name: impl Into<String>,
        stored_shape: Vec<u64>,
        stored_dtype: StoredDType,
        quantization: Option<QuantizationMetadata>,
    ) -> Self {
        Self {
            name: name.into(),
            stored_shape,
            stored_dtype,
            quantization,
            packed_layout: None,
        }
    }

    pub(crate) fn new_packed(
        name: impl Into<String>,
        stored_shape: Vec<u64>,
        stored_dtype: StoredDType,
        quantization: Option<QuantizationMetadata>,
        packed_layout: PackedTensorLayout,
    ) -> Self {
        Self {
            name: name.into(),
            stored_shape,
            stored_dtype,
            quantization,
            packed_layout: Some(packed_layout),
        }
    }
}

pub(crate) fn resolve_tensor_spec(
    checkpoint: &CheckpointIndex,
    declaration: ModelTensorDeclaration,
) -> Result<TensorSpec, ModelError> {
    let indexed = match checkpoint.tensor_by_name(&declaration.name) {
        Some(value) => value,
        None => {
            return Err(ModelError::MissingTensor {
                name: declaration.name,
            });
        }
    };
    let actual_dtype = indexed.dtype();
    if actual_dtype != declaration.stored_dtype {
        return Err(ModelError::UnexpectedTensorDType {
            name: declaration.name,
            expected: declaration.stored_dtype,
            actual: actual_dtype,
        });
    }
    if indexed.shape() != declaration.stored_shape {
        return Err(ModelError::UnexpectedTensorShape {
            name: declaration.name,
            expected: declaration.stored_shape,
            actual: indexed.shape().to_vec(),
        });
    }
    let id = TensorId::from_name(&declaration.name);
    match declaration.packed_layout {
        Some(layout) => Ok(TensorSpec::new_packed(
            id,
            declaration.name,
            declaration.stored_shape,
            declaration.stored_dtype,
            declaration.quantization,
            layout,
        )),
        None => Ok(TensorSpec::new(
            id,
            declaration.name,
            declaration.stored_shape,
            declaration.stored_dtype,
            declaration.quantization,
        )),
    }
}
