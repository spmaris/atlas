use std::collections::{BTreeMap, BTreeSet};

use super::{Operation, OperationKind};
use crate::{
    LogicalElementKind, PlanError, StoredDType, TensorId, TensorRole, TensorSpec, WeightGroup,
    WeightGroupId, WeightGroupKind,
};

pub(super) fn validate_dense_attention(
    operation: &Operation,
    metadata: crate::DenseAttentionPlan,
    groups: &BTreeMap<WeightGroupId, WeightGroup>,
    tensors: &BTreeMap<TensorId, TensorSpec>,
) -> Result<(), crate::AttentionPlanError> {
    use crate::AttentionPlanError;
    let layer = match operation.kind() {
        OperationKind::Attention { layer } => *layer,
        _ => return Err(AttentionPlanError::WeightGroup),
    };
    let group = match operation
        .required_weight_groups()
        .next()
        .and_then(|id| groups.get(&id))
    {
        Some(g) if g.kind() == &WeightGroupKind::Attention { layer } => g,
        _ => return Err(AttentionPlanError::WeightGroup),
    };
    if group.members().len() != 5 {
        return Err(AttentionPlanError::RoleCount);
    }
    let mut identities = BTreeSet::new();
    for role in crate::DENSE_ATTENTION_ROLES {
        let mut members = group.members().filter(|m| m.role() == role);
        let member = match members.next() {
            Some(m) if members.next().is_none() => m,
            _ => return Err(AttentionPlanError::TensorRole { role }),
        };
        if !identities.insert(member.tensor()) {
            return Err(AttentionPlanError::TensorRole { role });
        }
        let tensor = match member.effective_spec(tensors) {
            Some(t) => t,
            None => return Err(AttentionPlanError::TensorShape { role }),
        };
        let shape = if role == TensorRole::Normalization {
            vec![metadata.hidden_size()]
        } else {
            vec![metadata.hidden_size(), metadata.hidden_size()]
        };
        if tensor.shape() != shape
            || tensor.quantization().is_some()
            || tensor.packed_layout().is_some()
        {
            return Err(AttentionPlanError::TensorShape { role });
        }
        if !matches!(tensor.stored_dtype(), StoredDType::F32 | StoredDType::Bf16) {
            return Err(AttentionPlanError::TensorDType {
                role,
                dtype: tensor.stored_dtype(),
            });
        }
    }
    Ok(())
}

pub(super) fn validate_latent_attention(
    operation: &Operation,
    metadata: crate::LatentSinkAttentionPlan,
    groups: &BTreeMap<WeightGroupId, WeightGroup>,
    tensors: &BTreeMap<TensorId, TensorSpec>,
) -> Result<(), crate::AttentionPlanError> {
    use crate::AttentionPlanError;
    let layer = match operation.kind() {
        OperationKind::Attention { layer } => *layer,
        _ => return Err(AttentionPlanError::LatentWeightGroup),
    };
    if operation.routed_weight_groups().is_some() {
        return Err(AttentionPlanError::LatentWeightGroup);
    }
    let mut required = operation.required_weight_groups();
    let group = match required.next().and_then(|id| groups.get(&id)) {
        Some(g) if required.next().is_none() => g,
        _ => return Err(AttentionPlanError::LatentWeightGroup),
    };
    metadata.validate_group(layer, group, tensors)
}

pub(super) fn validate_packed_layout(tensor: &TensorSpec) -> Result<(), PlanError> {
    let layout = match tensor.packed_layout() {
        Some(value) => value,
        None => return Ok(()),
    };
    if layout.logical_element_kind() != LogicalElementKind::Float4E2M1 {
        return Err(PlanError::InvalidPackedLogicalElementKind {
            tensor: tensor.id(),
            logical_element_kind: layout.logical_element_kind(),
        });
    }
    if !matches!(tensor.stored_dtype(), StoredDType::I8 | StoredDType::U8) {
        return Err(PlanError::InvalidPackedStorageDType {
            tensor: tensor.id(),
            stored_dtype: tensor.stored_dtype(),
        });
    }
    if tensor.shape().len() != layout.logical_shape().len() {
        return Err(PlanError::PackedRankMismatch {
            tensor: tensor.id(),
            stored_rank: tensor.shape().len(),
            logical_rank: layout.logical_shape().len(),
        });
    }
    if layout.packed_axis() >= tensor.shape().len() {
        return Err(PlanError::PackedAxisOutOfBounds {
            tensor: tensor.id(),
            axis: layout.packed_axis(),
            rank: tensor.shape().len(),
        });
    }
    if layout.elements_per_storage_element() != 2 {
        return Err(PlanError::InvalidPackedElementCount {
            tensor: tensor.id(),
            expected: 2,
            actual: layout.elements_per_storage_element(),
        });
    }
    for (axis, (stored_dimension, logical_dimension)) in tensor
        .shape()
        .iter()
        .copied()
        .zip(layout.logical_shape().iter().copied())
        .enumerate()
    {
        let expected_logical_dimension = if axis == layout.packed_axis() {
            match stored_dimension.checked_mul(u64::from(layout.elements_per_storage_element())) {
                Some(value) => value,
                None => {
                    return Err(PlanError::PackedShapeOverflow {
                        tensor: tensor.id(),
                        axis,
                    });
                }
            }
        } else {
            stored_dimension
        };
        if logical_dimension != expected_logical_dimension {
            return Err(PlanError::PackedShapeMismatch {
                tensor: tensor.id(),
                axis,
                stored_dimension,
                logical_dimension,
                expected_logical_dimension,
            });
        }
    }
    Ok(())
}

pub(super) fn validate_quantization(
    tensor: &TensorSpec,
    tensors: &BTreeMap<TensorId, TensorSpec>,
) -> Result<(), PlanError> {
    let quantization = match tensor.quantization() {
        Some(value) => value,
        None => return Ok(()),
    };
    let scale_id = match quantization.scale() {
        Some(value) => value,
        None => return Ok(()),
    };
    let scale = match tensors.get(&scale_id) {
        Some(value) => value,
        None => {
            return Err(PlanError::UnknownQuantizationScale {
                tensor: tensor.id(),
                scale: scale_id,
            });
        }
    };
    if let [rows, cols] = tensor.logical_shape()
        && tensor.stored_dtype() == StoredDType::I8
        && tensor.packed_layout().is_none()
        && quantization.block_size()[0] == 1
        && u64::from(quantization.block_size()[1]) == *cols
    {
        // I8 codes with one scale per row: the scale is `[rows]`, not blocked.
        if scale.shape().len() != 1 {
            return Err(PlanError::QuantizationScaleRankMismatch {
                tensor: tensor.id(),
                scale: scale_id,
                expected: 1,
                actual: scale.shape().len(),
            });
        }
        if scale.shape() != [*rows] {
            return Err(PlanError::QuantizationScaleShapeMismatch {
                tensor: tensor.id(),
                scale: scale_id,
                expected: vec![*rows],
                actual: scale.shape().to_vec(),
            });
        }
        if scale.stored_dtype() != StoredDType::F32 {
            return Err(PlanError::InvalidRowScaleDType {
                tensor: tensor.id(),
                scale: scale_id,
                actual: scale.stored_dtype(),
            });
        }
        return Ok(());
    }
    // A rank-3 tensor with a 2-D block fuses a leading axis (experts) that is
    // never blocked: block 1 on axis 0.
    let block_size = match (quantization.block_size(), tensor.logical_shape().len()) {
        (block, 3) => vec![1, block[0], block[1]],
        (block, _) => block.to_vec(),
    };
    if tensor.logical_shape().len() != block_size.len() {
        return Err(PlanError::QuantizationRankMismatch {
            tensor: tensor.id(),
            logical_rank: tensor.logical_shape().len(),
            block_rank: block_size.len(),
        });
    }
    if scale.shape().len() != tensor.logical_shape().len() {
        return Err(PlanError::QuantizationScaleRankMismatch {
            tensor: tensor.id(),
            scale: scale_id,
            expected: tensor.logical_shape().len(),
            actual: scale.shape().len(),
        });
    }
    let mut expected = Vec::with_capacity(tensor.logical_shape().len());
    for (axis, (dimension, block)) in tensor
        .logical_shape()
        .iter()
        .copied()
        .zip(block_size.iter().copied())
        .enumerate()
    {
        if block == 0 {
            return Err(PlanError::InvalidQuantizationBlockDimension {
                tensor: tensor.id(),
                axis,
            });
        }
        let block = u64::from(block);
        let quotient = dimension / block;
        let remainder = dimension % block;
        let blocks = if remainder == 0 {
            quotient
        } else {
            match quotient.checked_add(1) {
                Some(value) => value,
                None => {
                    return Err(PlanError::QuantizationShapeOverflow {
                        tensor: tensor.id(),
                        axis,
                    });
                }
            }
        };
        expected.push(blocks);
    }
    if scale.shape() != expected {
        return Err(PlanError::QuantizationScaleShapeMismatch {
            tensor: tensor.id(),
            scale: scale_id,
            expected,
            actual: scale.shape().to_vec(),
        });
    }
    Ok(())
}

pub(super) fn validate_rms_normalization(
    operation: &Operation,
    metadata: crate::RmsNormalizationPlan,
    groups: &BTreeMap<WeightGroupId, WeightGroup>,
    tensors: &BTreeMap<TensorId, TensorSpec>,
) -> Result<(), crate::NormalizationPlanError> {
    if operation.kind() != &OperationKind::FinalNormalization {
        return Err(crate::NormalizationPlanError::Contract);
    }
    let mut required = operation.required_weight_groups();
    let group = match required.next().and_then(|id| groups.get(&id)) {
        Some(group)
            if required.next().is_none() && group.kind() == &WeightGroupKind::Normalization =>
        {
            group
        }
        _ => return Err(crate::NormalizationPlanError::Contract),
    };
    let mut members = group.members();
    let member = match members.next() {
        Some(member) if members.next().is_none() => member,
        _ => return Err(crate::NormalizationPlanError::Contract),
    };
    let tensor = match member.effective_spec(tensors) {
        Some(tensor) => tensor,
        None => return Err(crate::NormalizationPlanError::Contract),
    };
    metadata.validate_weight(member.role(), &tensor)
}
