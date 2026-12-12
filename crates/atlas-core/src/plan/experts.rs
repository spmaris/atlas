use std::collections::{BTreeMap, BTreeSet};

use super::{Operation, OperationKind};
use crate::{
    PlanError, StoredDType, TensorId, TensorRole, TensorSpec, WeightGroup, WeightGroupId,
    WeightGroupKind,
    role_check::{claim_row_scale, row_scales_claimed},
};

pub(super) fn validate_expert_operation(
    operation: &Operation,
    metadata: crate::ExpertPlan,
    groups: &BTreeMap<WeightGroupId, WeightGroup>,
    tensors: &BTreeMap<TensorId, TensorSpec>,
) -> Result<(), crate::ExpertPlanError> {
    let layer = match operation.kind() {
        OperationKind::SparseExperts { layer } => *layer,
        _ => return Err(crate::ExpertPlanError::Contract),
    };
    let routed = match operation.routed_weight_groups() {
        Some(v) => v,
        None => return Err(crate::ExpertPlanError::Contract),
    };
    for id in routed.candidates() {
        let group = match groups.get(&id) {
            Some(g) if matches!(g.kind(),WeightGroupKind::Expert{layer:l,..} if *l==layer) => g,
            _ => return Err(crate::ExpertPlanError::Contract),
        };
        match validate_expert_group_members(group, metadata, tensors) {
            Ok(()) => {}
            Err(error) => return Err(error),
        }
    }
    validate_shared_expert(operation, metadata, layer, groups, tensors)
}
/// Checks every member of one routed expert group. All packed projections of
/// a group share one block size, which fixes the scale dtype: 32-blocks use
/// `F8E8M0` and no tensor scale, 16-blocks use `F8E4M3` and one F32 `[1]`
/// tensor scale per projection.
fn validate_expert_group_members(
    group: &WeightGroup,
    metadata: crate::ExpertPlan,
    tensors: &BTreeMap<TensorId, TensorSpec>,
) -> Result<(), crate::ExpertPlanError> {
    let mut block: Option<[u32; 2]> = None;
    let mut weight_roles = Vec::new();
    let mut tensor_scale_roles = Vec::new();
    let mut scale_dtypes = Vec::new();
    for m in group.members() {
        let tensor = match m.effective_spec(tensors) {
            Some(t) => t,
            None => return Err(crate::ExpertPlanError::Contract),
        };
        match m.role() {
            TensorRole::ExpertGateWeight
            | TensorRole::ExpertUpWeight
            | TensorRole::ExpertGateUpWeight
            | TensorRole::ExpertDownWeight => {
                match metadata.validate_projection(m.role(), &tensor) {
                    Ok(()) => {}
                    Err(e) => return Err(e),
                }
                weight_roles.push(m.role());
                if let Some(q) = tensor.quantization() {
                    if block.is_some_and(|existing| existing != q.block_size()) {
                        return Err(crate::ExpertPlanError::Contract);
                    }
                    block = Some(q.block_size());
                }
            }
            TensorRole::ExpertGateScale
            | TensorRole::ExpertUpScale
            | TensorRole::ExpertGateUpScale
            | TensorRole::ExpertDownScale => scale_dtypes.push(tensor.stored_dtype()),
            TensorRole::ExpertGateUpTensorScale | TensorRole::ExpertDownTensorScale
                if tensor.stored_dtype() == StoredDType::F32
                    && tensor.shape() == [1]
                    && tensor.packed_layout().is_none()
                    && tensor.quantization().is_none() =>
            {
                tensor_scale_roles.push(m.role());
            }
            _ => return Err(crate::ExpertPlanError::Contract),
        }
    }
    let (scale_dtype, tensor_scaled) = match block {
        Some([1, 16]) => (StoredDType::F8E4M3, true),
        _ => (StoredDType::F8E8M0, false),
    };
    if scale_dtypes.iter().any(|dtype| *dtype != scale_dtype) {
        return Err(crate::ExpertPlanError::Contract);
    }
    if !tensor_scaled {
        return if tensor_scale_roles.is_empty() {
            Ok(())
        } else {
            Err(crate::ExpertPlanError::Contract)
        };
    }
    // One tensor scale per packed projection, in the role matching it.
    let mut expected = Vec::new();
    for role in weight_roles {
        match role {
            TensorRole::ExpertGateUpWeight => expected.push(TensorRole::ExpertGateUpTensorScale),
            TensorRole::ExpertDownWeight => expected.push(TensorRole::ExpertDownTensorScale),
            _ => return Err(crate::ExpertPlanError::Contract),
        }
    }
    expected.sort();
    tensor_scale_roles.sort();
    if expected == tensor_scale_roles {
        Ok(())
    } else {
        Err(crate::ExpertPlanError::Contract)
    }
}
fn validate_shared_expert(
    operation: &Operation,
    metadata: crate::ExpertPlan,
    layer: u32,
    groups: &BTreeMap<WeightGroupId, WeightGroup>,
    tensors: &BTreeMap<TensorId, TensorSpec>,
) -> Result<(), crate::ExpertPlanError> {
    let shared = match metadata.shared_group() {
        Some(value) => value,
        None => return Ok(()),
    };
    let group = match groups.get(&shared) {
        Some(g)
            if matches!(g.kind(), WeightGroupKind::SharedExpert { layer: l } if *l == layer)
                && operation.required_weight_groups().any(|id| id == shared) =>
        {
            g
        }
        _ => return Err(crate::ExpertPlanError::SharedGroup),
    };
    let mut roles = BTreeSet::new();
    let mut ids = BTreeSet::new();
    let gate_weight = group
        .members()
        .find(|member| member.role() == TensorRole::SharedExpertGateWeight);
    if gate_weight.is_some() != metadata.has_gated_shared_expert() {
        return Err(crate::ExpertPlanError::SharedProjection);
    }
    if let Some(member) = gate_weight {
        let ok = match member.effective_spec(tensors) {
            Some(spec) => {
                spec.packed_layout().is_none()
                    && spec.quantization().is_none()
                    && matches!(spec.stored_dtype(), StoredDType::F32 | StoredDType::Bf16)
                    && spec.logical_shape() == [1, metadata.hidden_size()]
            }
            None => false,
        };
        if !ok {
            return Err(crate::ExpertPlanError::SharedProjection);
        }
    }
    for member in group.members() {
        if matches!(
            member.role(),
            TensorRole::SharedExpertGateWeight | TensorRole::RowScale
        ) {
            continue;
        }
        let known = matches!(
            member.role(),
            TensorRole::ExpertGateWeight
                | TensorRole::ExpertGateScale
                | TensorRole::ExpertUpWeight
                | TensorRole::ExpertUpScale
                | TensorRole::ExpertDownWeight
                | TensorRole::ExpertDownScale
        );
        if !known || !roles.insert(member.role()) || !ids.insert(member.tensor()) {
            return Err(crate::ExpertPlanError::SharedProjection);
        }
    }
    let mut used = 0;
    let mut claimed = BTreeSet::new();
    for (weight_role, scale_role) in [
        (TensorRole::ExpertGateWeight, TensorRole::ExpertGateScale),
        (TensorRole::ExpertUpWeight, TensorRole::ExpertUpScale),
        (TensorRole::ExpertDownWeight, TensorRole::ExpertDownScale),
    ] {
        let find = |role: TensorRole| {
            group
                .members()
                .find(|member| member.role() == role)
                .and_then(|member| member.effective_spec(tensors))
        };
        let weight = match find(weight_role) {
            Some(value) => value,
            None => return Err(crate::ExpertPlanError::SharedProjection),
        };
        let row_scale = if weight.stored_dtype() == StoredDType::I8 {
            if !claim_row_scale(group, tensors, &weight, &mut claimed) {
                return Err(crate::ExpertPlanError::SharedProjection);
            }
            weight
                .quantization()
                .and_then(|quantization| quantization.scale())
                .and_then(|id| tensors.get(&id))
        } else {
            None
        };
        let scale = find(scale_role);
        if row_scale.is_some() && scale.is_some() {
            return Err(crate::ExpertPlanError::SharedProjection);
        }
        let scale_spec = row_scale.or(scale.as_deref());
        match metadata.validate_shared_projection(weight_role, &weight, scale_spec) {
            Ok(()) => {}
            Err(error) => return Err(error),
        }
        used += 1 + usize::from(scale_spec.is_some());
    }
    if !row_scales_claimed(group, &claimed)
        || used + usize::from(gate_weight.is_some()) != group.members().len()
    {
        return Err(crate::ExpertPlanError::SharedProjection);
    }
    Ok(())
}
pub(super) fn validate_expert_roles(
    group: &WeightGroup,
    tensors: &BTreeMap<TensorId, TensorSpec>,
) -> Result<(), PlanError> {
    let mut roles = BTreeSet::new();
    for member in group.members() {
        if !roles.insert(member.role()) {
            return Err(PlanError::DuplicateTensorRole {
                group: group.id(),
                role: member.role(),
            });
        }
    }
    if roles.contains(&TensorRole::ExpertGateUpWeight) {
        for role in [
            TensorRole::ExpertGateWeight,
            TensorRole::ExpertUpWeight,
            TensorRole::ExpertGateScale,
            TensorRole::ExpertUpScale,
        ] {
            if roles.contains(&role) {
                return Err(PlanError::DuplicateTensorRole {
                    group: group.id(),
                    role,
                });
            }
        }
        if !roles.contains(&TensorRole::ExpertDownWeight) {
            return Err(PlanError::MissingExpertTensorRole {
                group: group.id(),
                role: TensorRole::ExpertDownWeight,
            });
        }
        for (weight_role, scale_role) in [
            (
                TensorRole::ExpertGateUpWeight,
                TensorRole::ExpertGateUpScale,
            ),
            (TensorRole::ExpertDownWeight, TensorRole::ExpertDownScale),
        ] {
            match validate_scale_pair(group, tensors, weight_role, scale_role) {
                Ok(()) => {}
                Err(error) => return Err(error),
            }
            let names_scale = group
                .members()
                .find(|member| member.role() == weight_role)
                .and_then(|member| tensors.get(&member.tensor()))
                .and_then(TensorSpec::quantization)
                .is_some_and(|quantization| quantization.scale().is_some());
            if !names_scale && roles.contains(&scale_role) {
                return Err(PlanError::DuplicateTensorRole {
                    group: group.id(),
                    role: scale_role,
                });
            }
        }
        return Ok(());
    }
    for role in [
        TensorRole::ExpertGateWeight,
        TensorRole::ExpertUpWeight,
        TensorRole::ExpertDownWeight,
    ] {
        if !roles.contains(&role) {
            return Err(PlanError::MissingExpertTensorRole {
                group: group.id(),
                role,
            });
        }
    }
    for (weight_role, scale_role) in [
        (TensorRole::ExpertGateWeight, TensorRole::ExpertGateScale),
        (TensorRole::ExpertUpWeight, TensorRole::ExpertUpScale),
        (TensorRole::ExpertDownWeight, TensorRole::ExpertDownScale),
    ] {
        match validate_scale_pair(group, tensors, weight_role, scale_role) {
            Ok(()) => {}
            Err(error) => return Err(error),
        }
    }
    Ok(())
}
/// A weight whose quantization names a scale tensor needs a member of
/// `scale_role` that is exactly that tensor.
fn validate_scale_pair(
    group: &WeightGroup,
    tensors: &BTreeMap<TensorId, TensorSpec>,
    weight_role: TensorRole,
    scale_role: TensorRole,
) -> Result<(), PlanError> {
    let weight_id = match group.members().find_map(|member| {
        if member.role() == weight_role {
            Some(member.tensor())
        } else {
            None
        }
    }) {
        Some(value) => value,
        None => {
            return Err(PlanError::MissingExpertTensorRole {
                group: group.id(),
                role: weight_role,
            });
        }
    };
    let scale_id = match tensors.get(&weight_id).and_then(TensorSpec::quantization) {
        Some(quantization) => quantization.scale(),
        None => None,
    };
    if let Some(expected) = scale_id {
        let actual = match group.members().find_map(|member| {
            if member.role() == scale_role {
                Some(member.tensor())
            } else {
                None
            }
        }) {
            Some(value) => value,
            None => {
                return Err(PlanError::MissingExpertTensorRole {
                    group: group.id(),
                    role: scale_role,
                });
            }
        };
        if actual != expected {
            return Err(PlanError::ExpertScaleRoleMismatch {
                group: group.id(),
                role: scale_role,
                expected,
                actual,
            });
        }
    }
    Ok(())
}
