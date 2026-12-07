use super::embedding_row::stored_row_bytes;
use super::*;
use atlas_backend::DeviceId;
use atlas_core::{ExecutionContext, Operation, TokenId};

use crate::{DeviceTensorBuffer, DeviceWeightGroup};

/// Borrows of the runtime fields the checks read, so the activation store and
/// device memory stay independently mutable while the checked views are alive.
pub(super) struct EmbeddingRequest<'a, A> {
    pub(super) plan: &'a ModelPlan,
    pub(super) operation: &'a Operation,
    pub(super) operation_index: usize,
    pub(super) input: OperationInput,
    pub(super) expected_groups: &'a BTreeMap<WeightGroupId, ExpectedWeightGroup>,
    pub(super) residency: &'a ResidencyManager,
    pub(super) device_store: &'a DeviceStore<A>,
    pub(super) device_id: DeviceId,
    pub(super) row: Option<&'a A>,
}

pub(super) enum EmbeddingWeights<'a, A> {
    Table {
        group: &'a DeviceWeightGroup<A>,
        tensor: &'a DeviceTensorBuffer,
    },
    Row {
        allocation: &'a A,
        bytes: u64,
    },
}

impl<A> Clone for EmbeddingWeights<'_, A> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<A> Copy for EmbeddingWeights<'_, A> {}

pub(super) struct EmbeddingContext<'a, A> {
    pub(super) execution: ExecutionContext,
    pub(super) operation_index: usize,
    pub(super) token: TokenId,
    pub(super) group: WeightGroupId,
    pub(super) tensor: &'a ExpectedWeightTensor,
    pub(super) weights: EmbeddingWeights<'a, A>,
    pub(super) hidden_size: u64,
    pub(super) streams: u64,
    pub(super) row_bytes: u64,
    pub(super) output_bytes: u64,
}

pub(super) fn check_embedding<'a, A: DeviceAllocation>(
    request: EmbeddingRequest<'a, A>,
) -> Result<EmbeddingContext<'a, A>, RuntimeError> {
    let EmbeddingRequest {
        plan,
        operation,
        operation_index,
        input,
        expected_groups,
        residency,
        device_store,
        device_id,
        row,
    } = request;
    let execution = input.execution();
    let token = execution.token_id();
    let group = match embedding_group(operation, operation_index, input) {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    let (expected, tensor) =
        match embedding_plan_tensor(expected_groups, operation_index, token, group) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
    let weights = match row {
        Some(allocation) => match stored_row_bytes(tensor) {
            Ok(bytes) => EmbeddingWeights::Row { allocation, bytes },
            Err(error) => return Err(error),
        },
        None => {
            match embedding_device_tensor(
                residency,
                device_store,
                device_id,
                group,
                expected,
                tensor,
            ) {
                Ok((group, tensor)) => EmbeddingWeights::Table { group, tensor },
                Err(error) => return Err(error),
            }
        }
    };
    let hidden_size = tensor.shape[1];
    let streams = u64::from(plan.residual_streams().get());
    let row_bytes = match hidden_size.checked_mul(4) {
        Some(value) => value,
        None => return Err(RuntimeError::ActivationByteOverflow { tensor: tensor.id }),
    };
    let output_bytes = match row_bytes.checked_mul(streams) {
        Some(value) => value,
        None => return Err(RuntimeError::ActivationByteOverflow { tensor: tensor.id }),
    };
    Ok(EmbeddingContext {
        execution,
        operation_index,
        token,
        group,
        tensor,
        weights,
        hidden_size,
        streams,
        row_bytes,
        output_bytes,
    })
}

pub(super) fn embedding_group(
    operation: &Operation,
    operation_index: usize,
    input: OperationInput,
) -> Result<WeightGroupId, RuntimeError> {
    if !matches!(input, OperationInput::Token { .. }) {
        return Err(RuntimeError::Scheduler(
            crate::SchedulerError::InappropriateOperationInput {
                operation: operation_index,
                kind: operation.kind().clone(),
                input,
            },
        ));
    }
    if operation.routed_weight_groups().is_some() {
        return Err(RuntimeError::EmbeddingRoutedGroups {
            operation: operation_index,
        });
    }
    let groups: Vec<WeightGroupId> = operation.required_weight_groups().collect();
    if groups.len() != 1 {
        return Err(RuntimeError::EmbeddingGroupCount {
            operation: operation_index,
            actual: groups.len(),
        });
    }
    Ok(groups[0])
}

pub(super) fn embedding_plan_tensor(
    expected_groups: &BTreeMap<WeightGroupId, ExpectedWeightGroup>,
    operation_index: usize,
    token: TokenId,
    group: WeightGroupId,
) -> Result<(&ExpectedWeightGroup, &ExpectedWeightTensor), RuntimeError> {
    let expected = match expected_groups.get(&group) {
        Some(value) => value,
        None => return Err(RuntimeError::UnknownWeightGroup { group }),
    };
    if expected.kind != WeightGroupKind::Embedding {
        return Err(RuntimeError::EmbeddingGroupKind {
            operation: operation_index,
            group,
            actual: expected.kind.clone(),
        });
    }
    if expected.tensors.len() != 1 {
        return Err(RuntimeError::EmbeddingTensorCount {
            group,
            actual: expected.tensors.len(),
        });
    }
    let tensor = &expected.tensors[0];
    if tensor.role != TensorRole::Weight {
        return Err(RuntimeError::EmbeddingTensorRole {
            tensor: tensor.id,
            actual: tensor.role,
        });
    }
    if tensor.shape.len() != 2 {
        return Err(RuntimeError::EmbeddingTensorRank {
            tensor: tensor.id,
            actual: tensor.shape.len(),
        });
    }
    let stored_element_bytes = match tensor.stored_dtype {
        StoredDType::F32 => 4_u64,
        StoredDType::Bf16 => 2_u64,
        actual => {
            return Err(RuntimeError::EmbeddingTensorDType {
                tensor: tensor.id,
                actual,
            });
        }
    };
    let expected_weight_bytes = match tensor.shape[0]
        .checked_mul(tensor.shape[1])
        .and_then(|elements| elements.checked_mul(stored_element_bytes))
    {
        Some(value) => value,
        None => return Err(RuntimeError::EmbeddingByteOverflow { tensor: tensor.id }),
    };
    if expected_weight_bytes != tensor.byte_len {
        return Err(RuntimeError::EmbeddingByteMismatch {
            tensor: tensor.id,
            expected: expected_weight_bytes,
            actual: tensor.byte_len,
        });
    }
    if token.value() >= tensor.shape[0] {
        return Err(RuntimeError::EmbeddingTokenOutOfBounds {
            token,
            vocabulary: tensor.shape[0],
        });
    }
    Ok((expected, tensor))
}

fn embedding_device_tensor<'a, A: DeviceAllocation>(
    residency: &ResidencyManager,
    device_store: &'a DeviceStore<A>,
    device_id: DeviceId,
    group: WeightGroupId,
    expected: &ExpectedWeightGroup,
    tensor: &ExpectedWeightTensor,
) -> Result<(&'a DeviceWeightGroup<A>, &'a DeviceTensorBuffer), RuntimeError> {
    let state = match residency.state(group) {
        Some(value) => value,
        None => return Err(RuntimeError::UnknownWeightGroup { group }),
    };
    let stored_group = match (state.device(), device_store.group(group)) {
        (TierState::Resident, Some(value)) => value,
        (TierState::Resident, None) | (TierState::Absent, Some(_)) => {
            return Err(RuntimeError::DeviceStoreResidencyMismatch {
                group,
                device: state.device(),
                store_present: device_store.group(group).is_some(),
            });
        }
        (device, _) => return Err(RuntimeError::DeviceStateNotReady { group, device }),
    };
    match device_store.validate_complete_group(group, &expected.tensor_ids, expected.byte_len) {
        Ok(()) => {}
        Err(source) => {
            return Err(RuntimeError::DeviceStoreContentsMismatch {
                group,
                device: TierState::Resident,
                source,
            });
        }
    }
    let stored_tensor = match stored_group.tensor(tensor.id) {
        Some(value) => value,
        None => {
            return Err(RuntimeError::DeviceStoreContentsMismatch {
                group,
                device: TierState::Resident,
                source: DeviceStoreError::MembershipMismatch {
                    group,
                    expected: 1,
                    actual: 0,
                },
            });
        }
    };
    if stored_tensor.role() != TensorRole::Weight {
        return Err(RuntimeError::EmbeddingTensorRole {
            tensor: tensor.id,
            actual: stored_tensor.role(),
        });
    }
    if stored_tensor.stored_dtype() != tensor.stored_dtype
        || stored_tensor.shape() != tensor.shape
        || stored_tensor.byte_len() != tensor.byte_len
        || stored_tensor.device_id() != device_id
    {
        return Err(RuntimeError::DeviceStoreContentsMismatch {
            group,
            device: TierState::Resident,
            source: DeviceStoreError::TensorByteMismatch {
                group,
                expected: tensor.byte_len,
                actual: stored_tensor.byte_len(),
            },
        });
    }
    Ok((stored_group, stored_tensor))
}
