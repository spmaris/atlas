use std::collections::{BTreeMap, BTreeSet};

use super::{Operation, OperationKind, Segment};
use crate::{
    PreMixTiming, StoredDType, TensorId, TensorRole, TensorSpec, WeightGroup, WeightGroupId,
    WeightGroupKind, WeightGroupMember,
    role_check::{claim_row_scale, row_scales_claimed},
};

pub(super) fn validate_stream_operation(
    operation_index: usize,
    segment: Segment,
    operation: &Operation,
    operations: &[Operation],
    groups: &BTreeMap<WeightGroupId, WeightGroup>,
    tensors: &BTreeMap<TensorId, TensorSpec>,
) -> Result<(), crate::HyperConnectionPlanError> {
    use crate::HyperConnectionPlanError as Error;
    if operation.low_rank_hyper_connection().is_some() {
        return super::low_rank::validate_low_rank_stream(
            operation_index,
            segment,
            operation,
            operations,
            groups,
            tensors,
        );
    }
    let single_group = || -> Result<&WeightGroup, Error> {
        if operation.routed_weight_groups().is_some() {
            return Err(Error::Contract);
        }
        let mut required = operation.required_weight_groups();
        match required.next().and_then(|id| groups.get(&id)) {
            Some(group) if required.next().is_none() => Ok(group),
            _ => Err(Error::Contract),
        }
    };
    match operation.kind() {
        OperationKind::StreamMix { layer, site } => {
            let plan = match operation.hyper_connection() {
                Some(value) => value,
                None => return Err(Error::Contract),
            };
            if plan.streams() < 2 {
                return Err(Error::SingleStream);
            }
            if mix_timings(&operations[..operation_index])
                .any(|timing| timing != plan.pre_mix_timing())
            {
                return Err(Error::PreMixTiming);
            }
            let group = match single_group() {
                Ok(value) => value,
                Err(error) => return Err(error),
            };
            plan.validate_group(*layer, *site, group, tensors)
        }
        OperationKind::StreamCombine { layer, site } => {
            let plan = match operation.hyper_connection() {
                Some(value) => value,
                None => return Err(Error::Contract),
            };
            if plan.streams() < 2 {
                return Err(Error::SingleStream);
            }
            if operation.required_weight_groups().len() != 0
                || operation.routed_weight_groups().is_some()
            {
                return Err(Error::Contract);
            }
            let mix = operations[..operation_index].iter().find(|candidate| {
                candidate.kind()
                    == &(OperationKind::StreamMix {
                        layer: *layer,
                        site: *site,
                    })
            });
            match mix.and_then(Operation::hyper_connection) {
                Some(mix_plan)
                    if mix_plan.streams() == plan.streams()
                        && mix_plan.hidden() == plan.hidden() =>
                {
                    if mix_plan.pre_mix_timing() == plan.pre_mix_timing() {
                        Ok(())
                    } else {
                        Err(Error::PreMixTiming)
                    }
                }
                _ => Err(Error::Contract),
            }
        }
        OperationKind::StreamCollapse => {
            if let Some(plan) = operation.carried_stream_collapse() {
                return validate_carried_collapse(plan, operation, &operations[..operation_index]);
            }
            let plan = match operation.stream_collapse() {
                Some(value) => value,
                None => return Err(Error::Contract),
            };
            if plan.streams() < 2 {
                return Err(Error::SingleStream);
            }
            let group = match single_group() {
                Ok(value) => value,
                Err(error) => return Err(error),
            };
            if mix_timings(&operations[..operation_index])
                .any(|timing| timing == PreMixTiming::PreviousSublayer)
            {
                return Err(Error::PreMixTiming);
            }
            plan.validate_group(group, tensors)
        }
        OperationKind::Embedding
        | OperationKind::Attention { .. }
        | OperationKind::Routing { .. }
        | OperationKind::SparseExperts { .. }
        | OperationKind::Residual { .. }
        | OperationKind::FinalNormalization
        | OperationKind::TokenMix { .. }
        | OperationKind::NgramEmbedding { .. }
        | OperationKind::DraftInput
        | OperationKind::LanguageModelHead => Ok(()),
    }
}

fn mix_timings(operations: &[Operation]) -> impl Iterator<Item = PreMixTiming> + '_ {
    operations
        .iter()
        .filter(|operation| matches!(operation.kind(), OperationKind::StreamMix { .. }))
        .filter_map(Operation::hyper_connection)
        .map(crate::HyperConnectionPlan::pre_mix_timing)
}

/// The carried mix is the one the last stream mix computed, so at least one
/// mix must precede the collapse and all of them must be delayed.
fn validate_carried_collapse(
    plan: crate::CarriedCollapsePlan,
    operation: &Operation,
    earlier: &[Operation],
) -> Result<(), crate::HyperConnectionPlanError> {
    use crate::HyperConnectionPlanError as Error;
    if plan.streams() < 2 {
        return Err(Error::SingleStream);
    }
    let last = earlier
        .iter()
        .rev()
        .filter(|operation| matches!(operation.kind(), OperationKind::StreamMix { .. }))
        .find_map(Operation::hyper_connection);
    match last {
        Some(mix)
            if mix.streams() == plan.streams()
                && mix.hidden() == plan.hidden()
                && operation.stream_collapse().is_none()
                && operation.required_weight_groups().len() == 0
                && operation.routed_weight_groups().is_none() => {}
        _ => return Err(Error::Contract),
    }
    if mix_timings(earlier).any(|timing| timing != PreMixTiming::PreviousSublayer) {
        return Err(Error::PreMixTiming);
    }
    Ok(())
}

pub(super) fn validate_dense_routing(
    operation: &Operation,
    metadata: &crate::DenseRoutingPlan,
    operations: &[Operation],
    groups: &BTreeMap<WeightGroupId, WeightGroup>,
    tensors: &BTreeMap<TensorId, TensorSpec>,
) -> Result<(), crate::RoutingError> {
    let invalid = crate::RoutingError::PlanContract;
    let layer = match operation.kind() {
        OperationKind::Routing { layer } => *layer,
        _ => return Err(invalid),
    };
    let mut required = operation.required_weight_groups();
    let group = match required.next().and_then(|id| groups.get(&id)) {
        Some(g) if required.next().is_none() && g.kind() == &WeightGroupKind::Router { layer } => g,
        _ => return Err(invalid),
    };
    let mut members = group.members();
    let member = match members.next() {
        Some(m) if members.next().is_none() && m.role() == TensorRole::Weight => m,
        _ => return Err(invalid),
    };
    let tensor = match member.effective_spec(tensors) {
        Some(t) => t,
        None => return Err(invalid),
    };
    if tensor.shape() != [metadata.candidates().len() as u64, metadata.hidden_size()]
        || !matches!(tensor.stored_dtype(), StoredDType::F32 | StoredDType::Bf16)
        || tensor.quantization().is_some()
        || tensor.packed_layout().is_some()
    {
        return Err(invalid);
    }
    validate_routing_consumer(
        layer,
        metadata.hidden_size(),
        metadata.candidates(),
        metadata.top_k(),
        |source| {
            source != crate::RoutingWeightSource::Normalized
                || metadata.normalization() == crate::RoutingNormalization::SelectedSoftmax
        },
        operations,
        groups,
    )
}

pub(super) struct ScoredRouter<'a> {
    pub(super) hidden: u64,
    pub(super) candidates: &'a [WeightGroupId],
    pub(super) top_k: usize,
    pub(super) selection_bias: bool,
    pub(super) vocabulary: Option<u64>,
}

pub(super) fn validate_scored_routing(
    operation: &Operation,
    router: &ScoredRouter<'_>,
    operations: &[Operation],
    groups: &BTreeMap<WeightGroupId, WeightGroup>,
    tensors: &BTreeMap<TensorId, TensorSpec>,
) -> Result<(), crate::RoutingError> {
    use crate::RoutingError;
    let layer = match operation.kind() {
        OperationKind::Routing { layer } => *layer,
        _ => return Err(RoutingError::PlanContract),
    };
    let mut required = operation.required_weight_groups();
    let group = match required.next().and_then(|id| groups.get(&id)) {
        Some(g)
            if required.next().is_none()
                && operation.routed_weight_groups().is_none()
                && g.kind() == &WeightGroupKind::Router { layer } =>
        {
            g
        }
        _ => return Err(RoutingError::PlanContract),
    };
    let mut weight = None;
    let mut bias = None;
    let mut table = None;
    for member in group.members() {
        let (slot, allowed) = match member.role() {
            TensorRole::Weight => (&mut weight, true),
            TensorRole::RouterSelectionBias => (&mut bias, router.selection_bias),
            TensorRole::RouterHashTable => (&mut table, router.vocabulary.is_some()),
            TensorRole::RowScale => continue,
            role => return Err(RoutingError::RouterTensorRole { role }),
        };
        if !allowed || slot.replace(member).is_some() {
            return Err(RoutingError::RouterTensorRole {
                role: member.role(),
            });
        }
    }
    let experts = router.candidates.len() as u64;
    let mut claimed = BTreeSet::new();
    let mut check = |role: TensorRole,
                     member: Option<&WeightGroupMember>,
                     shape: &[u64],
                     dtypes: &[StoredDType]|
     -> Result<(), RoutingError> {
        let tensor = match member.and_then(|member| member.effective_spec(tensors)) {
            Some(t) => t,
            None => return Err(RoutingError::RouterTensorRole { role }),
        };
        let row_int8 =
            tensor.stored_dtype() == StoredDType::I8 && dtypes.contains(&StoredDType::I8);
        let plain = if row_int8 {
            claim_row_scale(group, tensors, &tensor, &mut claimed)
        } else {
            tensor.quantization().is_none() && tensor.packed_layout().is_none()
        };
        if tensor.shape() != shape || !plain {
            return Err(RoutingError::RouterTensorShape { role });
        }
        if !dtypes.contains(&tensor.stored_dtype()) {
            return Err(RoutingError::RouterTensorDType {
                role,
                dtype: tensor.stored_dtype(),
            });
        }
        Ok(())
    };
    match check(
        TensorRole::Weight,
        weight,
        &[experts, router.hidden],
        &[StoredDType::F32, StoredDType::Bf16, StoredDType::I8],
    ) {
        Ok(()) => {}
        Err(error) => return Err(error),
    }
    if router.selection_bias {
        match check(
            TensorRole::RouterSelectionBias,
            bias,
            &[experts],
            &[StoredDType::F32],
        ) {
            Ok(()) => {}
            Err(error) => return Err(error),
        }
    }
    if let Some(vocabulary) = router.vocabulary {
        match check(
            TensorRole::RouterHashTable,
            table,
            &[vocabulary, router.top_k as u64],
            &[StoredDType::I64],
        ) {
            Ok(()) => {}
            Err(error) => return Err(error),
        }
    }
    if !row_scales_claimed(group, &claimed) {
        return Err(RoutingError::RouterTensorRole {
            role: TensorRole::RowScale,
        });
    }
    validate_routing_consumer(
        layer,
        router.hidden,
        router.candidates,
        router.top_k,
        |source| source == crate::RoutingWeightSource::Normalized,
        operations,
        groups,
    )
}

fn validate_routing_consumer(
    layer: u32,
    hidden: u64,
    candidates: &[WeightGroupId],
    top_k: usize,
    weight_source_ok: impl Fn(crate::RoutingWeightSource) -> bool,
    operations: &[Operation],
    groups: &BTreeMap<WeightGroupId, WeightGroup>,
) -> Result<(), crate::RoutingError> {
    let invalid = crate::RoutingError::PlanContract;
    let mut consumers = operations
        .iter()
        .filter(|o| o.kind() == &OperationKind::SparseExperts { layer });
    let consumer = match consumers.next() {
        Some(v) if consumers.next().is_none() => v,
        _ => return Err(invalid),
    };
    let routed = match consumer.routed_weight_groups() {
        Some(v) => v,
        None => return Err(invalid),
    };
    if let Some(expert) = consumer.expert_execution()
        && (expert.hidden_size() != hidden || !weight_source_ok(expert.weight_source()))
    {
        return Err(invalid);
    }
    if routed.max_active() != top_k || !routed.candidates().eq(candidates.iter().copied()) {
        return Err(invalid);
    }
    for id in candidates {
        match groups.get(id) {
            Some(g) if matches!(g.kind(),WeightGroupKind::Expert{layer:actual,..}if *actual==layer) =>
                {}
            _ => return Err(invalid),
        }
    }
    Ok(())
}
