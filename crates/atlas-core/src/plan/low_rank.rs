use std::collections::BTreeMap;

use super::{Operation, OperationKind, Segment};
use crate::{
    HyperConnectionPlanError as Error, TensorId, TensorSpec, WeightGroup, WeightGroupId,
    WeightGroupKind,
};

pub(super) fn validate_low_rank_stream(
    operation_index: usize,
    segment: Segment,
    operation: &Operation,
    operations: &[Operation],
    groups: &BTreeMap<WeightGroupId, WeightGroup>,
    tensors: &BTreeMap<TensorId, TensorSpec>,
) -> Result<(), Error> {
    let plan = match operation.low_rank_hyper_connection() {
        Some(value) => value,
        None => return Err(Error::Contract),
    };
    if operation.hyper_connection().is_some() || operation.stream_collapse().is_some() {
        return Err(Error::Contract);
    }
    if plan.streams() < 2 {
        return Err(Error::SingleStream);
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
        OperationKind::StreamMix { layer, site } if plan.has_inject() => {
            let group = match single_group() {
                Ok(value) => value,
                Err(error) => return Err(error),
            };
            let kind = WeightGroupKind::HyperConnection {
                layer: *layer,
                site: *site,
            };
            plan.validate_group(&kind, group, tensors)
        }
        OperationKind::StreamCombine { layer, site } if plan.has_inject() => {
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
            match mix.and_then(Operation::low_rank_hyper_connection) {
                Some(mix_plan) if mix_plan == plan => Ok(()),
                _ => Err(Error::Contract),
            }
        }
        OperationKind::StreamCollapse if !plan.has_inject() => {
            let group = match single_group() {
                Ok(value) => value,
                Err(error) => return Err(error),
            };
            let kind = match segment {
                Segment::Trunk => WeightGroupKind::StreamCollapse,
                Segment::Draft => WeightGroupKind::DraftCollapse,
            };
            plan.validate_group(&kind, group, tensors)
        }
        _ => Err(Error::Contract),
    }
}
