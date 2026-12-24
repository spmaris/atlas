//! Forms a plan can declare but no execution path computes yet. Every one of
//! them has a close relative that is executed, so it must be refused by name
//! before its weights are staged, never run as that relative.

use std::collections::BTreeSet;

use atlas_backend::DeviceMemoryBackend;
use atlas_core::{
    AttentionCompression, AttentionPlan, Fp8BlockEdge, ModelPlan, Operation, PreMixTiming,
    StoredDType,
};

use super::Runtime;
use crate::RuntimeError;

/// Global indices of the operations of `plan` no execution path computes.
pub(super) fn unsupported_operations(plan: &ModelPlan) -> BTreeSet<usize> {
    plan.walk_operations()
        .iter()
        .enumerate()
        .filter(|(_, operation)| has_unsupported_form(plan, operation))
        .map(|(index, _)| index)
        .collect()
}

fn has_unsupported_form(plan: &ModelPlan, operation: &Operation) -> bool {
    let attention = match operation.attention() {
        Some(AttentionPlan::LatentSink(latent)) => {
            matches!(latent.compression(), AttentionCompression::Shared { .. })
                || !latent.normalizes_query_heads()
        }
        _ => false,
    };
    attention
        || operation
            .hyper_connection()
            .is_some_and(|streams| streams.pre_mix_timing() == PreMixTiming::PreviousSublayer)
        || operation.carried_stream_collapse().is_some()
        || operation.engram().is_some()
        || operation
            .required_weight_groups()
            .filter_map(|group| plan.weight_group(group))
            .flat_map(|group| group.tensors())
            .filter_map(|tensor| plan.tensor(tensor))
            .any(|tensor| {
                let executed = Fp8BlockEdge::Edge128.get();
                tensor.stored_dtype() == StoredDType::F8E4M3
                    && tensor.quantization().is_some_and(|quantization| {
                        quantization.block_size() != [executed, executed]
                    })
            })
}

impl<B: DeviceMemoryBackend> Runtime<B> {
    pub(super) fn refuse_unsupported_operation(
        &self,
        operation: usize,
    ) -> Result<(), RuntimeError> {
        match self.plan.walk_operations().get(operation) {
            Some(planned) if self.unsupported.contains(&operation) => {
                Err(RuntimeError::UnsupportedOperation {
                    operation,
                    kind: planned.kind().clone(),
                })
            }
            _ => Ok(()),
        }
    }

    /// Refuses a plan with any unsupported operation, naming the first.
    pub(super) fn refuse_unsupported_plan(&self) -> Result<(), RuntimeError> {
        match self.unsupported.first() {
            Some(first) => self.refuse_unsupported_operation(*first),
            None => Ok(()),
        }
    }
}
