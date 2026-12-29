//! Attention layers that keep their keys and values in pinned host memory: the
//! one place that says which they are, and the bytes they take there. They are
//! the last ones of the trunk in plan order; the draft head's never is one.

use atlas_core::{AttentionPlan, GroupedAttentionPlan, ModelPlan, OperationKind};

use super::plan_is_qwen4_kind;
use crate::{GenerationError, HostAttentionError};

/// Where the keys and values of one attention layer are.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum RowsPlace {
    Device,
    HostMemory,
}

/// The trunk's grouped-attention layers in plan order: operation index, layer
/// number and plan.
fn attention_layers(
    plan: &ModelPlan,
) -> impl DoubleEndedIterator<Item = (usize, u32, GroupedAttentionPlan)> {
    plan.operations()
        .iter()
        .enumerate()
        .filter_map(|(index, operation)| match operation.attention() {
            Some(AttentionPlan::Grouped(grouped)) => match operation.kind() {
                OperationKind::Attention { layer } => Some((index, *layer, grouped)),
                _ => None,
            },
            _ => None,
        })
}

/// The place of the rows of operation `operation` when the last `layers`
/// attention layers keep theirs in host memory.
pub(crate) fn rows_place(plan: &ModelPlan, operation: usize, layers: u64) -> RowsPlace {
    let in_host = attention_layers(plan)
        .rev()
        .zip(0..layers)
        .any(|((index, _, _), _)| index == operation);
    match in_host {
        true => RowsPlace::HostMemory,
        false => RowsPlace::Device,
    }
}

/// The attention layers of a Qwen4 plan that could keep their rows in host
/// memory; 0 for any other plan.
#[must_use]
pub fn qwen4_attention_layer_count(plan: &ModelPlan) -> u64 {
    match plan_is_qwen4_kind(plan) {
        true => attention_layers(plan).count() as u64,
        false => 0,
    }
}

/// Refuses `layers` above 0 for a plan that is not Qwen4 or has fewer attention
/// layers.
pub(crate) fn check_host_layers(plan: &ModelPlan, layers: u64) -> Result<(), HostAttentionError> {
    if layers == 0 {
        return Ok(());
    }
    if !plan_is_qwen4_kind(plan) {
        return Err(HostAttentionError::NotQwen4);
    }
    let available = qwen4_attention_layer_count(plan);
    if layers > available {
        return Err(HostAttentionError::TooManyLayers {
            requested: layers,
            available,
        });
    }
    Ok(())
}

/// The layer numbers, rising in plan order, whose rows are in host memory when
/// `layers` of them are.
pub fn qwen4_host_attention_layers(
    plan: &ModelPlan,
    layers: u64,
) -> Result<Vec<u32>, GenerationError> {
    check_host_layers(plan, layers)?;
    Ok(attention_layers(plan)
        .filter(|(index, _, _)| rows_place(plan, *index, layers) == RowsPlace::HostMemory)
        .map(|(_, layer, _)| layer)
        .collect())
}

/// Pinned host bytes the keys and values of `rows` rows take when `layers`
/// attention layers keep them there; `generation_state_bytes` less exactly this
/// is what such a state takes on the device.
pub fn qwen4_host_rows_bytes(
    plan: &ModelPlan,
    rows: u64,
    layers: u64,
) -> Result<u64, GenerationError> {
    check_host_layers(plan, layers)?;
    let precision = plan.activation_precision();
    let mut total = 0_u64;
    for (index, _, grouped) in attention_layers(plan) {
        if rows_place(plan, index, layers) == RowsPlace::Device {
            continue;
        }
        total = grouped
            .cache_row_bytes(precision)
            .and_then(|row| row.checked_mul(2)?.checked_mul(rows))
            .and_then(|bytes| total.checked_add(bytes))
            .ok_or(GenerationError::AccountingOverflow {
                quantity: "Qwen4 host row bytes",
            })?;
    }
    Ok(total)
}
