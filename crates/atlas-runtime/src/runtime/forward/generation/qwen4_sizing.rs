use atlas_core::{AttentionPlan, ModelPlan};

use super::{generation_kv_bytes, plan_is_qwen4_kind};
use crate::GenerationError;

/// Device bytes a generation of `rows` tokens reserves for sequence state:
/// the Qwen4 state or the DeepSeek KV caches, by plan kind.
pub fn generation_state_bytes(plan: &ModelPlan, rows: u64) -> Result<u64, GenerationError> {
    if plan_is_qwen4_kind(plan) {
        qwen4_state_bytes(plan, rows)
    } else {
        generation_kv_bytes(plan, rows)
    }
}

/// Rows the Qwen4 grouped-attention layers can attend over: the smallest
/// `max_context` among them, or `None` when the plan has no such layer.
pub(super) fn qwen4_context_limit(plan: &ModelPlan) -> Option<u64> {
    plan.operations()
        .iter()
        .filter_map(|operation| match operation.attention() {
            Some(AttentionPlan::Grouped(grouped)) => Some(grouped.max_context()),
            _ => None,
        })
        .min()
}

/// Device bytes of a Qwen4 sequence state for `rows` tokens: recurrent and
/// convolution states, grouped-attention keys and values, n-gram histories.
/// Scratch buffers come on top and are not counted here: they depend on the
/// plan's widths, not on `rows`, and measure about 1.2 MB on the real
/// checkpoint, far below the activation and device margins the CLI leaves.
pub(super) fn qwen4_state_bytes(plan: &ModelPlan, rows: u64) -> Result<u64, GenerationError> {
    let overflow = GenerationError::AccountingOverflow {
        quantity: "Qwen4 state bytes",
    };
    let mut total = 0_u64;
    for operation in plan.operations() {
        let bytes = if let Some(mix) = operation.token_mix() {
            mix.conv_history_elements()
                .checked_add(mix.state_elements())
                .and_then(|elements| elements.checked_mul(4))
        } else if let Some(AttentionPlan::Grouped(grouped)) = operation.attention() {
            let indexer = match grouped.indexer() {
                Some(indexer) => indexer
                    .state_elements(rows)
                    .and_then(|[a, b, c]| a.checked_add(b)?.checked_add(c)?.checked_mul(4)),
                None => Some(0),
            };
            rows.checked_mul(u64::from(grouped.kv_heads()))
                .and_then(|value| value.checked_mul(u64::from(grouped.head_dim())))
                .and_then(|value| value.checked_mul(8))
                .and_then(|value| value.checked_add(indexer?))
        } else if let Some(ngram) = operation.ngram_embedding() {
            ngram.conv_history_elements().checked_mul(4)
        } else {
            Some(0)
        };
        total = match bytes.and_then(|bytes| total.checked_add(bytes)) {
            Some(value) => value,
            None => return Err(overflow),
        };
    }
    Ok(total)
}
