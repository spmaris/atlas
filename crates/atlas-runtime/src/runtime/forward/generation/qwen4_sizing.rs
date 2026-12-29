use atlas_backend::{
    FAST_LARGE_ROUTED_ROWS, MAX_FAST_LARGE_ROUTED_ROWS, large_routed_scratch_bytes,
};
use atlas_core::{AttentionPlan, ModelPlan, Operation, OperationKind, TensorRole};

use super::{generation_kv_bytes, plan_is_qwen4_kind};
use crate::{GenerationError, runtime::qwen4::NGRAM_CHUNK_ROWS};

/// Device bytes a generation of `rows` tokens reserves for sequence state:
/// the Qwen4 state or the DeepSeek KV caches, by plan kind.
pub fn generation_state_bytes(plan: &ModelPlan, rows: u64) -> Result<u64, GenerationError> {
    if plan_is_qwen4_kind(plan) {
        qwen4_state_bytes(plan, rows)
    } else {
        generation_kv_bytes(plan, rows)
    }
}

/// Extra device bytes sequence reuse holds on top of the state: the mark's
/// copies of the fixed-size pieces. Zero for plans without reuse support.
pub fn sequence_reuse_bytes(plan: &ModelPlan) -> Result<u64, GenerationError> {
    sequence_reuse_bytes_over(plan, false)
}

/// Extra device bytes a drafting Qwen4 generation of `rows` tokens with up
/// to `depth` drafted rows per walk holds on top of `generation_state_bytes`
/// and `sequence_reuse_bytes`: the draft head's layer, its mark copies and
/// the `depth` copies that undo drafted rows.
pub fn qwen4_draft_bytes(plan: &ModelPlan, rows: u64, depth: u32) -> Result<u64, GenerationError> {
    let overflow = || GenerationError::AccountingOverflow {
        quantity: "Qwen4 draft bytes",
    };
    let state = qwen4_state_bytes_with(plan, rows, PROMPT_CHUNK_ROWS, true)?
        .checked_sub(qwen4_state_bytes(plan, rows)?)
        .ok_or_else(overflow)?;
    let mark = sequence_reuse_bytes_over(plan, true)?
        .checked_sub(sequence_reuse_bytes(plan)?)
        .ok_or_else(overflow)?;
    let slots = sequence_reuse_bytes(plan)?
        .checked_mul(u64::from(depth.max(1)))
        .ok_or_else(overflow)?;
    state
        .checked_add(mark)
        .and_then(|bytes| bytes.checked_add(slots))
        .ok_or_else(overflow)
}

/// The operations a sequence state covers: the trunk, and the draft head too
/// with `draft`.
fn covered(plan: &ModelPlan, draft: bool) -> &[Operation] {
    match draft {
        true => plan.walk_operations(),
        false => plan.operations(),
    }
}

/// `sequence_reuse_bytes` for a state with the draft head when `draft`.
pub(super) fn sequence_reuse_bytes_over(
    plan: &ModelPlan,
    draft: bool,
) -> Result<u64, GenerationError> {
    if !plan_is_qwen4_kind(plan) {
        return Ok(0);
    }
    let precision = plan.activation_precision();
    let mut total = 0_u64;
    for operation in covered(plan, draft) {
        let bytes = if let Some(mix) = operation.token_mix() {
            mix.conv_history_elements()
                .checked_add(mix.state_elements())
                .and_then(|elements| elements.checked_mul(4))
        } else if let Some(AttentionPlan::Grouped(grouped)) = operation.attention() {
            match grouped.indexer() {
                Some(indexer) => indexer.state_bytes(1, precision).map(|[tail, _, _]| tail),
                None => Some(0),
            }
        } else if let Some(ngram) = operation.ngram_embedding() {
            ngram.conv_history_elements().checked_mul(4)
        } else {
            Some(0)
        };
        total = match bytes.and_then(|bytes| total.checked_add(bytes)) {
            Some(value) => value,
            None => {
                return Err(GenerationError::AccountingOverflow {
                    quantity: "Qwen4 mark bytes",
                });
            }
        };
    }
    Ok(total)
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

/// Prompt rows walked through the plan together unless the runtime is told otherwise.
pub const PROMPT_CHUNK_ROWS: u64 = 512;

/// Prompt rows worth walking together in `LinearArithmetic::Fast` with every
/// expert resident, where the memory for them is there. The attention over
/// selected blocks takes a chunk together only from the fourth position on, so
/// a chunk must not reach from the first ones past the indexer's budget (2048).
pub const LARGE_PROMPT_CHUNK_ROWS: u64 = MAX_FAST_LARGE_ROUTED_ROWS as u64;

/// Device bytes `streams` Qwen4 sequences of `rows` rows hold together with
/// prompt chunks of `chunk` rows: each its own state, and one pool for the rows
/// of a decode step or a prompt chunk.
pub fn qwen4_streams_bytes_with(
    plan: &ModelPlan,
    streams: u64,
    rows: u64,
    chunk: u64,
) -> Result<u64, GenerationError> {
    qwen4_streams_bytes_over(plan, streams, rows, chunk, false)
}

/// `qwen4_streams_bytes_with` for states with the draft head when `draft`.
pub(super) fn qwen4_streams_bytes_over(
    plan: &ModelPlan,
    streams: u64,
    rows: u64,
    chunk: u64,
    draft: bool,
) -> Result<u64, GenerationError> {
    let state = qwen4_state_bytes_with(plan, rows, 1, draft)?;
    let pooled = qwen4_state_bytes_with(plan, rows, streams.max(chunk), draft)?;
    // A decode step joins every stream's logits and n-gram rows. A lone stream's
    // step joins nothing, and `pooled` has the n-gram rows of a prompt slice.
    let slice = NGRAM_CHUNK_ROWS as u64;
    let joined = match streams {
        0 | 1 => Some(0),
        _ => vocabulary(plan).checked_mul(4).and_then(|logits| {
            let ngram = ngram_row_bytes(plan).checked_mul(streams.saturating_sub(slice))?;
            logits.checked_mul(streams)?.checked_add(ngram)
        }),
    };
    pooled
        .checked_sub(state)
        .and_then(|pool| state.checked_mul(streams)?.checked_add(pool))
        .and_then(|bytes| bytes.checked_add(joined?))
        .ok_or(GenerationError::AccountingOverflow {
            quantity: "Qwen4 stream bytes",
        })
}

/// Bytes of one token's n-gram rows as they are joined for the device.
fn ngram_row_bytes(plan: &ModelPlan) -> u64 {
    let rows = covered(plan, true).iter().filter_map(|operation| {
        let ngram = operation.ngram_embedding()?;
        ngram.stream_features().checked_mul(4)
    });
    rows.max().unwrap_or(0)
}

/// Logits of one row of the language-model head.
fn vocabulary(plan: &ModelPlan) -> u64 {
    plan.operations()
        .iter()
        .filter(|operation| operation.kind() == &OperationKind::LanguageModelHead)
        .filter_map(|operation| operation.required_weight_groups().next())
        .filter_map(|group| plan.weight_group(group))
        .filter_map(|group| group.members().find(|m| m.role() == TensorRole::Weight))
        .filter_map(|member| plan.tensor(member.tensor())?.shape().first().copied())
        .max()
        .unwrap_or(0)
}

/// `qwen4_streams_bytes_with` at the default prompt chunk.
pub fn qwen4_streams_bytes(
    plan: &ModelPlan,
    streams: u64,
    rows: u64,
) -> Result<u64, GenerationError> {
    qwen4_streams_bytes_with(plan, streams, rows, PROMPT_CHUNK_ROWS)
}

/// Device bytes of a Qwen4 sequence state for `rows` tokens with the default
/// prompt chunk; see `qwen4_state_bytes_with`.
pub(super) fn qwen4_state_bytes(plan: &ModelPlan, rows: u64) -> Result<u64, GenerationError> {
    qwen4_state_bytes_with(plan, rows, PROMPT_CHUNK_ROWS, false)
}

/// Device bytes of a Qwen4 sequence state for `rows` tokens: recurrent and
/// convolution states, grouped-attention keys and values, n-gram histories,
/// and the buffers the extra rows of a prompt chunk of `chunk` rows hold (the
/// bundle, the hidden-wide activations, the widest mixer's projections, and the
/// joined router logits, chosen experts, block selection and n-gram rows).
/// One row's scratch comes on top and is not counted: it depends on the
/// plan's widths, not on `rows`, and stays far below the activation and
/// device margins the CLI leaves. With `draft` the draft head's layer counts.
pub(super) fn qwen4_state_bytes_with(
    plan: &ModelPlan,
    rows: u64,
    chunk: u64,
    draft: bool,
) -> Result<u64, GenerationError> {
    let overflow = || GenerationError::AccountingOverflow {
        quantity: "Qwen4 state bytes",
    };
    let mixer = plan
        .operations()
        .iter()
        .filter_map(
            |operation| match (operation.token_mix(), operation.attention()) {
                (Some(mix), _) => {
                    Some(mix.qkv_width() + 2 * mix.value_width() + 2 * u64::from(mix.value_heads()))
                }
                (None, Some(AttentionPlan::Grouped(attention))) => {
                    let head = u64::from(attention.head_dim());
                    Some(
                        head * (3 * u64::from(attention.heads())
                            + 2 * u64::from(attention.kv_heads())),
                    )
                }
                _ => None,
            },
        )
        .max()
        .unwrap_or(0);
    // A chunk past the indexer budget also holds, per row, the whole indexer
    // projection, the group scores and the group list.
    let selection = plan
        .operations()
        .iter()
        .filter_map(|operation| match operation.attention() {
            Some(AttentionPlan::Grouped(attention)) => attention.indexer(),
            _ => None,
        })
        .filter(|indexer| indexer.groups(rows) > u64::from(indexer.group_budget()))
        .map(|indexer| {
            (u64::from(indexer.heads) + 1) * u64::from(indexer.head_dim)
                + indexer.groups(rows)
                + u64::from(indexer.group_budget())
        })
        .max()
        .unwrap_or(0);
    // The router logits and the chosen experts of every row, side by side.
    let routing = covered(plan, true)
        .iter()
        .filter_map(|operation| operation.routed_weight_groups())
        .map(|routed| routed.candidates().len() as u64 + 2 * routed.max_active() as u64)
        .max()
        .unwrap_or(0);
    let extra = chunk.min(rows).saturating_sub(1);
    let ngram = extra
        .min(NGRAM_CHUNK_ROWS as u64 - 1)
        .checked_mul(ngram_row_bytes(plan))
        .ok_or_else(overflow)?;
    let mut total = match plan
        .operations()
        .iter()
        .find_map(|operation| operation.low_rank_hyper_connection())
    {
        Some(mix) => mix
            .stream_features()
            .checked_mul(3)
            .and_then(|features| mix.hidden().checked_mul(8)?.checked_add(features))
            .and_then(|elements| elements.checked_add(mixer))
            .and_then(|elements| elements.checked_add(selection))
            .and_then(|elements| elements.checked_add(routing))
            .and_then(|elements| elements.checked_mul(4))
            .and_then(|row| row.checked_mul(extra))
            .ok_or_else(overflow)?,
        None => 0,
    };
    total = total
        .checked_add(large_experts_bytes(plan, chunk)?)
        .and_then(|bytes| bytes.checked_add(ngram))
        .ok_or_else(overflow)?;
    let precision = plan.activation_precision();
    for operation in covered(plan, draft) {
        let bytes = if let Some(mix) = operation.token_mix() {
            mix.conv_history_elements()
                .checked_add(mix.state_elements())
                .and_then(|elements| elements.checked_mul(4))
        } else if let Some(AttentionPlan::Grouped(grouped)) = operation.attention() {
            let indexer = match grouped.indexer() {
                Some(indexer) => indexer
                    .state_bytes(rows, precision)
                    .and_then(|[a, b, c]| a.checked_add(b)?.checked_add(c)),
                None => Some(0),
            };
            // Keys and values.
            grouped
                .cache_row_bytes(precision)
                .and_then(|row| row.checked_mul(2)?.checked_mul(rows))
                .and_then(|value| value.checked_add(indexer?))
        } else if let Some(ngram) = operation.ngram_embedding() {
            ngram.conv_history_elements().checked_mul(4)
        } else {
            Some(0)
        };
        total = match bytes.and_then(|bytes| total.checked_add(bytes)) {
            Some(value) => value,
            None => return Err(overflow()),
        };
    }
    Ok(total)
}

/// Device bytes of the grouped routed experts' scratch, which the pool keeps
/// once prompt chunks of `chunk` rows are large enough to use it in either
/// arithmetic.
fn large_experts_bytes(plan: &ModelPlan, chunk: u64) -> Result<u64, GenerationError> {
    let hidden = plan
        .operations()
        .iter()
        .find_map(|operation| operation.low_rank_hyper_connection())
        .map(|mix| mix.hidden());
    let top_k = plan
        .operations()
        .iter()
        .filter_map(|operation| operation.routed_weight_groups())
        .map(|routed| routed.max_active())
        .max();
    match (hidden, top_k) {
        (Some(hidden), Some(top_k)) if chunk >= FAST_LARGE_ROUTED_ROWS as u64 => {
            let rows = usize::try_from(chunk).unwrap_or(usize::MAX);
            large_routed_scratch_bytes(top_k, hidden, rows.min(MAX_FAST_LARGE_ROUTED_ROWS)).ok_or(
                GenerationError::AccountingOverflow {
                    quantity: "Qwen4 expert scratch bytes",
                },
            )
        }
        _ => Ok(0),
    }
}
