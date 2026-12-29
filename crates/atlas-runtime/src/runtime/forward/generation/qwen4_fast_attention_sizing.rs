use atlas_backend::{FAST_ATTENTION_GROUP_ROWS, fast_attention_scratch_bytes};
use atlas_core::{AttentionPlan, ModelPlan};

use crate::GenerationError;

/// Device bytes the backend's fast attention keeps beside the stores for
/// sequences of up to `rows` rows: a backend has one scratch, whatever the
/// number of streams, and it is as large as the largest grouped attention of
/// the plan, the draft head's included, makes it. 0 for a plan without grouped
/// attention. Only `LinearArithmetic::Fast` uses it.
pub fn qwen4_fast_attention_bytes(plan: &ModelPlan, rows: u64) -> Result<u64, GenerationError> {
    let mut largest = 0_u64;
    for operation in plan.walk_operations() {
        let Some(AttentionPlan::Grouped(grouped)) = operation.attention() else {
            continue;
        };
        // Attention over every position asks with this ratio whatever the indexer's is.
        let bytes = fast_attention_scratch_bytes(
            rows,
            u64::from(grouped.heads()),
            u64::from(grouped.kv_heads()),
            u64::from(grouped.head_dim()),
            FAST_ATTENTION_GROUP_ROWS,
        );
        let Some(bytes) = bytes else {
            return Err(GenerationError::AccountingOverflow {
                quantity: "Qwen4 fast attention scratch bytes",
            });
        };
        largest = largest.max(bytes);
    }
    Ok(largest)
}
