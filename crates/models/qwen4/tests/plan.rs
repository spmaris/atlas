#![recursion_limit = "512"]

mod common;

use atlas_core::{
    AttentionPlan, HyperConnectionSite, ModelPlan, Operation, OperationKind, StoredDType,
};
use atlas_model_api::ModelAdapter;
use atlas_model_qwen4::{Qwen4Adapter, tensor_inventory};
use atlas_testkit::ok as require_ok;

use common::{checkpoint, tiny_config};

fn tiny_plan() -> ModelPlan {
    let config = tiny_config();
    let tensors: Vec<_> = require_ok(tensor_inventory(&config))
        .iter()
        .map(|entry| {
            let dtype = if entry.dtype() == StoredDType::I64 {
                "I64"
            } else {
                "BF16"
            };
            (entry.name().to_owned(), dtype, entry.shape().to_vec())
        })
        .collect();
    let (_dir, index) = checkpoint(&tensors);
    require_ok(Qwen4Adapter.build_plan(&config, &index))
}

fn kinds(plan: &ModelPlan) -> Vec<OperationKind> {
    plan.operations()
        .iter()
        .map(|op: &Operation| op.kind().clone())
        .collect()
}

#[test]
fn tiny_plan_builds_with_the_designed_operation_order() {
    let plan = tiny_plan();
    let kinds = kinds(&plan);
    assert_eq!(kinds.first(), Some(&OperationKind::Embedding));
    assert_eq!(kinds[kinds.len() - 2], OperationKind::StreamCollapse);
    assert_eq!(kinds[kinds.len() - 1], OperationKind::LanguageModelHead);
    assert!(!kinds.contains(&OperationKind::FinalNormalization));
    let layer_one: Vec<_> = kinds
        .iter()
        .filter(|kind| match kind {
            OperationKind::NgramEmbedding { layer }
            | OperationKind::TokenMix { layer }
            | OperationKind::Attention { layer }
            | OperationKind::Routing { layer }
            | OperationKind::SparseExperts { layer }
            | OperationKind::StreamMix { layer, .. }
            | OperationKind::StreamCombine { layer, .. } => *layer == 1,
            _ => false,
        })
        .cloned()
        .collect();
    let (attn, ffn) = (
        HyperConnectionSite::Attention,
        HyperConnectionSite::FeedForward,
    );
    assert_eq!(
        layer_one,
        vec![
            OperationKind::NgramEmbedding { layer: 1 },
            OperationKind::StreamMix {
                layer: 1,
                site: attn
            },
            OperationKind::TokenMix { layer: 1 },
            OperationKind::StreamCombine {
                layer: 1,
                site: attn
            },
            OperationKind::StreamMix {
                layer: 1,
                site: ffn
            },
            OperationKind::Routing { layer: 1 },
            OperationKind::SparseExperts { layer: 1 },
            OperationKind::StreamCombine {
                layer: 1,
                site: ffn
            },
        ]
    );
    // 1 embed + ngram + 4 layers * 7 + collapse + head
    assert_eq!(kinds.len(), 1 + 1 + 4 * 7 + 2);
}

#[test]
fn tiny_plan_attention_layer_is_grouped_with_the_indexer() {
    let plan = tiny_plan();
    let attention = plan
        .operations()
        .iter()
        .find(|op| op.kind() == &OperationKind::Attention { layer: 3 });
    match attention.and_then(Operation::attention) {
        Some(AttentionPlan::Grouped(grouped)) => {
            assert_eq!(grouped.max_context(), u64::from(u32::MAX));
            let ix = grouped
                .indexer()
                .map(|ix| (ix.heads, ix.head_dim, ix.ratio, ix.budget));
            assert_eq!(ix, Some((2, 8, 4, 8)));
            assert_eq!(grouped.heads(), 4);
            assert_eq!(grouped.kv_heads(), 2);
        }
        other => panic!("expected a grouped attention plan, got {other:?}"),
    }
    assert_eq!(
        plan.operations()
            .iter()
            .filter(|op| op.attention().is_some())
            .count(),
        1
    );
}

#[test]
fn tiny_plan_routes_every_layer_over_all_experts() {
    let plan = tiny_plan();
    for op in plan.operations() {
        if let OperationKind::SparseExperts { .. } = op.kind() {
            let routed = require_some(op.routed_weight_groups());
            assert_eq!(routed.candidates().len(), 4);
            assert_eq!(routed.max_active(), 2);
        }
    }
}

fn require_some<T>(value: Option<T>) -> T {
    match value {
        Some(value) => value,
        None => panic!("expected a value"),
    }
}
