#![recursion_limit = "512"]

mod common;

use atlas_core::{
    AttentionPlan, HyperConnectionSite, ModelPlan, Operation, OperationKind, StoredDType,
    WeightGroupKind,
};
use atlas_model_api::{ModelAdapter, ModelError};
use atlas_model_qwen4::{Qwen4Adapter, tensor_inventory};
use atlas_testkit::ok as require_ok;

use common::{checkpoint, mtp_tensors, tiny_config};

fn tiny_tensors() -> Vec<(String, &'static str, Vec<u64>)> {
    require_ok(tensor_inventory(&tiny_config()))
        .iter()
        .map(|entry| {
            let dtype = if entry.dtype() == StoredDType::I64 {
                "I64"
            } else {
                "BF16"
            };
            (entry.name().to_owned(), dtype, entry.shape().to_vec())
        })
        .collect()
}

fn build(tensors: &[(String, &'static str, Vec<u64>)]) -> Result<ModelPlan, ModelError> {
    let (_dir, index) = checkpoint(tensors);
    Qwen4Adapter.build_plan(&tiny_config(), &index)
}

fn tiny_plan() -> ModelPlan {
    require_ok(build(&tiny_tensors()))
}

fn tiny_draft_plan() -> ModelPlan {
    let mut tensors = tiny_tensors();
    tensors.extend(mtp_tensors(&tiny_config()));
    require_ok(build(&tensors))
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

#[test]
fn a_plan_without_an_mtp_head_has_no_draft_segment() {
    let plan = tiny_plan();
    assert!(!plan.has_draft());
    assert!(plan.draft_operations().is_empty());
    assert!(plan.draft_weight_groups().is_empty());
    assert_eq!(plan.trunk_len(), plan.operations().len());
    assert_eq!(plan.walk_operations().len(), 1 + 1 + 4 * 7 + 2);
}

#[test]
fn an_mtp_head_adds_a_draft_segment_after_the_unchanged_trunk() {
    let plain = tiny_plan();
    let plan = tiny_draft_plan();
    assert_eq!(kinds(&plan), kinds(&plain));
    assert!(plan.has_draft());
    assert_eq!(plan.walk_operations().len(), plan.trunk_len() + 10);
    let (attn, ffn) = (
        HyperConnectionSite::Attention,
        HyperConnectionSite::FeedForward,
    );
    let draft: Vec<_> = plan
        .draft_operations()
        .iter()
        .map(|op| op.kind().clone())
        .collect();
    assert_eq!(
        draft,
        vec![
            OperationKind::DraftInput,
            OperationKind::StreamMix {
                layer: 4,
                site: attn
            },
            OperationKind::Attention { layer: 4 },
            OperationKind::StreamCombine {
                layer: 4,
                site: attn
            },
            OperationKind::StreamMix {
                layer: 4,
                site: ffn
            },
            OperationKind::Routing { layer: 4 },
            OperationKind::SparseExperts { layer: 4 },
            OperationKind::StreamCombine {
                layer: 4,
                site: ffn
            },
            OperationKind::StreamCollapse,
            OperationKind::LanguageModelHead,
        ]
    );
}

#[test]
fn draft_weight_groups_are_the_mtp_groups_and_exclude_the_shared_head() {
    let plan = tiny_draft_plan();
    let mtp_groups: std::collections::BTreeSet<_> = plan
        .weight_groups()
        .filter(|group| {
            group.tensors().any(|id| {
                plan.tensor(id)
                    .is_some_and(|tensor| tensor.name().starts_with("mtp."))
            })
        })
        .map(|group| group.id())
        .collect();
    // input, 2 hc, attention, router, shared, 4 experts, collapse
    assert_eq!(mtp_groups.len(), 11);
    assert_eq!(plan.draft_weight_groups(), &mtp_groups);
    let head = plan
        .weight_groups()
        .find(|group| group.kind() == &WeightGroupKind::LanguageModelHead);
    let head = require_some(head).id();
    assert!(!plan.is_draft_group(head));
    assert!(mtp_groups.iter().all(|id| plan.is_draft_group(*id)));
    let draft_head = require_some(plan.draft_operations().last());
    assert!(draft_head.required_weight_groups().eq([head]));
}

#[test]
fn a_partial_mtp_head_is_refused_naming_the_first_missing_tensor() {
    let mut tensors = tiny_tensors();
    let mut mtp = mtp_tensors(&tiny_config());
    let removed = mtp.remove(5).0;
    tensors.extend(mtp);
    assert!(matches!(
        build(&tensors),
        Err(ModelError::IncompleteDraftHead { missing }) if missing == removed
    ));
}

#[test]
fn an_unknown_mtp_tensor_is_unexpected() {
    let mut tensors = tiny_tensors();
    tensors.extend(mtp_tensors(&tiny_config()));
    tensors.push(("mtp.surprise.weight".to_owned(), "BF16", vec![1]));
    assert!(matches!(
        build(&tensors),
        Err(ModelError::UnexpectedTensor { name }) if name == "mtp.surprise.weight"
    ));
}
