use atlas_core::*;

use crate::qwen4_support::{bf16, group, id};

// hidden 4, heads 4, kv 2, head_dim 4
fn tensors(query_rows: u64) -> Vec<TensorSpec> {
    vec![
        bf16(1, &[query_rows, 4]),
        bf16(2, &[8, 4]),
        bf16(3, &[8, 4]),
        bf16(4, &[4, 16]),
        bf16(5, &[4]),
        bf16(6, &[4]),
        bf16(7, &[6, 4]),
        bf16(8, &[3]),
    ]
}

fn attention_group(with_indexer: bool, drop_key_norm: bool) -> WeightGroup {
    let mut roles = vec![
        (TensorRole::AttentionGatedQueryWeight, 1),
        (TensorRole::AttentionKeyWeight, 2),
        (TensorRole::AttentionValueWeight, 3),
        (TensorRole::AttentionOutputWeight, 4),
        (TensorRole::AttentionQueryHeadNormalization, 5),
    ];
    if !drop_key_norm {
        roles.push((TensorRole::AttentionKeyHeadNormalization, 6));
    }
    if with_indexer {
        roles.push((TensorRole::IndexerQueryKeyWeight, 7));
        roles.push((TensorRole::IndexerQueryNormalization, 8));
        roles.push((TensorRole::IndexerKeyNormalization, 8));
    }
    group(0, WeightGroupKind::Attention { layer: 0 }, &roles)
}

fn grouped() -> GroupedAttentionPlan {
    match GroupedAttentionPlan::new(4, 4, 2, 4, 2, 1e-6, 1e7, 8) {
        Ok(value) => value,
        Err(error) => panic!("valid plan rejected: {error}"),
    }
}

fn build(tensors: Vec<TensorSpec>, group: WeightGroup) -> Result<ModelPlan, PlanError> {
    let operations = vec![Operation::with_attention(
        0,
        id(0),
        AttentionPlan::Grouped(grouped()),
    )];
    ModelPlan::new("gqa", tensors, vec![group], operations)
}

#[test]
fn valid_grouped_attention_builds_with_and_without_indexer_members() {
    assert!(build(tensors(32), attention_group(true, false)).is_ok());
    assert!(build(tensors(32), attention_group(false, false)).is_ok());
    let plan = grouped();
    assert_eq!(plan.heads_per_kv_head(), 2);
    assert_eq!(plan.max_context(), 8);
    assert!((plan.score_scale() - 0.5).abs() < 1e-7);
    assert!(AttentionPlan::Grouped(plan).requires_sequence_state());
}

#[test]
fn rejects_kv_heads_not_dividing_heads() {
    assert!(matches!(
        GroupedAttentionPlan::new(4, 4, 3, 4, 2, 1e-6, 1e7, 8),
        Err(AttentionPlanError::GroupedGeometry)
    ));
    assert!(matches!(
        GroupedAttentionPlan::new(4, 4, 0, 4, 2, 1e-6, 1e7, 8),
        Err(AttentionPlanError::GroupedGeometry)
    ));
}

#[test]
fn rejects_bad_rotary_dims() {
    for rotary in [0, 3, 6] {
        assert!(matches!(
            GroupedAttentionPlan::new(4, 4, 2, 4, rotary, 1e-6, 1e7, 8),
            Err(AttentionPlanError::GroupedRotary)
        ));
    }
}

#[test]
fn rejects_bad_numerics_and_zero_context() {
    assert!(matches!(
        GroupedAttentionPlan::new(4, 4, 2, 4, 2, 0.0, 1e7, 8),
        Err(AttentionPlanError::GroupedNumerical)
    ));
    assert!(matches!(
        GroupedAttentionPlan::new(4, 4, 2, 4, 2, 1e-6, 1.0, 8),
        Err(AttentionPlanError::GroupedNumerical)
    ));
    assert!(matches!(
        GroupedAttentionPlan::new(4, 4, 2, 4, 2, 1e-6, 1e7, 0),
        Err(AttentionPlanError::GroupedGeometry)
    ));
}

#[test]
fn rejects_wrong_query_shape_and_missing_member() {
    assert!(matches!(
        build(tensors(16), attention_group(false, false)),
        Err(PlanError::Attention {
            source: AttentionPlanError::GroupedTensorRole { .. },
            ..
        })
    ));
    assert!(matches!(
        build(tensors(32), attention_group(false, true)),
        Err(PlanError::Attention {
            source: AttentionPlanError::GroupedTensorRole {
                role: TensorRole::AttentionKeyHeadNormalization
            },
            ..
        })
    ));
}

#[test]
fn rejects_a_wrong_group_kind() {
    let wrong = group(
        0,
        WeightGroupKind::Attention { layer: 1 },
        &[(TensorRole::AttentionKeyWeight, 2)],
    );
    assert!(matches!(
        build(tensors(32), wrong),
        Err(PlanError::Attention { .. })
    ));
}
