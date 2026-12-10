use atlas_core::*;

use crate::qwen4_support::{bf16, group, i64, id};

// streams 2, hidden 4 (width 8), embed 6, ngram 3, heads 2, row 3, kernel 4
fn plan(tables: Vec<TensorId>) -> Result<NgramEmbeddingPlan, NgramPlanError> {
    NgramEmbeddingPlan::new(2, 4, 6, 3, 2, 3, 4, 1, 1e-6, 5, tables)
}

fn tensors(table_shape: &[u64]) -> Vec<TensorSpec> {
    vec![
        bf16(1, &[8, 1, 4]),
        bf16(2, &[8, 6]),
        bf16(3, &[4, 6]),
        bf16(4, &[8]),
        bf16(5, &[8]),
        bf16(6, &[8]),
        i64(7, &[3]),
        i64(8, &[2]),
        i64(9, &[2]),
        bf16(20, table_shape),
    ]
}

fn ngram_group(extra_table: bool) -> WeightGroup {
    let mut roles = vec![
        (TensorRole::NgramConvWeight, 1),
        (TensorRole::NgramKeyProjectionWeight, 2),
        (TensorRole::NgramValueProjectionWeight, 3),
        (TensorRole::NgramConvNormalization, 4),
        (TensorRole::NgramKeyNormalization, 5),
        (TensorRole::NgramQueryNormalization, 6),
        (TensorRole::NgramMultipliers, 7),
        (TensorRole::NgramHeadOffsets, 8),
        (TensorRole::NgramHeadVocabularySizes, 9),
    ];
    if extra_table {
        roles.push((TensorRole::NgramTable, 20));
    }
    group(0, WeightGroupKind::NgramEmbedding { layer: 1 }, &roles)
}

fn build(
    tensors: Vec<TensorSpec>,
    group: WeightGroup,
    tables: Vec<TensorId>,
) -> Result<ModelPlan, PlanError> {
    let ngram = match plan(tables) {
        Ok(value) => value,
        Err(error) => panic!("valid plan rejected: {error}"),
    };
    ModelPlan::new(
        "ngram",
        tensors,
        vec![group],
        vec![Operation::with_ngram_embedding(1, id(0), ngram)],
    )
}

#[test]
fn valid_ngram_embedding_builds_with_tables_outside_groups() {
    assert!(
        build(
            tensors(&[5, 3]),
            ngram_group(false),
            vec![TensorId::new(20)]
        )
        .is_ok()
    );
    let value = match plan(vec![TensorId::new(20)]) {
        Ok(value) => value,
        Err(error) => panic!("{error}"),
    };
    assert_eq!(value.dilation(), 3);
    assert_eq!(value.eos_token(), 1);
    assert_eq!(value.conv_history_elements(), 3 * 3 * 8);
}

#[test]
fn rejects_missing_unknown_misshaped_and_grouped_tables() {
    assert!(matches!(
        plan(Vec::new()),
        Err(NgramPlanError::MissingTable)
    ));
    let table = |result: Result<ModelPlan, PlanError>| {
        matches!(
            result,
            Err(PlanError::Ngram {
                source: NgramPlanError::TableTensor { .. },
                ..
            })
        )
    };

    assert!(table(build(
        tensors(&[5, 3]),
        ngram_group(false),
        vec![TensorId::new(99)]
    )));
    assert!(table(build(
        tensors(&[5, 4]),
        ngram_group(false),
        vec![TensorId::new(20)]
    )));
    assert!(matches!(
        build(tensors(&[5, 3]), ngram_group(true), vec![TensorId::new(20)]),
        Err(PlanError::Ngram { .. })
    ));
    assert!(table(build(
        tensors(&[5, 3]),
        ngram_group(false),
        vec![TensorId::new(20), TensorId::new(20)]
    )));
}

#[test]
fn rejects_invalid_geometry() {
    let make = |streams, embed, ngram, heads, row| {
        NgramEmbeddingPlan::new(
            streams,
            4,
            embed,
            ngram,
            heads,
            row,
            4,
            1,
            1e-6,
            5,
            vec![TensorId::new(20)],
        )
    };
    assert!(matches!(make(0, 6, 3, 2, 3), Err(NgramPlanError::Geometry)));
    assert!(matches!(make(2, 6, 1, 2, 3), Err(NgramPlanError::Geometry)));
    assert!(matches!(make(2, 7, 3, 2, 3), Err(NgramPlanError::Geometry)));
}

#[test]
fn rejects_wrong_group_shape() {
    let mut wrong = tensors(&[5, 3]);
    wrong[1] = bf16(2, &[8, 5]);
    assert!(matches!(
        build(wrong, ngram_group(false), vec![TensorId::new(20)]),
        Err(PlanError::Ngram {
            source: NgramPlanError::TensorRole {
                role: TensorRole::NgramKeyProjectionWeight
            },
            ..
        })
    ));
}
