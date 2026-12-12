use atlas_core::*;

use crate::qwen4_support::{bf16, group, id};

fn int8(tensor: u64, shape: &[u64], scale: u64, block: [u32; 2]) -> TensorSpec {
    TensorSpec::new(
        TensorId::new(tensor),
        format!("t{tensor}"),
        shape.to_vec(),
        StoredDType::I8,
        Some(QuantizationMetadata::new_block(
            block,
            Some(TensorId::new(scale)),
        )),
    )
}

fn scale(tensor: u64, shape: &[u64], dtype: StoredDType) -> TensorSpec {
    TensorSpec::new(
        TensorId::new(tensor),
        format!("t{tensor}"),
        shape.to_vec(),
        dtype,
        None,
    )
}

fn layout(tensors: Vec<TensorSpec>) -> Result<ModelPlan, PlanError> {
    ModelPlan::new("row", tensors, vec![], vec![])
}

#[test]
fn row_scale_layout_accepts_an_f32_scale_per_row() {
    let built = layout(vec![
        int8(1, &[3, 8], 2, [1, 8]),
        scale(2, &[3], StoredDType::F32),
    ]);
    assert!(built.is_ok());
}

#[test]
fn row_scale_layout_rejects_wrong_length_dtype_and_rank() {
    assert!(matches!(
        layout(vec![
            int8(1, &[3, 8], 2, [1, 8]),
            scale(2, &[4], StoredDType::F32)
        ]),
        Err(PlanError::QuantizationScaleShapeMismatch { .. })
    ));
    assert!(matches!(
        layout(vec![
            int8(1, &[3, 8], 2, [1, 8]),
            scale(2, &[3], StoredDType::Bf16)
        ]),
        Err(PlanError::InvalidRowScaleDType { .. })
    ));
    assert!(matches!(
        layout(vec![
            int8(1, &[3, 8], 2, [1, 8]),
            scale(2, &[3, 1], StoredDType::F32)
        ]),
        Err(PlanError::QuantizationScaleRankMismatch { .. })
    ));
}

#[test]
fn a_rank_one_scale_is_rejected_for_a_non_i8_tensor() {
    let weight = TensorSpec::new(
        TensorId::new(1),
        "t1",
        vec![3, 8],
        StoredDType::U8,
        Some(QuantizationMetadata::new_block(
            [1, 8],
            Some(TensorId::new(2)),
        )),
    );
    assert!(matches!(
        layout(vec![weight, scale(2, &[3], StoredDType::F32)]),
        Err(PlanError::QuantizationScaleRankMismatch { .. })
    ));
}

fn plan_with(
    tensors: Vec<TensorSpec>,
    roles: &[(TensorRole, u64)],
) -> Result<ModelPlan, PlanError> {
    let hc = LowRankHyperConnectionPlan::new(2, 4, 3, 1e-6, false).expect("valid plan");
    let operations = vec![Operation::with_low_rank_stream_collapse(id(0), hc)];
    let kind = WeightGroupKind::StreamCollapse;
    ModelPlan::new("row", tensors, vec![group(0, kind, roles)], operations)
        .map(|plan| plan.with_residual_streams(ResidualStreams::new(2).expect("streams")))
}

fn int8_down() -> Vec<TensorSpec> {
    vec![
        bf16(1, &[8]),
        int8(2, &[3, 8], 4, [1, 8]),
        bf16(3, &[8, 3]),
        scale(4, &[3], StoredDType::F32),
    ]
}

const ROLES: [(TensorRole, u64); 4] = [
    (TensorRole::HyperConnectionNormalization, 1),
    (TensorRole::HyperConnectionDownWeight, 2),
    (TensorRole::HyperConnectionUpWeight, 3),
    (TensorRole::RowScale, 4),
];

#[test]
fn group_accepts_an_int8_member_with_its_row_scale() {
    assert!(plan_with(int8_down(), &ROLES).is_ok());
}

#[test]
fn group_rejects_a_missing_scale_member() {
    assert!(matches!(
        plan_with(int8_down(), &ROLES[..3]),
        Err(PlanError::HyperConnection { .. })
    ));
}

#[test]
fn group_rejects_an_unreferenced_scale_member() {
    let mut tensors = vec![bf16(1, &[8]), bf16(2, &[3, 8]), bf16(3, &[8, 3])];
    tensors.push(scale(4, &[3], StoredDType::F32));
    assert!(matches!(
        plan_with(tensors, &ROLES),
        Err(PlanError::HyperConnection { .. })
    ));
}

#[test]
fn group_rejects_a_scale_shared_by_two_weights() {
    let tensors = vec![
        bf16(1, &[8]),
        int8(2, &[3, 8], 4, [1, 8]),
        int8(3, &[8, 3], 4, [1, 3]),
        scale(4, &[3], StoredDType::F32),
    ];
    assert!(plan_with(tensors, &ROLES).is_err());
}

#[test]
fn int8_is_rejected_for_a_role_that_is_not_a_dense_matrix() {
    let tensors = vec![
        TensorSpec::new(
            TensorId::new(1),
            "t1",
            vec![8],
            StoredDType::I8,
            Some(QuantizationMetadata::new_block(
                [1, 8],
                Some(TensorId::new(4)),
            )),
        ),
        bf16(2, &[3, 8]),
        bf16(3, &[8, 3]),
        scale(4, &[3], StoredDType::F32),
    ];
    assert!(plan_with(tensors, &ROLES).is_err());
}
