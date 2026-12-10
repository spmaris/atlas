use atlas_core::*;

use crate::qwen4_support::{bf16, group, id};

// hidden 4, key heads 2, value heads 4, key dim 2, value dim 2, kernel 4
// qkv = 2*2*2 + 4*2 = 16
fn plan() -> TokenMixPlan {
    match TokenMixPlan::new(4, 2, 4, 2, 2, 4, 1e-6, 1e-6) {
        Ok(value) => value,
        Err(error) => panic!("valid plan rejected: {error}"),
    }
}

fn tensors(qkv_rows: u64) -> Vec<TensorSpec> {
    vec![
        bf16(1, &[4]),
        bf16(2, &[4]),
        bf16(3, &[qkv_rows, 1, 4]),
        bf16(4, &[4, 4]),
        bf16(5, &[4, 4]),
        bf16(6, &[qkv_rows, 4]),
        bf16(7, &[8, 4]),
        bf16(8, &[2]),
        bf16(9, &[4, 8]),
    ]
}

fn mixer(skip: Option<TensorRole>) -> WeightGroup {
    let roles: Vec<_> = [
        (TensorRole::LinearAttentionDecayLog, 1),
        (TensorRole::LinearAttentionDecayBias, 2),
        (TensorRole::LinearAttentionConvWeight, 3),
        (TensorRole::LinearAttentionDecayInputWeight, 4),
        (TensorRole::LinearAttentionBetaWeight, 5),
        (TensorRole::LinearAttentionQkvWeight, 6),
        (TensorRole::LinearAttentionGateWeight, 7),
        (TensorRole::LinearAttentionOutputNormalization, 8),
        (TensorRole::LinearAttentionOutputWeight, 9),
    ]
    .into_iter()
    .filter(|(role, _)| Some(*role) != skip)
    .collect();
    group(0, WeightGroupKind::TokenMixer { layer: 0 }, &roles)
}

fn build(tensors: Vec<TensorSpec>, group: WeightGroup) -> Result<ModelPlan, PlanError> {
    ModelPlan::new(
        "gdn",
        tensors,
        vec![group],
        vec![Operation::with_token_mix(0, id(0), plan())],
    )
}

#[test]
fn valid_token_mix_builds_and_reports_state_geometry() {
    assert!(build(tensors(16), mixer(None)).is_ok());
    let value = plan();
    assert_eq!(value.qkv_width(), 16);
    assert_eq!(value.conv_history_elements(), 16 * 3);
    assert_eq!(value.state_elements(), 4 * 2 * 2);
    assert!((value.query_scale() - 2f32.powf(-0.5)).abs() < 1e-6);
}

#[test]
fn rejects_invalid_geometry_and_epsilons() {
    assert!(matches!(
        TokenMixPlan::new(0, 2, 4, 2, 2, 4, 1e-6, 1e-6),
        Err(TokenMixPlanError::Geometry)
    ));
    assert!(matches!(
        TokenMixPlan::new(4, 3, 4, 2, 2, 4, 1e-6, 1e-6),
        Err(TokenMixPlanError::Geometry)
    ));
    assert!(matches!(
        TokenMixPlan::new(4, 2, 4, 2, 2, 0, 1e-6, 1e-6),
        Err(TokenMixPlanError::Geometry)
    ));
    assert!(matches!(
        TokenMixPlan::new(4, 2, 4, 2, 2, 4, 0.0, 1e-6),
        Err(TokenMixPlanError::Epsilon)
    ));
}

#[test]
fn rejects_wrong_shape_and_missing_role() {
    assert!(matches!(
        build(tensors(15), mixer(None)),
        Err(PlanError::TokenMix {
            source: TokenMixPlanError::TensorRole { .. },
            ..
        })
    ));
    assert!(matches!(
        build(
            tensors(16),
            mixer(Some(TensorRole::LinearAttentionDecayLog))
        ),
        Err(PlanError::TokenMix {
            source: TokenMixPlanError::TensorRole {
                role: TensorRole::LinearAttentionDecayLog
            },
            ..
        })
    ));
}

#[test]
fn rejects_a_group_of_the_wrong_kind() {
    let wrong = group(0, WeightGroupKind::TokenMixer { layer: 5 }, &[]);
    assert!(matches!(
        build(tensors(16), wrong),
        Err(PlanError::TokenMix {
            source: TokenMixPlanError::WeightGroup,
            ..
        })
    ));
}
