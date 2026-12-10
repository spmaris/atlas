use atlas_core::*;

use crate::qwen4_support::{bf16, group, id};

const SITE: HyperConnectionSite = HyperConnectionSite::Attention;

fn plan(inject: bool) -> LowRankHyperConnectionPlan {
    match LowRankHyperConnectionPlan::new(2, 4, 3, 1e-6, inject) {
        Ok(value) => value,
        Err(error) => panic!("valid plan rejected: {error}"),
    }
}

fn tensors(norm_width: u64, with_inject: bool) -> Vec<TensorSpec> {
    let mut list = vec![bf16(1, &[norm_width]), bf16(2, &[3, 8]), bf16(3, &[8, 3])];
    if with_inject {
        list.push(bf16(4, &[2, 8]));
    }
    list
}

fn mix_group(with_inject: bool) -> WeightGroup {
    let mut roles = vec![
        (TensorRole::HyperConnectionNormalization, 1),
        (TensorRole::HyperConnectionDownWeight, 2),
        (TensorRole::HyperConnectionUpWeight, 3),
    ];
    if with_inject {
        roles.push((TensorRole::HyperConnectionInjectWeight, 4));
    }
    group(
        0,
        WeightGroupKind::HyperConnection {
            layer: 0,
            site: SITE,
        },
        &roles,
    )
}

fn mix_plan(
    tensors: Vec<TensorSpec>,
    group: WeightGroup,
    streams: u32,
) -> Result<ModelPlan, PlanError> {
    let built = mix_plan_unchecked(tensors, group, streams);
    match built {
        Ok(plan) => match plan.validate_stream_topology() {
            Ok(()) => Ok(plan),
            Err(error) => Err(error),
        },
        Err(error) => Err(error),
    }
}

fn mix_plan_unchecked(
    tensors: Vec<TensorSpec>,
    group: WeightGroup,
    streams: u32,
) -> Result<ModelPlan, PlanError> {
    let operations = vec![
        Operation::with_low_rank_stream_mix(0, SITE, id(0), plan(true)),
        Operation::with_low_rank_stream_combine(0, SITE, plan(true)),
    ];
    ModelPlan::new("lr", tensors, vec![group], operations).map(|value| {
        match ResidualStreams::new(streams) {
            Ok(declared) => value.with_residual_streams(declared),
            Err(error) => panic!("{error}"),
        }
    })
}

#[test]
fn constructor_rejects_invalid_geometry() {
    assert!(matches!(
        LowRankHyperConnectionPlan::new(0, 4, 3, 1e-6, true),
        Err(HyperConnectionPlanError::ZeroDimension)
    ));
    assert!(matches!(
        LowRankHyperConnectionPlan::new(2, 4, 0, 1e-6, true),
        Err(HyperConnectionPlanError::ZeroDimension)
    ));
    assert!(LowRankHyperConnectionPlan::new(2, 4, 3, 0.0, true).is_err());
    assert!(LowRankHyperConnectionPlan::new(2, 4, 3, f32::NAN, true).is_err());
}

#[test]
fn valid_mix_and_combine_build_and_report_geometry() {
    let built = mix_plan(tensors(8, true), mix_group(true), 2);
    assert!(built.is_ok());
    let value = plan(true);
    assert_eq!((value.streams(), value.hidden(), value.rank()), (2, 4, 3));
    assert_eq!(value.stream_features(), 8);
    assert!(value.has_inject());
    assert!(!plan(false).has_inject());
}

#[test]
fn rejects_wrong_shape_missing_inject_and_extra_inject() {
    assert!(matches!(
        mix_plan(tensors(7, true), mix_group(true), 2),
        Err(PlanError::HyperConnection { .. })
    ));
    assert!(matches!(
        mix_plan(tensors(8, false), mix_group(false), 2),
        Err(PlanError::HyperConnection { .. })
    ));
}

#[test]
fn rejects_stream_count_disagreeing_with_declared_streams() {
    assert!(matches!(
        mix_plan(tensors(8, true), mix_group(true), 3),
        Err(PlanError::HyperConnection {
            source: HyperConnectionPlanError::StreamTopology { .. },
            ..
        })
    ));
}

#[test]
fn combine_requires_a_matching_prior_mix() {
    let operations = vec![Operation::with_low_rank_stream_combine(0, SITE, plan(true))];
    let result = ModelPlan::new("lr", tensors(8, true), vec![mix_group(true)], operations);
    assert!(matches!(result, Err(PlanError::HyperConnection { .. })));
}

#[test]
fn collapse_has_no_inject_member() {
    let collapse = |with_inject| {
        let mut roles = vec![
            (TensorRole::HyperConnectionNormalization, 1),
            (TensorRole::HyperConnectionDownWeight, 2),
            (TensorRole::HyperConnectionUpWeight, 3),
        ];
        if with_inject {
            roles.push((TensorRole::HyperConnectionInjectWeight, 4));
        }
        let operations = vec![Operation::with_low_rank_stream_collapse(id(0), plan(false))];
        ModelPlan::new(
            "lr",
            tensors(8, true),
            vec![group(0, WeightGroupKind::StreamCollapse, &roles)],
            operations,
        )
    };
    assert!(collapse(false).is_ok());
    assert!(matches!(
        collapse(true),
        Err(PlanError::HyperConnection { .. })
    ));
}
