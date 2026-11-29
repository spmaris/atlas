use atlas_core::{
    HyperConnectionEpsilon, HyperConnectionPlan, HyperConnectionPlanError, HyperConnectionSite,
    ModelPlan, Operation, OperationKind, PlanError, ResidualStreams, StoredDType,
    StreamCollapsePlan, TensorId, TensorRole, TensorSpec, WeightGroup, WeightGroupId,
    WeightGroupKind, WeightGroupMember,
};

fn ok<T, E: std::fmt::Debug>(result: Result<T, E>) -> T {
    match result {
        Ok(value) => value,
        Err(error) => panic!("unexpected error: {error:?}"),
    }
}

const STREAMS: u32 = 2;
const HIDDEN: u64 = 4;

fn hc_plan() -> HyperConnectionPlan {
    ok(HyperConnectionPlan::new(
        STREAMS, HIDDEN, 3, 1e-6, 1e-6, 1e-5,
    ))
}

fn collapse_plan() -> StreamCollapsePlan {
    ok(StreamCollapsePlan::new(STREAMS, HIDDEN, 1e-6, 1e-6))
}

struct Tensors(Vec<TensorSpec>);

impl Tensors {
    fn add(&mut self, id: u64, name: &str, shape: &[u64], dtype: StoredDType) -> TensorId {
        let tensor = TensorId::new(id);
        self.0
            .push(TensorSpec::new(tensor, name, shape.to_vec(), dtype, None));
        tensor
    }
}

const MIX: u64 = 8;

struct Overrides {
    fn_shape: Vec<u64>,
    fn_dtype: StoredDType,
    base_shape: Vec<u64>,
    scale_shape: Vec<u64>,
    norm_dtype: StoredDType,
    group_kind: WeightGroupKind,
    drop_norm: bool,
}

impl Default for Overrides {
    fn default() -> Self {
        Self {
            fn_shape: vec![MIX, u64::from(STREAMS) * HIDDEN],
            fn_dtype: StoredDType::F32,
            base_shape: vec![MIX],
            scale_shape: vec![3],
            norm_dtype: StoredDType::Bf16,
            group_kind: WeightGroupKind::HyperConnection {
                layer: 0,
                site: HyperConnectionSite::Attention,
            },
            drop_norm: false,
        }
    }
}

fn hc_group(overrides: Overrides) -> (Vec<TensorSpec>, WeightGroup) {
    let mut tensors = Tensors(Vec::new());
    let fn_id = tensors.add(1, "hc_attn_fn", &overrides.fn_shape, overrides.fn_dtype);
    let base_id = tensors.add(2, "hc_attn_base", &overrides.base_shape, StoredDType::F32);
    let scale_id = tensors.add(3, "hc_attn_scale", &overrides.scale_shape, StoredDType::F32);
    let norm_id = tensors.add(4, "attn_norm", &[HIDDEN], overrides.norm_dtype);
    let mut members = vec![
        WeightGroupMember::new(fn_id, TensorRole::Weight),
        WeightGroupMember::new(base_id, TensorRole::Auxiliary),
        WeightGroupMember::new(scale_id, TensorRole::Auxiliary),
    ];
    if !overrides.drop_norm {
        members.push(WeightGroupMember::new(norm_id, TensorRole::Normalization));
    }
    (
        tensors.0,
        WeightGroup::new(WeightGroupId::new(1), overrides.group_kind, members),
    )
}

fn build_mix(
    overrides: Overrides,
    plan: HyperConnectionPlan,
    with_combine: Option<HyperConnectionPlan>,
) -> Result<ModelPlan, PlanError> {
    let (tensors, group) = hc_group(overrides);
    let mut operations = vec![Operation::with_stream_mix(
        0,
        HyperConnectionSite::Attention,
        WeightGroupId::new(1),
        plan,
    )];
    if let Some(combine) = with_combine {
        operations.push(Operation::with_stream_combine(
            0,
            HyperConnectionSite::Attention,
            combine,
        ));
    }
    ModelPlan::new("hc", tensors, vec![group], operations)
}

fn assert_hc_error(
    result: Result<ModelPlan, PlanError>,
    operation: usize,
    expected: HyperConnectionPlanError,
) {
    match result {
        Err(PlanError::HyperConnection {
            operation: actual,
            source,
        }) => {
            assert_eq!(actual, operation);
            assert_eq!(source, expected);
        }
        other => panic!("expected {expected:?}, received {other:?}"),
    }
}

#[test]
fn hyper_connection_plan_validates_dimensions_iterations_and_each_epsilon() {
    let good = hc_plan();
    assert_eq!(good.streams(), 2);
    assert_eq!(good.hidden(), 4);
    assert_eq!(good.sinkhorn_iterations(), 3);
    assert_eq!(good.norm_eps(), 1e-6);
    assert_eq!(good.hc_eps(), 1e-6);
    assert_eq!(good.site_norm_eps(), 1e-5);
    assert_eq!(good.stream_features(), 8);
    assert_eq!(good.mix_features(), 8);
    assert_eq!(good.coefficient_features(), 8);
    assert_eq!(
        HyperConnectionPlan::new(0, 4, 3, 1e-6, 1e-6, 1e-5),
        Err(HyperConnectionPlanError::ZeroDimension)
    );
    assert_eq!(
        HyperConnectionPlan::new(2, 0, 3, 1e-6, 1e-6, 1e-5),
        Err(HyperConnectionPlanError::ZeroDimension)
    );
    assert_eq!(
        HyperConnectionPlan::new(2, 4, 0, 1e-6, 1e-6, 1e-5),
        Err(HyperConnectionPlanError::Iterations)
    );
    assert_eq!(
        HyperConnectionPlan::new(2, u64::MAX, 3, 1e-6, 1e-6, 1e-5),
        Err(HyperConnectionPlanError::Geometry)
    );
    assert_eq!(
        HyperConnectionPlan::new(2, u64::MAX / 4, 3, 1e-6, 1e-6, 1e-5),
        Err(HyperConnectionPlanError::Geometry)
    );
    for bad in [0.0_f32, -1e-6, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        assert_eq!(
            HyperConnectionPlan::new(2, 4, 3, bad, 1e-6, 1e-5),
            Err(HyperConnectionPlanError::Epsilon {
                field: HyperConnectionEpsilon::Norm
            })
        );
        assert_eq!(
            HyperConnectionPlan::new(2, 4, 3, 1e-6, bad, 1e-5),
            Err(HyperConnectionPlanError::Epsilon {
                field: HyperConnectionEpsilon::Hc
            })
        );
        assert_eq!(
            HyperConnectionPlan::new(2, 4, 3, 1e-6, 1e-6, bad),
            Err(HyperConnectionPlanError::Epsilon {
                field: HyperConnectionEpsilon::SiteNorm
            })
        );
    }
    let distinct = ok(HyperConnectionPlan::new(2, 4, 1, 1e-6, 2e-6, 3e-6));
    assert_eq!(distinct.norm_eps(), 1e-6);
    assert_eq!(distinct.hc_eps(), 2e-6);
    assert_eq!(distinct.site_norm_eps(), 3e-6);
}

#[test]
fn stream_collapse_plan_validates_dimensions_and_each_epsilon() {
    let good = collapse_plan();
    assert_eq!(good.streams(), 2);
    assert_eq!(good.hidden(), 4);
    assert_eq!(good.norm_eps(), 1e-6);
    assert_eq!(good.hc_eps(), 1e-6);
    assert_eq!(good.stream_features(), 8);
    assert_eq!(
        StreamCollapsePlan::new(0, 4, 1e-6, 1e-6),
        Err(HyperConnectionPlanError::ZeroDimension)
    );
    assert_eq!(
        StreamCollapsePlan::new(2, 0, 1e-6, 1e-6),
        Err(HyperConnectionPlanError::ZeroDimension)
    );
    assert_eq!(
        StreamCollapsePlan::new(2, u64::MAX, 1e-6, 1e-6),
        Err(HyperConnectionPlanError::Geometry)
    );
    for bad in [0.0_f32, -1.0, f32::NAN, f32::INFINITY] {
        assert_eq!(
            StreamCollapsePlan::new(2, 4, bad, 1e-6),
            Err(HyperConnectionPlanError::Epsilon {
                field: HyperConnectionEpsilon::Norm
            })
        );
        assert_eq!(
            StreamCollapsePlan::new(2, 4, 1e-6, bad),
            Err(HyperConnectionPlanError::Epsilon {
                field: HyperConnectionEpsilon::Hc
            })
        );
    }
}

#[test]
fn a_matching_stream_mix_and_combine_plan_is_accepted() {
    let plan = ok(build_mix(Overrides::default(), hc_plan(), Some(hc_plan())));
    assert_eq!(plan.operations().len(), 2);
    assert_eq!(
        plan.operations()[0].kind(),
        &OperationKind::StreamMix {
            layer: 0,
            site: HyperConnectionSite::Attention
        }
    );
    assert_eq!(plan.operations()[0].hyper_connection(), Some(hc_plan()));
    assert_eq!(plan.operations()[1].required_weight_groups().len(), 0);
    assert_eq!(plan.operations()[1].hyper_connection(), Some(hc_plan()));
}

#[test]
fn stream_mix_rejects_every_group_contract_violation() {
    let contract = HyperConnectionPlanError::Contract;
    let cases = [
        Overrides {
            fn_shape: vec![MIX, 7],
            ..Overrides::default()
        },
        Overrides {
            fn_shape: vec![MIX - 1, 8],
            ..Overrides::default()
        },
        Overrides {
            fn_dtype: StoredDType::Bf16,
            ..Overrides::default()
        },
        Overrides {
            base_shape: vec![MIX + 1],
            ..Overrides::default()
        },
        Overrides {
            scale_shape: vec![2],
            ..Overrides::default()
        },
        Overrides {
            norm_dtype: StoredDType::F16,
            ..Overrides::default()
        },
        Overrides {
            drop_norm: true,
            ..Overrides::default()
        },
        Overrides {
            group_kind: WeightGroupKind::HyperConnection {
                layer: 1,
                site: HyperConnectionSite::Attention,
            },
            ..Overrides::default()
        },
        Overrides {
            group_kind: WeightGroupKind::HyperConnection {
                layer: 0,
                site: HyperConnectionSite::FeedForward,
            },
            ..Overrides::default()
        },
        Overrides {
            group_kind: WeightGroupKind::Normalization,
            ..Overrides::default()
        },
    ];
    for (index, overrides) in cases.into_iter().enumerate() {
        let result = build_mix(overrides, hc_plan(), None);
        match result {
            Err(PlanError::HyperConnection {
                operation: 0,
                source,
            }) => assert_eq!(source, contract, "case {index}"),
            other => panic!("case {index}: {other:?}"),
        }
    }
    let wrong_hidden = ok(HyperConnectionPlan::new(2, 8, 3, 1e-6, 1e-6, 1e-5));
    assert_hc_error(
        build_mix(Overrides::default(), wrong_hidden, None),
        0,
        contract,
    );
}

#[test]
fn stream_mix_requires_at_least_two_streams() {
    let single = ok(HyperConnectionPlan::new(1, 4, 3, 1e-6, 1e-6, 1e-5));
    let mut tensors = Tensors(Vec::new());
    let fn_id = tensors.add(1, "hc_attn_fn", &[3, 4], StoredDType::F32);
    let base_id = tensors.add(2, "hc_attn_base", &[3], StoredDType::F32);
    let scale_id = tensors.add(3, "hc_attn_scale", &[3], StoredDType::F32);
    let norm_id = tensors.add(4, "attn_norm", &[4], StoredDType::F32);
    let group = WeightGroup::new(
        WeightGroupId::new(1),
        WeightGroupKind::HyperConnection {
            layer: 0,
            site: HyperConnectionSite::Attention,
        },
        vec![
            WeightGroupMember::new(fn_id, TensorRole::Weight),
            WeightGroupMember::new(base_id, TensorRole::Auxiliary),
            WeightGroupMember::new(scale_id, TensorRole::Auxiliary),
            WeightGroupMember::new(norm_id, TensorRole::Normalization),
        ],
    );
    assert_hc_error(
        ModelPlan::new(
            "hc",
            tensors.0,
            vec![group],
            vec![Operation::with_stream_mix(
                0,
                HyperConnectionSite::Attention,
                WeightGroupId::new(1),
                single,
            )],
        ),
        0,
        HyperConnectionPlanError::SingleStream,
    );
}

#[test]
fn stream_combine_must_match_a_stream_mix_of_the_same_site() {
    let other_hidden = ok(HyperConnectionPlan::new(2, 8, 3, 1e-6, 1e-6, 1e-5));
    assert_hc_error(
        build_mix(Overrides::default(), hc_plan(), Some(other_hidden)),
        1,
        HyperConnectionPlanError::Contract,
    );
    let other_streams = ok(HyperConnectionPlan::new(3, 4, 3, 1e-6, 1e-6, 1e-5));
    assert_hc_error(
        build_mix(Overrides::default(), hc_plan(), Some(other_streams)),
        1,
        HyperConnectionPlanError::Contract,
    );
    let (tensors, group) = hc_group(Overrides::default());
    assert_hc_error(
        ModelPlan::new(
            "hc",
            tensors,
            vec![group],
            vec![
                Operation::with_stream_mix(
                    0,
                    HyperConnectionSite::Attention,
                    WeightGroupId::new(1),
                    hc_plan(),
                ),
                Operation::with_stream_combine(0, HyperConnectionSite::FeedForward, hc_plan()),
            ],
        ),
        1,
        HyperConnectionPlanError::Contract,
    );
}

fn collapse_group(
    fn_shape: &[u64],
    base_shape: &[u64],
    scale_shape: &[u64],
    kind: WeightGroupKind,
    fn_dtype: StoredDType,
) -> (Vec<TensorSpec>, WeightGroup) {
    let mut tensors = Tensors(Vec::new());
    let fn_id = tensors.add(11, "hc_head_fn", fn_shape, fn_dtype);
    let base_id = tensors.add(12, "hc_head_base", base_shape, StoredDType::F32);
    let scale_id = tensors.add(13, "hc_head_scale", scale_shape, StoredDType::F32);
    (
        tensors.0,
        WeightGroup::new(
            WeightGroupId::new(2),
            kind,
            vec![
                WeightGroupMember::new(fn_id, TensorRole::Weight),
                WeightGroupMember::new(base_id, TensorRole::Auxiliary),
                WeightGroupMember::new(scale_id, TensorRole::Auxiliary),
            ],
        ),
    )
}

#[test]
fn stream_collapse_group_is_validated_against_its_plan() {
    let (tensors, group) = collapse_group(
        &[2, 8],
        &[2],
        &[1],
        WeightGroupKind::StreamCollapse,
        StoredDType::F32,
    );
    let plan = ok(ModelPlan::new(
        "collapse",
        tensors,
        vec![group],
        vec![Operation::with_stream_collapse(
            WeightGroupId::new(2),
            collapse_plan(),
        )],
    ));
    assert_eq!(
        plan.operations()[0].stream_collapse(),
        Some(collapse_plan())
    );
    assert_eq!(plan.operations()[0].kind(), &OperationKind::StreamCollapse);

    type BadCollapse<'a> = (
        &'a [u64],
        &'a [u64],
        &'a [u64],
        WeightGroupKind,
        StoredDType,
    );
    let bad_cases: [BadCollapse; 6] = [
        (
            &[2, 7],
            &[2],
            &[1],
            WeightGroupKind::StreamCollapse,
            StoredDType::F32,
        ),
        (
            &[3, 8],
            &[2],
            &[1],
            WeightGroupKind::StreamCollapse,
            StoredDType::F32,
        ),
        (
            &[2, 8],
            &[3],
            &[1],
            WeightGroupKind::StreamCollapse,
            StoredDType::F32,
        ),
        (
            &[2, 8],
            &[2],
            &[2],
            WeightGroupKind::StreamCollapse,
            StoredDType::F32,
        ),
        (
            &[2, 8],
            &[2],
            &[1],
            WeightGroupKind::Normalization,
            StoredDType::F32,
        ),
        (
            &[2, 8],
            &[2],
            &[1],
            WeightGroupKind::StreamCollapse,
            StoredDType::Bf16,
        ),
    ];
    for (index, (fn_shape, base, scale, kind, dtype)) in bad_cases.into_iter().enumerate() {
        let (tensors, group) = collapse_group(fn_shape, base, scale, kind, dtype);
        let result = ModelPlan::new(
            "collapse",
            tensors,
            vec![group],
            vec![Operation::with_stream_collapse(
                WeightGroupId::new(2),
                collapse_plan(),
            )],
        );
        match result {
            Err(PlanError::HyperConnection {
                operation: 0,
                source: HyperConnectionPlanError::Contract,
            }) => {}
            other => panic!("case {index}: {other:?}"),
        }
    }
}

#[test]
fn stream_topology_must_equal_the_declared_residual_streams() {
    let plan = ok(build_mix(Overrides::default(), hc_plan(), Some(hc_plan())));
    assert_eq!(
        plan.validate_stream_topology(),
        Err(PlanError::HyperConnection {
            operation: 0,
            source: HyperConnectionPlanError::StreamTopology {
                plan: 2,
                declared: 1
            }
        })
    );
    let plan = plan.with_residual_streams(ok(ResidualStreams::new(3)));
    assert_eq!(
        plan.validate_stream_topology(),
        Err(PlanError::HyperConnection {
            operation: 0,
            source: HyperConnectionPlanError::StreamTopology {
                plan: 2,
                declared: 3
            }
        })
    );
    let plan = plan.with_residual_streams(ok(ResidualStreams::new(2)));
    assert_eq!(plan.validate_stream_topology(), Ok(()));
}

#[test]
fn a_plan_without_hyper_connection_operations_has_a_valid_topology_for_any_stream_count() {
    let tensor = TensorSpec::new(
        TensorId::new(1),
        "embed.weight",
        vec![2, 2],
        StoredDType::F32,
        None,
    );
    let group = WeightGroup::new(
        WeightGroupId::new(1),
        WeightGroupKind::Embedding,
        vec![WeightGroupMember::new(TensorId::new(1), TensorRole::Weight)],
    );
    let plan = ok(ModelPlan::new(
        "plain",
        vec![tensor],
        vec![group],
        vec![Operation::new(
            OperationKind::Embedding,
            vec![WeightGroupId::new(1)],
        )],
    ));
    assert_eq!(plan.validate_stream_topology(), Ok(()));
    let plan = plan.with_residual_streams(ok(ResidualStreams::new(4)));
    assert_eq!(plan.validate_stream_topology(), Ok(()));
}
