use atlas_core::{
    CarriedCollapsePlan, HyperConnectionPlan, HyperConnectionPlanError, HyperConnectionSite,
    ModelPlan, Operation, PlanError, PreMixTiming, ResidualStreams, StoredDType,
    StreamCollapsePlan, TensorId, TensorRole, TensorSpec, WeightGroup, WeightGroupId,
    WeightGroupKind, WeightGroupMember,
};
use atlas_testkit::ok;

const HIDDEN: u64 = 4;
const SITES: [HyperConnectionSite; 2] = [
    HyperConnectionSite::Attention,
    HyperConnectionSite::FeedForward,
];
const COLLAPSE: WeightGroupId = WeightGroupId::new(2);

fn streams(timing: PreMixTiming) -> HyperConnectionPlan {
    ok(HyperConnectionPlan::new(2, HIDDEN, 3, 1e-6, 1e-6, 1e-6)).with_pre_mix_timing(timing)
}

fn carried(streams: u32) -> Operation {
    Operation::with_carried_stream_collapse(ok(CarriedCollapsePlan::new(streams, HIDDEN)))
}

fn learned() -> Operation {
    let plan = ok(StreamCollapsePlan::new(2, HIDDEN, 1e-6, 1e-6));
    Operation::with_stream_collapse(COLLAPSE, plan)
}

/// The mix and combine of both sites of layer 0 with the given timings.
fn sublayers(mixes: [PreMixTiming; 2], combines: [PreMixTiming; 2]) -> Vec<Operation> {
    let mut operations = Vec::new();
    for (index, site) in SITES.into_iter().enumerate() {
        let group = WeightGroupId::new(index as u64);
        let (mix, combine) = (streams(mixes[index]), streams(combines[index]));
        operations.push(Operation::with_stream_mix(0, site, group, mix));
        operations.push(Operation::with_stream_combine(0, site, combine));
    }
    operations
}

fn build(operations: Vec<Operation>) -> Result<ModelPlan, PlanError> {
    let mut tensors = Vec::new();
    let mut group = |id: u64, kind, members: &[(TensorRole, &[u64])]| {
        let members = members
            .iter()
            .map(|(role, shape)| {
                let tensor = TensorId::new(tensors.len() as u64);
                tensors.push(TensorSpec::new(
                    tensor,
                    format!("t{}", tensors.len()),
                    shape.to_vec(),
                    StoredDType::F32,
                    None,
                ));
                WeightGroupMember::new(tensor, *role)
            })
            .collect();
        WeightGroup::new(WeightGroupId::new(id), kind, members)
    };
    let mut groups = Vec::new();
    for (id, site) in (0..).zip(SITES) {
        groups.push(group(
            id,
            WeightGroupKind::HyperConnection { layer: 0, site },
            &[
                (TensorRole::Weight, &[8, 8]),
                (TensorRole::Auxiliary, &[8]),
                (TensorRole::Auxiliary, &[3]),
                (TensorRole::Normalization, &[HIDDEN]),
            ],
        ));
    }
    groups.push(group(
        COLLAPSE.value(),
        WeightGroupKind::StreamCollapse,
        &[
            (TensorRole::Weight, &[2, 8]),
            (TensorRole::Auxiliary, &[2]),
            (TensorRole::Auxiliary, &[1]),
        ],
    ));
    ModelPlan::new("streams", tensors, groups, operations)
}

fn rejected(operations: Vec<Operation>) -> HyperConnectionPlanError {
    match build(operations) {
        Err(PlanError::HyperConnection { source, .. }) => source,
        Err(other) => panic!("expected a hyper-connection error, received {other:?}"),
        Ok(_) => panic!("the plan was accepted"),
    }
}

use PreMixTiming::{PreviousSublayer as Delayed, SameSublayer as Same};

#[test]
fn a_plan_mixes_within_the_sublayer_unless_declared_delayed() {
    let plan = ok(HyperConnectionPlan::new(2, HIDDEN, 3, 1e-6, 1e-6, 1e-6));
    assert_eq!(plan.pre_mix_timing(), Same);
}

#[test]
fn each_timing_has_its_own_collapse() {
    let mut delayed = sublayers([Delayed; 2], [Delayed; 2]);
    delayed.push(carried(2));
    let plan = ok(build(delayed)).with_residual_streams(ok(ResidualStreams::new(2)));
    ok(plan.validate_stream_topology());

    let mut same = sublayers([Same; 2], [Same; 2]);
    same.push(learned());
    ok(build(same));
}

#[test]
fn mixed_timings_are_refused() {
    use HyperConnectionPlanError::PreMixTiming;
    assert_eq!(
        rejected(sublayers([Delayed, Same], [Delayed, Same])),
        PreMixTiming
    );
    assert_eq!(rejected(sublayers([Delayed; 2], [Same; 2])), PreMixTiming);
    let mut lost_mix = sublayers([Delayed; 2], [Delayed; 2]);
    lost_mix.push(learned());
    assert_eq!(rejected(lost_mix), PreMixTiming);
    let mut nothing_carried = sublayers([Same; 2], [Same; 2]);
    nothing_carried.push(carried(2));
    assert_eq!(rejected(nothing_carried), PreMixTiming);
}

#[test]
fn a_carried_collapse_needs_a_mix_of_its_own_shape() {
    use HyperConnectionPlanError::{Contract, SingleStream, StreamTopology, ZeroDimension};
    assert_eq!(rejected(vec![carried(2)]), Contract);
    let mut other_streams = sublayers([Delayed; 2], [Delayed; 2]);
    other_streams.push(carried(3));
    assert_eq!(rejected(other_streams), Contract);
    assert_eq!(rejected(vec![carried(1)]), SingleStream);
    assert_eq!(CarriedCollapsePlan::new(0, HIDDEN), Err(ZeroDimension));

    let mut delayed = sublayers([Delayed; 2], [Delayed; 2]);
    delayed.push(carried(2));
    let plan = ok(build(delayed)).with_residual_streams(ok(ResidualStreams::new(4)));
    assert!(matches!(
        plan.validate_stream_topology(),
        Err(PlanError::HyperConnection {
            source: StreamTopology {
                plan: 2,
                declared: 4
            },
            ..
        })
    ));
}
