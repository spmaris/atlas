use atlas_core::{
    ModelPlan, QuantizedInputPolicy, ResidualStreams, ResidualStreamsError, StoredDType, TensorId,
    TensorRole, TensorSpec, WeightGroup, WeightGroupId, WeightGroupKind, WeightGroupMember,
};

fn ok<T, E: std::fmt::Debug>(result: Result<T, E>) -> T {
    match result {
        Ok(value) => value,
        Err(error) => panic!("unexpected error: {error:?}"),
    }
}

fn minimal_plan() -> ModelPlan {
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
    ok(ModelPlan::new(
        "minimal",
        vec![tensor],
        vec![group],
        Vec::new(),
    ))
}

#[test]
fn a_plan_declares_one_residual_stream_unless_told_otherwise() {
    assert_eq!(minimal_plan().residual_streams(), ResidualStreams::SINGLE);
    assert_eq!(minimal_plan().residual_streams().get(), 1);
}

#[test]
fn residual_streams_setter_round_trips_and_keeps_the_plan() {
    let policy = QuantizedInputPolicy::NoneF32;
    let plan = minimal_plan()
        .with_quantized_input_policy(policy)
        .with_residual_streams(ok(ResidualStreams::new(4)));
    assert_eq!(plan.residual_streams().get(), 4);
    assert_eq!(plan.quantized_input_policy(), policy);
    assert_eq!(plan.name(), "minimal");
    assert_eq!(plan.tensors().count(), 1);
}

#[test]
fn residual_streams_reject_zero() {
    assert_eq!(ResidualStreams::new(0), Err(ResidualStreamsError::Zero));
    assert_eq!(ok(ResidualStreams::new(1)), ResidualStreams::SINGLE);
}
