use atlas_core::{
    DynamicBlockFp8Ue8m0Policy, ModelPlan, NumericsPolicyError, OutputRounding,
    QuantizedInputPolicy, StoredDType, TensorId, TensorRole, TensorSpec, WeightGroup,
    WeightGroupId, WeightGroupKind, WeightGroupMember,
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
fn a_plan_declares_unquantized_f32_inputs_unless_told_otherwise() {
    assert_eq!(
        minimal_plan().quantized_input_policy(),
        QuantizedInputPolicy::NoneF32
    );
}

#[test]
fn quantized_input_policy_setter_round_trips_and_keeps_the_plan() {
    let policy = ok(DynamicBlockFp8Ue8m0Policy::new(
        128,
        64,
        OutputRounding::Bf16,
    ));
    let declared = QuantizedInputPolicy::DynamicBlockFp8Ue8m0(policy);
    let plan = minimal_plan().with_quantized_input_policy(declared);
    assert_eq!(plan.quantized_input_policy(), declared);
    assert_eq!(plan.name(), "minimal");
    assert_eq!(plan.tensors().count(), 1);
    match plan.quantized_input_policy() {
        QuantizedInputPolicy::DynamicBlockFp8Ue8m0(value) => {
            assert_eq!(value.activation_block(), 128);
            assert_eq!(value.kv_non_rope_block(), 64);
            assert_eq!(value.output_rounding(), OutputRounding::Bf16);
        }
        QuantizedInputPolicy::NoneF32 => panic!("policy was lost"),
    }
}

#[test]
fn dynamic_block_policy_rejects_zero_blocks() {
    assert_eq!(
        DynamicBlockFp8Ue8m0Policy::new(0, 64, OutputRounding::None),
        Err(NumericsPolicyError::ZeroActivationBlock)
    );
    assert_eq!(
        DynamicBlockFp8Ue8m0Policy::new(128, 0, OutputRounding::Bf16),
        Err(NumericsPolicyError::ZeroKvNonRopeBlock)
    );
}
