use super::*;
use crate::*;
use atlas_checkpoint::{CheckpointIndex, CheckpointSource};
use atlas_core::*;
use {atlas_backend::*, atlas_backend_cpu::*};
mod fixtures {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/runtime/support/attention.rs"
    ));
}
use fixtures::*;
#[test]
fn selected_intermediates_match_independent_prefix_oracle() {
    let (_d, mut r) = fixture(80, ReferenceFaultPlan::new());
    let input = prepare(&mut r);
    let execution = context(1);
    let checked = ok(r.validate_attention(
        1,
        OperationInput::ActivationWithKvCache {
            execution,
            activation: input,
            kv_cache: KvCacheId::new(0),
        },
    ));
    let mut slots = [None; 8];
    let norm = ok(r.attention_intermediate(
        1,
        execution,
        &checked,
        Work::Normalize(input),
        &mut slots,
        0,
        &mut crate::observability::ExecutionMeasurements::default(),
    ));
    assert_eq!(read(&r, norm), bytes(&[1., 2., 3., 4.]));
    let q = ok(r.attention_intermediate(
        1,
        execution,
        &checked,
        Work::Project(norm, 1),
        &mut slots,
        1,
        &mut crate::observability::ExecutionMeasurements::default(),
    ));
    let k = ok(r.attention_intermediate(
        1,
        execution,
        &checked,
        Work::Project(norm, 2),
        &mut slots,
        2,
        &mut crate::observability::ExecutionMeasurements::default(),
    ));
    let v = ok(r.attention_intermediate(
        1,
        execution,
        &checked,
        Work::Project(norm, 3),
        &mut slots,
        3,
        &mut crate::observability::ExecutionMeasurements::default(),
    ));
    assert_eq!(read(&r, q), bytes(&[1., 2., 3., 4.]));
    assert_eq!(read(&r, k), bytes(&[1., 2., 3., 4.]));
    assert_eq!(read(&r, v), bytes(&[2., 4., 6., 8.]));
    ok(r.retire_attention(&mut slots, 0));
    let rq = ok(r.attention_intermediate(
        1,
        execution,
        &checked,
        Work::Rotate(q),
        &mut slots,
        4,
        &mut crate::observability::ExecutionMeasurements::default(),
    ));
    ok(r.retire_attention(&mut slots, 1));
    let rk = ok(r.attention_intermediate(
        1,
        execution,
        &checked,
        Work::Rotate(k),
        &mut slots,
        5,
        &mut crate::observability::ExecutionMeasurements::default(),
    ));
    ok(r.retire_attention(&mut slots, 2));
    for id in [rq, rk] {
        for (actual, expected) in read(&r, id)
            .as_chunks::<4>()
            .0
            .iter()
            .zip([-1.1426396, 1.9220755, -1.744977, 4.6856217])
        {
            assert!((f32::from_le_bytes(*actual) - expected).abs() < 1e-6);
        }
    }
    let context = ok(r.attention_intermediate(
        1,
        execution,
        &checked,
        Work::Attend(rq, rk, v),
        &mut slots,
        6,
        &mut crate::observability::ExecutionMeasurements::default(),
    ));
    assert_eq!(read(&r, context), bytes(&[2., 4., 6., 8.]));
    for i in [3, 4, 5] {
        ok(r.retire_attention(&mut slots, i));
    }
    let projection = ok(r.attention_intermediate(
        1,
        execution,
        &checked,
        Work::Project(context, 4),
        &mut slots,
        7,
        &mut crate::observability::ExecutionMeasurements::default(),
    ));
    assert_eq!(read(&r, projection), bytes(&[2., 4., 6., 8.]));
    ok(r.retire_attention(&mut slots, 6));
    let pending = ok(r.stage_attention(
        1,
        execution,
        &checked,
        Work::Residual(input, projection),
        &mut crate::observability::ExecutionMeasurements::default(),
    ));
    assert!(r.drain_attention(&mut slots, None).is_none());
    let output = ok(r.publish_attention(1, execution, pending));
    assert_eq!(read(&r, output), bytes(&[3., 5., 7., 9.]));
    assert_preserved(&r, input);
    assert_eq!(r.activation_store.resident_bytes(), 32);
}
#[test]
fn each_intermediate_and_final_commit_failure_cleans_up_without_publication() {
    for successful in 0..9 {
        let (_d, mut r) = fixture(80, ReferenceFaultPlan::new());
        let input = prepare(&mut r);
        r.activation_store.fail_commit_after_for_test(successful);
        assert!(run(&mut r, input).is_err(), "commit {successful}");
        assert_eq!(r.activation_store.resident_bytes(), 16);
        assert_eq!(r.activation_store.reserved_bytes(), 0);
        assert_preserved(&r, input);
        assert_eq!(r.device_store.resident_bytes(), 288);
    }
}
#[test]
fn primary_and_secondary_failures_remain_typed() {
    let (_d, mut r) = fixture(
        80,
        ReferenceFaultPlan::new()
            .fail_numerical_on_call(
                NumericalPrimitive::SingleTokenAttention,
                NumericalExecutionOperation::Execute,
                1,
            )
            .fail_release_on_call(5),
    );
    let input = prepare(&mut r);
    assert!(
        matches!(run(&mut r,input),Err(RuntimeError::AttentionCleanup{primary,secondary}) if matches!(*primary,RuntimeError::AttentionBackend{source:BackendError::ReferenceNumericalFault{primitive:NumericalPrimitive::SingleTokenAttention,..},..}) && matches!(*secondary,RuntimeError::ActivationRelease{source:BackendError::ReferenceMemoryFault{operation:DeviceMemoryOperation::Release,..},..}))
    );
    assert_eq!(r.activation_store.quarantined_bytes(), 16);
    assert_eq!(r.activation_store.resident_bytes(), 16);
    assert_eq!(r.activation_store.reserved_bytes(), 0);
}
#[test]
fn unsupported_architecture_is_not_executed_as_dense_attention() {
    let (_d, mut r) = fixture(80, ReferenceFaultPlan::new());
    let input = prepare(&mut r);
    r.plan = ok(ModelPlan::new(
        "unsupported",
        r.plan.tensors().cloned().collect(),
        r.plan.weight_groups().cloned().collect(),
        vec![
            Operation::new(OperationKind::Embedding, vec![WeightGroupId::new(0)]),
            Operation::with_attention(0, WeightGroupId::new(1), AttentionPlan::Unsupported),
        ],
    ));
    let before = ok(r.device_memory.probe().timeline()).len();
    assert!(matches!(
        run(&mut r, input),
        Err(RuntimeError::AttentionContract { operation: 1 })
    ));
    assert_eq!(ok(r.device_memory.probe().timeline()).len(), before);
}
