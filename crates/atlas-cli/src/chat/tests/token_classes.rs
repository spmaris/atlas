use atlas_backend_cpu::ReferenceDeviceMemory;
use atlas_core::{EngramPlan, ExecutionTraceId, ModelPlan, Operation, OperationKind, TokenId};
use atlas_runtime::{
    ActivationStoreCapacity, DeviceStoreCapacity, GenerationRequest, HostStoreCapacity,
    KvCacheStoreCapacity, Runtime, RuntimeDeviceCapacity,
};
use atlas_testkit::{
    engram_fixture::{EngramTiny, engram_tiny},
    ok,
};

use super::support::tokenizer;
use crate::{chat::token_classes::with_token_classes, error::CliError};

/// `operation` hashed over `classes` token classes, which a tokenizer with all
/// 256 bytes needs more of than the fixture has.
fn over_classes(operation: &Operation, classes: u32) -> Operation {
    let (Some(plan), OperationKind::NgramEmbedding { layer }) =
        (operation.engram(), operation.kind())
    else {
        return operation.clone();
    };
    let Some(group) = operation.required_weight_groups().next() else {
        panic!("the Engram operation has no weights");
    };
    let plan = ok(EngramPlan::new(
        plan.streams(),
        plan.hidden_size(),
        plan.ngram_size(),
        plan.heads(),
        plan.row_width(),
        plan.buckets().to_vec(),
        vec![1_000_003, 2_000_003, 3_000_017, 4_000_037],
        classes,
        plan.pad_token(),
        plan.epsilon(),
        plan.table(),
        plan.table_scale(),
    ));
    Operation::with_engram(*layer, group, plan)
}

/// `classes` is that of the plan's Engram layers; without it there are none.
fn runtime(tiny: &EngramTiny, classes: Option<u32>) -> Runtime<ReferenceDeviceMemory> {
    let index = tiny.index();
    let plan = match classes {
        Some(classes) => {
            let plan = tiny.plan(&index);
            let operations = plan.operations().iter();
            ok(ModelPlan::new(
                plan.name(),
                plan.tensors().cloned().collect(),
                plan.weight_groups().cloned().collect(),
                operations.map(|one| over_classes(one, classes)).collect(),
            ))
            .with_residual_streams(plan.residual_streams())
        }
        None => tiny.base.plan(&index),
    };
    let capacity = ok(RuntimeDeviceCapacity::new(
        DeviceStoreCapacity::new(1 << 26),
        ActivationStoreCapacity::new(1 << 20),
    ));
    ok(Runtime::new(
        plan,
        index,
        HostStoreCapacity::new(1 << 26),
        ok(capacity.with_kv_caches(KvCacheStoreCapacity::new(1 << 20))),
        ReferenceDeviceMemory::with_reported_capacity(1 << 28),
    ))
}

fn digests(runtime: Runtime<ReferenceDeviceMemory>) -> Vec<Option<u64>> {
    let mut runtime = runtime;
    let prompt = [5, 9, 8, 12, 15, 1].map(TokenId::new).to_vec();
    let request = GenerationRequest::from_prompt(ExecutionTraceId::new(1), prompt, 2);
    let outcome = ok(runtime.generate(request.with_logits_digests(true)));
    (outcome.steps().iter())
        .map(|step| step.logits_digest())
        .collect()
}

#[test]
fn an_engram_plan_runs_with_the_classes_of_the_tokenizer() {
    let tiny = engram_tiny(7);
    let vocabulary = ok(tokenizer().compressed_vocabulary());
    let count = vocabulary.class_count();
    let direct = |classes: Vec<u32>| {
        let runtime = runtime(&tiny, Some(count));
        digests(ok(runtime.with_token_classes(classes)))
    };
    let loaded = ok(with_token_classes(
        runtime(&tiny, Some(count)),
        &tokenizer(),
    ));
    assert_eq!(
        digests(loaded),
        direct(vocabulary.class_of_token().to_vec())
    );
    let mut other = vocabulary.class_of_token().to_vec();
    other.swap(1, 100);
    assert_ne!(
        direct(vocabulary.class_of_token().to_vec()),
        direct(other),
        "the classes do not reach the logits"
    );
}

#[test]
fn a_tokenizer_with_another_number_of_classes_is_refused() {
    let tiny = engram_tiny(7);
    let count = ok(tokenizer().compressed_vocabulary()).class_count();
    for planned in [count - 1, count + 1] {
        match with_token_classes(runtime(&tiny, Some(planned)), &tokenizer()) {
            Err(CliError::TokenClassCount { tokenizer, plan }) => {
                assert_eq!((tokenizer, plan), (count, planned));
            }
            other => panic!("unexpected {:?}", other.map(|_| ())),
        }
    }
}

#[test]
fn a_plan_without_engram_layers_ignores_the_tokenizer() {
    let tiny = engram_tiny(7);
    ok(with_token_classes(runtime(&tiny, None), &tokenizer()));
}
