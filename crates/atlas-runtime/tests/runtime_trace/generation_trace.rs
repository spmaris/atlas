use atlas_backend::NumericalPrimitive;
use atlas_backend_cpu::{ReferenceDeviceMemory, ReferenceFaultPlan};
use atlas_core::{ExecutionTraceId, TokenId, TokenPosition};
use atlas_models::{
    ModelAdapter,
    synthetic::{SyntheticMoeAdapter, SyntheticMoeConfig},
};
use atlas_runtime::{
    ActivationStoreCapacity, DeviceStoreCapacity, GenerationRequest, HostStoreCapacity,
    KvCacheStoreCapacity, Runtime, RuntimeDeviceCapacity,
};
use atlas_testkit::forward_fixture::build_synthetic_checkpoint;
use atlas_testkit::ok;

use crate::TEST_LOCK;
use crate::capture::{Event, capture};

const KV_ROW_BYTES: u64 = 128;

pub(crate) fn runtime(
    faults: ReferenceFaultPlan,
) -> (tempfile::TempDir, Runtime<ReferenceDeviceMemory>) {
    let config = SyntheticMoeConfig::tiny();
    let (dir, checkpoint, _) = build_synthetic_checkpoint(&config);
    let plan = ok(SyntheticMoeAdapter.build_plan(&config, &checkpoint));
    let capacity = ok(ok(RuntimeDeviceCapacity::new(
        DeviceStoreCapacity::new(65536),
        ActivationStoreCapacity::new(1024),
    ))
    .with_kv_caches(KvCacheStoreCapacity::new(4 * KV_ROW_BYTES)));
    let backend = ReferenceDeviceMemory::with_reported_capacity_and_fault_plan(131_072, faults);
    let runtime = ok(Runtime::new(
        plan,
        checkpoint,
        HostStoreCapacity::new(65536),
        capacity,
        backend,
    ));
    (dir, runtime)
}

fn message<'a>(events: &'a [Event], text: &str) -> Vec<&'a Event> {
    events
        .iter()
        .filter(|e| e.get("message").map(String::as_str) == Some(text))
        .collect()
}

pub(crate) fn request(count: u64) -> GenerationRequest {
    GenerationRequest::new(
        ExecutionTraceId::new(7301),
        TokenId::new(3),
        TokenPosition::new(0),
        count,
    )
}

#[test]
fn a_successful_run_emits_one_summary_per_token_and_one_generation_event() {
    let _guard = ok(TEST_LOCK.lock());
    let (_dir, mut runtime) = runtime(ReferenceFaultPlan::new());
    let (outcome, events) = capture(|| ok(runtime.generate(request(4))));
    let tokens = message(&events, "token routing summary");
    assert_eq!(tokens.len(), 4);
    for (position, event) in tokens.iter().enumerate() {
        assert_eq!(event.get("token_position"), Some(&position.to_string()));
        assert_eq!(event.get("execution_trace_id"), Some(&"7301".to_owned()));
        assert_eq!(event.get("failed").map(String::as_str), Some("false"));
    }
    for text in ["selected weight resolution", "expert execution finished"] {
        let positions: Vec<&String> = message(&events, text)
            .iter()
            .filter_map(|e| e.get("token_position"))
            .collect();
        assert!(!positions.is_empty(), "{text}");
        assert_eq!(positions.len() % 4, 0, "{text}");
        let per_token = positions.len() / 4;
        for (index, position) in positions.iter().enumerate() {
            assert_eq!(
                **position,
                (index / per_token).to_string(),
                "{text} {index}"
            );
        }
    }
    let generation = message(&events, "generation summary");
    assert_eq!(generation.len(), 1, "{events:?}");
    let fields = generation[0];
    let expected = [
        ("execution_trace_id", "7301".to_owned()),
        ("start_position", "0".to_owned()),
        ("requested_tokens", "4".to_owned()),
        ("generated_tokens", "4".to_owned()),
        ("checkpoint_bytes", outcome.checkpoint_bytes().to_string()),
        ("h2d_bytes", outcome.h2d_bytes().to_string()),
        ("kv_cache_bytes", (4 * KV_ROW_BYTES).to_string()),
        ("total_nanoseconds", outcome.total_nanoseconds().to_string()),
    ];
    for (field, value) in expected {
        assert_eq!(fields.get(field), Some(&value), "{field}");
    }
    assert!(message(&events, "generation failed").is_empty());
}

#[test]
fn a_failed_run_emits_one_error_event_and_no_success_event() {
    let _guard = ok(TEST_LOCK.lock());
    let faults =
        ReferenceFaultPlan::new().fail_numerical_on_call(NumericalPrimitive::PrefixAttention, 4);
    let (_dir, mut runtime) = runtime(faults);
    let (result, events) = capture(|| runtime.generate(request(4)));
    assert!(result.is_err());
    assert!(message(&events, "generation summary").is_empty());
    let failed = message(&events, "generation failed");
    assert_eq!(failed.len(), 1, "{events:?}");
    assert_eq!(
        failed[0].get("execution_trace_id"),
        Some(&"7301".to_owned())
    );
    assert_eq!(failed[0].get("requested_tokens"), Some(&"4".to_owned()));
    // Two attention layers per token: call 4 is token 1 layer 1, so layer 0 of
    // that token already committed its row when the token failed.
    let tokens = message(&events, "token routing summary");
    assert_eq!(tokens.len(), 2);
    assert_eq!(tokens[1].get("failed").map(String::as_str), Some("true"));
}
