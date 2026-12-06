use atlas_backend_cpu::{ReferenceDeviceMemory, ReferenceFaultPlan};
use atlas_core::{ExecutionTraceId, TokenId};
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

const PROMPT: u64 = 4;
const GENERATED: u64 = 3;

fn runtime() -> (tempfile::TempDir, Runtime<ReferenceDeviceMemory>) {
    let config = SyntheticMoeConfig::tiny();
    let (dir, checkpoint, _) = build_synthetic_checkpoint(&config);
    let plan = ok(SyntheticMoeAdapter.build_plan(&config, &checkpoint));
    let capacity = ok(ok(RuntimeDeviceCapacity::new(
        DeviceStoreCapacity::new(65536),
        ActivationStoreCapacity::new(1024),
    ))
    .with_kv_caches(KvCacheStoreCapacity::new(16 * 128)));
    let backend = ReferenceDeviceMemory::with_reported_capacity_and_fault_plan(
        1 << 20,
        ReferenceFaultPlan::new(),
    );
    let runtime = ok(Runtime::new(
        plan,
        checkpoint,
        HostStoreCapacity::new(65536),
        capacity,
        backend,
    ));
    (dir, runtime)
}

fn summaries(events: &[Event]) -> Vec<&Event> {
    events
        .iter()
        .filter(|e| e.get("message").map(String::as_str) == Some("token routing summary"))
        .collect()
}

fn number(event: &Event, field: &str) -> u64 {
    match event.get(field).and_then(|value| value.parse().ok()) {
        Some(value) => value,
        None => panic!("missing numeric field {field}: {event:?}"),
    }
}

#[test]
fn prefill_tokens_read_back_no_logits_and_skip_the_last_layers_experts() {
    let _guard = ok(TEST_LOCK.lock());
    let (_dir, mut runtime) = runtime();
    let prompt: Vec<TokenId> = (1..=PROMPT).map(TokenId::new).collect();
    let request = GenerationRequest::from_prompt(ExecutionTraceId::new(7311), prompt, GENERATED);
    let (outcome, events) = capture(|| runtime.generate(request));
    let outcome = ok(outcome);
    assert_eq!(outcome.tokens().len() as u64, GENERATED);
    let tokens = summaries(&events);
    assert_eq!(tokens.len() as u64, PROMPT - 1 + GENERATED, "{events:?}");
    let (prefill, selecting) = tokens.split_at((PROMPT - 1) as usize);
    let logits_bytes = number(selecting[0], "logits_readback_bytes");
    assert!(logits_bytes > 0);
    for event in prefill {
        assert_eq!(number(event, "logits_readback_bytes_attempted"), 0);
        assert_eq!(number(event, "logits_readback_bytes"), 0);
    }
    for event in selecting {
        assert_eq!(number(event, "logits_readback_bytes"), logits_bytes);
        assert_eq!(
            number(event, "logits_readback_bytes_attempted"),
            logits_bytes
        );
    }
    // The tiny model has two layers: a prefill token selects the first layer's
    // experts only, a full forward selects both layers' experts.
    let full = number(selecting[0], "selected_expert_count");
    assert!(full > 0 && full.is_multiple_of(2));
    for event in prefill {
        assert_eq!(
            number(event, "selected_expert_count"),
            full / 2,
            "{event:?}"
        );
        assert_eq!(event.get("failed").map(String::as_str), Some("false"));
    }
}
