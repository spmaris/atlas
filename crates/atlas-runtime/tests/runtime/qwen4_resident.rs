//! Resident mode on the synthetic packed Qwen4 checkpoint: every routed group
//! is loaded once, never evicted, and costs no residency work per token.

use atlas_backend_cpu::ReferenceFaultPlan;
use atlas_runtime::{RuntimeError, routed_weight_bytes};
use atlas_testkit::ok;

use super::qwen4_synthetic::{BIG, generated, packed_fixture, runtime};

#[test]
fn resident_routed_experts_load_once_and_keep_the_logits() {
    let f = packed_fixture();
    let (mut plain, _) = runtime(&f.root, BIG, ReferenceFaultPlan::new());
    let expected = generated(&mut plain);
    let (mut resident, _) = runtime(&f.root, BIG, ReferenceFaultPlan::new());
    ok(resident.preload_required_weights());
    let routed = ok(routed_weight_bytes(resident.plan()));
    let before = resident.device_store().resident_bytes();
    let summary = ok(resident.preload_routed_weights());
    assert!(summary.groups > 0);
    assert_eq!(summary.h2d_bytes, routed);
    assert_eq!(resident.device_store().resident_bytes(), before + routed);
    assert_eq!(ok(resident.preload_routed_weights()).groups, 0);
    let outcome = generated(&mut resident);
    assert_eq!(outcome.tokens(), expected.tokens());
    for (a, b) in outcome.steps().iter().zip(expected.steps()) {
        assert_eq!(a.logits_digest(), b.logits_digest());
        let s = a.summary();
        assert_eq!((s.storage_hits, s.ram_hits), (0, 0));
        assert_eq!((s.device_evictions, s.host_evictions), (0, 0));
        assert!(s.vram_hits >= s.selected_expert_count);
        assert!(s.selected_expert_count > 0);
        assert_eq!(s.executed_expert_count, s.selected_expert_count);
    }
    assert_eq!(resident.device_store().resident_bytes(), before + routed);
}

#[test]
fn resident_routed_experts_that_do_not_fit_are_refused_untouched() {
    let f = packed_fixture();
    let (mut probe, _) = runtime(&f.root, BIG, ReferenceFaultPlan::new());
    ok(probe.preload_required_weights());
    let required_bytes = probe.device_store().resident_bytes();
    let routed = ok(routed_weight_bytes(probe.plan()));
    let capacity = required_bytes + routed - 1;
    let (mut tight, _) = runtime(&f.root, capacity, ReferenceFaultPlan::new());
    ok(tight.preload_required_weights());
    match tight.preload_routed_weights() {
        Err(RuntimeError::ResidentWeightsDoNotFit {
            required,
            available,
        }) => {
            assert_eq!(required, routed);
            assert_eq!(available, capacity - required_bytes);
        }
        other => panic!("expected the capacity refusal, got {other:?}"),
    }
    assert_eq!(tight.device_store().resident_bytes(), required_bytes);
    assert_eq!(tight.host_store().resident_bytes(), 0);
    // Not routed-resident: eviction still serves generation.
    let outcome = generated(&mut tight);
    assert!(
        outcome
            .steps()
            .iter()
            .any(|s| s.summary().device_evictions > 0 || s.summary().storage_hits > 0)
    );
}
