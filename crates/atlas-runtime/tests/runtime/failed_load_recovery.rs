//! A failed expert read and the request after it, on the CPU backend. The
//! DeepSeek-V4.1 case is `read_ahead_limits_change_nothing`.

use atlas_backend_cpu::ReferenceFaultPlan;
use atlas_core::{ExecutionTraceId, TokenId};
use atlas_runtime::{GenerationOutcome, GenerationRequest};
use atlas_testkit::deepseek_adapter_fixture::adapter_tiny;
use atlas_testkit::ok;

use super::deepseek_v41_cases::{
    BrokenFiles, assert_nothing_left, assert_read_error, failed_loads,
};
use super::indexed_generation::{SEED, runtime_for};
use super::qwen4_synthetic::{BIG, generated, packed_fixture, runtime};

fn assert_same(got: &GenerationOutcome, fresh: &GenerationOutcome) {
    assert_eq!(got.tokens(), fresh.tokens());
    for (a, b) in got.steps().iter().zip(fresh.steps()) {
        assert_eq!(a.logits_digest(), b.logits_digest());
    }
}

#[test]
fn deepseek_v4_reads_a_failed_group_again_with_the_next_request() {
    let tiny = adapter_tiny(SEED);
    let request = || {
        let prompt = [3, 9, 1, 14, 6, 2].map(TokenId::new).to_vec();
        GenerationRequest::from_prompt(ExecutionTraceId::new(47), prompt, 8)
            .with_logits_digests(true)
    };
    let open = || runtime_for(&tiny, None, ReferenceFaultPlan::new());
    let expected = ok(open().generate(request()));
    let mut broken = open();
    // Loads the required groups, so that the failed read is an expert's.
    let one = GenerationRequest::from_prompt(ExecutionTraceId::new(47), vec![TokenId::new(3)], 1);
    ok(broken.generate(one));
    let files = BrokenFiles::empty(tiny.dir.path());
    for attempt in ["first", "second"] {
        match broken.generate(request()) {
            Ok(_) => panic!("empty files were read"),
            Err(error) => assert_read_error(&error, attempt),
        }
        assert_nothing_left(&broken);
    }
    files.restore();
    assert_same(&ok(broken.generate(request())), &expected);
    assert!(failed_loads(&broken).is_empty());
}

/// The packed path loads lazily here, with nothing preloaded.
#[test]
fn packed_qwen4_reads_a_failed_group_again_with_the_next_request() {
    let f = packed_fixture();
    let open = || runtime(&f.root, BIG, ReferenceFaultPlan::new()).0;
    let expected = generated(&mut open());
    let mut broken = open();
    ok(broken.preload_required_weights());
    let files = BrokenFiles::empty(&f.root);
    match broken.preload_routed_weights() {
        Ok(_) => panic!("empty files were read"),
        Err(error) => assert_read_error(&error, "preload"),
    }
    assert_eq!(failed_loads(&broken).len(), 1);
    files.restore();
    // The first request after the failed preload: the other experts read
    // ahead with the failed one are read again too.
    assert_same(&generated(&mut broken), &expected);
    assert!(failed_loads(&broken).is_empty());
}
