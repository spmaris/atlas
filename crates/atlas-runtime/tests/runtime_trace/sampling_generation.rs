use atlas_backend_cpu::ReferenceFaultPlan;
use atlas_core::TokenId;
use atlas_runtime::{SamplingConfig, TokenSelection};
use atlas_testkit::ok;

use crate::{
    TEST_LOCK,
    generation_trace::{request, runtime},
};

fn sampled(seed: u64, top_k: Option<usize>) -> TokenSelection {
    TokenSelection::Sample(ok(SamplingConfig::new(
        2.0,
        top_k.and_then(std::num::NonZeroUsize::new),
        None,
        seed,
    )))
}

fn tokens(selection: Option<TokenSelection>) -> Vec<TokenId> {
    let (_dir, mut runtime) = runtime(ReferenceFaultPlan::new());
    let request = match selection {
        Some(value) => request(4).with_selection(value),
        None => request(4),
    };
    ok(runtime.generate(request)).tokens().to_vec()
}

#[test]
fn a_fixed_seed_reproduces_the_generation_and_greedy_is_unchanged() {
    let _guard = ok(TEST_LOCK.lock());
    let first = tokens(Some(sampled(7, None)));
    assert_eq!(first.len(), 4);
    assert_eq!(first, tokens(Some(sampled(7, None))));
    let greedy = tokens(None);
    assert_eq!(greedy, tokens(Some(TokenSelection::Greedy)));
    assert_eq!(greedy, tokens(Some(sampled(7, Some(1)))));
}
