//! On the card: the tiny V4.1 model with experts leaving the device store, so
//! that steps launch resident experts while the missing ones are copied.

use atlas_backend::{DeviceDiscovery, DeviceId, DeviceSelection, ModelBackend, select_device};
use atlas_backend_rocm::{ROCM_BACKEND, RocmBackend, RocmDeviceMemory};
use atlas_core::{ExecutionTraceId, TokenId};
use atlas_testkit::deepseek_v41_engine_fixture::{EngineTiny, exact_config};
use atlas_testkit::deepseek_v41_tiny_fixture::TINY_TOKENS;
use atlas_testkit::ok;

use super::early_launch_tests::{EARLY, ROOMY, Sizes, Tiny};
use super::*;
use crate::GenerationRequest;

/// Long enough to be walked in several chunks.
const LENGTH: usize = 100;

fn card() -> RocmDeviceMemory {
    let ordinal = std::env::var("ATLAS_ROCM_TEST_ORDINAL")
        .map(|s| ok(s.parse()))
        .unwrap_or(0);
    let device = ok(select_device(
        &ok(RocmBackend::new().enumerate_devices()),
        DeviceSelection::Exact(DeviceId::new(ROCM_BACKEND, ordinal)),
    ));
    ok(RocmDeviceMemory::open(device))
}

struct Run {
    steps: Vec<(TokenId, Option<u64>)>,
    early: usize,
    evictions: u64,
}

fn run<B: ModelBackend>(
    tiny: &Tiny,
    policy: StageSynchronization,
    sizes: Sizes,
    lanes: usize,
    memory: B,
) -> Run {
    let mut runtime = tiny.open(policy, sizes, memory).with_prompt_lanes(lanes);
    let prompt = TINY_TOKENS
        .iter()
        .cycle()
        .take(LENGTH)
        .map(|token| TokenId::new(u64::from(*token)))
        .collect();
    let request = GenerationRequest::from_prompt(ExecutionTraceId::new(50), prompt, 8)
        .with_logits_digests(true);
    let outcome = ok(runtime.generate(request));
    Run {
        steps: outcome
            .steps()
            .iter()
            .map(|step| (step.selected_token(), step.logits_digest()))
            .collect(),
        early: runtime.stage_sync.early_stages.len(),
        evictions: outcome
            .steps()
            .iter()
            .map(|step| step.summary().device_evictions)
            .sum(),
    }
}

#[test]
#[ignore = "requires ROCm ordinal 0 and /dev/kfd"]
fn rocm_early_launches_give_the_bits_of_a_wait_after_every_launch() {
    let tiny = Tiny::V41(EngineTiny::new(exact_config()));
    // The groups that are not experts and only a part of the experts.
    let sizes = Sizes {
        host: 1 << 16,
        device: 10 << 16,
        ..ROOMY
    };
    for lanes in [1, 64] {
        let expected = run(&tiny, StageSynchronization::PerStage, sizes, lanes, card());
        assert_eq!(expected.early, 0);
        let actual = run(&tiny, EARLY, sizes, lanes, card());
        assert!(actual.early > 0, "{lanes}: the new path never ran");
        assert!(actual.evictions > 0, "{lanes}: nothing was evicted");
        assert_eq!(actual.steps, expected.steps, "{lanes}");
    }
}
