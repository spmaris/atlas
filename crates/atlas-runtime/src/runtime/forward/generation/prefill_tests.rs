use super::*;
use crate::{
    ActivationStoreCapacity, DeviceStoreCapacity, HostStoreCapacity, KvCacheStoreCapacity,
    RuntimeDeviceCapacity, SamplingConfig, StageSynchronization, TokenChoice, TokenSelection,
};
use atlas_backend_cpu::ReferenceDeviceMemory;
use atlas_core::ExecutionTraceId;
use atlas_models::{
    ModelAdapter,
    synthetic::{SyntheticMoeAdapter, SyntheticMoeConfig},
};
use atlas_testkit::forward_fixture::build_synthetic_checkpoint;
use atlas_testkit::hc_fixture as hc;

use crate::adapter_fixture;
use crate::fixture::ok;

mod stop_cleanup_tests;

type Rt = Runtime<ReferenceDeviceMemory>;

const DEFERRED: StageSynchronization = StageSynchronization::Deferred {
    experts: true,
    rest: true,
};
const PROMPT: [u64; 5] = [3, 7, 1, 5, 2];
const GENERATED: u64 = 4;

#[derive(Clone, Copy, Debug)]
enum Model {
    Synthetic,
    HyperConnection,
    DeepSeek,
}

fn runtime(model: Model, synchronization: StageSynchronization) -> (tempfile::TempDir, Rt) {
    let capacity = ok(ok(RuntimeDeviceCapacity::new(
        DeviceStoreCapacity::new(1 << 24),
        ActivationStoreCapacity::new(1 << 18),
    ))
    .with_kv_caches(KvCacheStoreCapacity::new(1 << 20)));
    let backend = ReferenceDeviceMemory::with_reported_capacity(1 << 28);
    let config = SyntheticMoeConfig::tiny();
    let (dir, plan, index) = match model {
        Model::Synthetic => {
            let (dir, index, _) = build_synthetic_checkpoint(&config);
            let plan = ok(SyntheticMoeAdapter.build_plan(&config, &index));
            (dir, plan, index)
        }
        Model::HyperConnection => {
            let (dir, index, _) = hc::build_hc_checkpoint(&config);
            let plan = hc::build_hc_plan(&config, &index);
            (dir, plan, index)
        }
        Model::DeepSeek => {
            let tiny = adapter_fixture::adapter_tiny(0x5eed_adab);
            let index = tiny.index();
            let plan = tiny.plan(&index);
            (tiny.dir, plan, index)
        }
    };
    let runtime = ok(Runtime::new(
        plan,
        index,
        HostStoreCapacity::new(1 << 24),
        capacity,
        backend,
    ));
    (dir, runtime.with_stage_synchronization(synchronization))
}

fn request(selection: TokenSelection) -> GenerationRequest {
    GenerationRequest::from_prompt(
        ExecutionTraceId::new(6301),
        PROMPT.iter().copied().map(TokenId::new).collect(),
        GENERATED,
    )
    .with_selection(selection)
    .with_logits_digests(true)
}

type Observed = (u64, u32, Option<u64>);

fn complete_forward_run(runtime: &mut Rt, request: &GenerationRequest) -> Vec<Observed> {
    let rows = (PROMPT.len() as u64 - 1) + GENERATED;
    let plan = ok(runtime.plan_generation_caches(rows));
    let caches = ok(runtime.create_generation_caches(&plan.layers));
    let at = |token: TokenId, position: u64| {
        ExecutionContext::new(request.trace(), token, TokenPosition::new(position))
    };
    let (last, earlier) = request.prompt().split_last().expect("non-empty prompt");
    for (position, token) in (0_u64..).zip(earlier) {
        let outcome = ok(runtime.execute_forward(
            at(*token, position),
            Some(&caches),
            TokenChoice::Greedy,
            true,
        ));
        ok(runtime.evict_activation(outcome.logits()));
    }
    let mut sampler = crate::TokenSampler::new(request.selection());
    let mut input = *last;
    let mut observed = Vec::new();
    for position in earlier.len() as u64..rows {
        let outcome = ok(runtime.execute_forward(
            at(input, position),
            Some(&caches),
            sampler.next_choice(),
            true,
        ));
        ok(runtime.evict_activation(outcome.logits()));
        observed.push((
            outcome.selected_token().value(),
            outcome.selected_logit().to_bits(),
            outcome.logits_digest(),
        ));
        input = outcome.selected_token();
    }
    let (cleanup, additional) = runtime.evict_generation_caches(&caches);
    assert!(cleanup.is_none() && additional == 0);
    observed
}

fn assert_prefill_equals_complete_forward(model: Model, selection: TokenSelection) {
    for synchronization in [StageSynchronization::PerStage, DEFERRED] {
        let (_old_dir, mut old) = runtime(model, synchronization);
        let (_new_dir, mut new) = runtime(model, synchronization);
        let request = request(selection);
        let expected = complete_forward_run(&mut old, &request);
        let outcome = ok(new.generate(request));
        let actual: Vec<Observed> = outcome
            .steps()
            .iter()
            .map(|step| {
                (
                    step.selected_token().value(),
                    step.selected_logit().to_bits(),
                    step.logits_digest(),
                )
            })
            .collect();
        let context = format!("{model:?} {synchronization:?} {selection:?}");
        assert_eq!(actual.len() as u64, GENERATED, "{context}");
        assert_eq!(actual, expected, "{context}");
        let tokens: Vec<u64> = outcome.tokens().iter().map(|t| t.value()).collect();
        assert_eq!(
            tokens,
            expected.iter().map(|o| o.0).collect::<Vec<_>>(),
            "{context}"
        );
    }
}

fn sampled() -> TokenSelection {
    TokenSelection::Sample(ok(SamplingConfig::new(0.9, None, Some(0.95), 0x5eed)))
}

#[test]
fn single_stream_prefill_equals_the_complete_forward() {
    assert_prefill_equals_complete_forward(Model::Synthetic, TokenSelection::Greedy);
}

#[test]
fn hyper_connection_prefill_equals_the_complete_forward() {
    assert_prefill_equals_complete_forward(Model::HyperConnection, TokenSelection::Greedy);
}

#[test]
fn deepseek_adapter_prefill_equals_the_complete_forward() {
    assert_prefill_equals_complete_forward(Model::DeepSeek, TokenSelection::Greedy);
}

#[test]
fn sampled_generation_after_prefill_equals_the_complete_forward() {
    assert_prefill_equals_complete_forward(Model::Synthetic, sampled());
    assert_prefill_equals_complete_forward(Model::DeepSeek, sampled());
}

#[test]
fn prompts_are_walked_in_chunks_of_the_default_unless_told_otherwise() {
    let (_dir, runtime) = runtime(Model::DeepSeek, DEFERRED);
    assert_eq!(runtime.prompt_lanes, 512);
    assert_eq!(runtime.with_prompt_lanes(0).prompt_lanes, 1);
}

#[test]
fn kept_caches_that_disagree_about_the_rows_are_released_and_reported() {
    let (_dir, reused) = runtime(Model::DeepSeek, DEFERRED);
    let mut reused = reused.with_sequence_reuse(16);
    let (_fresh_dir, mut fresh) = runtime(Model::DeepSeek, DEFERRED);
    let prompt: Vec<TokenId> = PROMPT.iter().copied().map(TokenId::new).collect();
    ok(reused.generate(request(TokenSelection::Greedy)));

    let acquired = ok(reused.acquire_caches(&prompt, 9));
    assert_eq!(acquired.reused, PROMPT.len() as u64 - 1);
    let last = acquired.caches.last().expect("a layer");
    let (layer, primary) = (last.layer, last.primary);
    ok(reused
        .kv_cache_store
        .truncate_committed_rows(primary, acquired.reused - 1));
    let (error, additional) = reused.keep_or_evict_caches(acquired, prompt.into_iter(), true);
    let uneven = error.map(|error| match *error {
        RuntimeError::Generation(source) => match *source {
            GenerationError::UnevenCaches {
                layer,
                rows,
                expected,
            } => (layer, rows, expected),
            other => panic!("another generation error: {other:?}"),
        },
        other => panic!("another error: {other:?}"),
    });
    assert_eq!((uneven, additional), (Some((layer, 3, 4)), 0));

    let after = ok(reused.generate(request(TokenSelection::Greedy)));
    let expected = ok(fresh.generate(request(TokenSelection::Greedy)));
    assert_eq!(after.reused_prompt_tokens(), 0);
    let digests = |outcome: &GenerationOutcome| -> Vec<_> {
        outcome.steps().iter().map(|s| s.logits_digest()).collect()
    };
    assert_eq!(after.tokens(), expected.tokens());
    assert_eq!(digests(&after), digests(&expected));
}
