use atlas_runtime::{GenerationControl, GenerationRequest};

use super::support::{step, turn};
use crate::{
    bench::{
        args::BenchArgs,
        report::{Report, Run},
        run::{run_prompts, settings},
        transient::TransientCheck,
    },
    chat::{
        args::{ChatBackend, ChatNumerics},
        stream::TokenSink,
        tests::support::{STOP, ok, tokenizer},
    },
    error::CliError,
};

fn args() -> BenchArgs {
    BenchArgs {
        checkpoint: "/unused".into(),
        ple: None,
        backend: ChatBackend::Cpu,
        select: 0,
        numerics: ChatNumerics::F32,
        parallel_sum: false,
        precise: false,
        max_new_tokens: 4,
        context: None,
        prompts: None,
        repeats: 2,
        warmup_tokens: 1,
        output: "/unused".into(),
        streams: 1,
        skip_alone_check: false,
        pair_rows: false,
        mtp_draft: false,
        mtp_tau: None,
        mtp_depth: None,
        mtp_p_min: None,
        mtp_draft_vocab: None,
        draft_policy: None,
        no_logits_digest: false,
        transient_check: false,
        host_attention_layers: None,
    }
}

fn fake(
    request: GenerationRequest,
    sink: &mut dyn TokenSink,
) -> Result<crate::chat::session::TurnStats, CliError> {
    let first = request
        .prompt()
        .iter()
        .map(|token| token.value())
        .sum::<u64>()
        % 256;
    let mut steps = Vec::new();
    for token in [first, u64::from(STOP)] {
        steps.push(step(token, 1_000_000, 1));
        if matches!(sink.accept(token), GenerationControl::Stop) {
            break;
        }
    }
    Ok(turn(steps, 500_000))
}

fn bench_once() -> Vec<Run> {
    let tokenizer = tokenizer();
    let prompts = vec!["a first prompt".to_owned(), "b second".to_owned()];
    let mut generate = fake;
    ok(run_prompts(
        &settings(&args(), STOP),
        &tokenizer,
        &mut generate,
        &prompts,
        2,
        1,
        None,
    ))
}

#[test]
fn every_prompt_runs_once_per_repeat_in_sweeps() {
    let runs = bench_once();
    let order: Vec<(usize, u64)> = runs
        .iter()
        .map(|run| (run.prompt_index, run.repeat))
        .collect();
    assert_eq!(order, [(0, 0), (1, 0), (0, 1), (1, 1)]);
    assert!(runs.iter().all(|run| run.generated_tokens == 2));
    assert!(runs.iter().all(|run| run.warm_token_latency_ms.is_some()));
}

#[test]
fn two_invocations_give_the_same_digests_and_independent_conversations() {
    let first = bench_once();
    let second = bench_once();
    let digests = |runs: &[Run]| {
        runs.iter()
            .map(|run| run.token_digest.clone())
            .collect::<Vec<_>>()
    };
    assert_eq!(digests(&first), digests(&second));
    // A repeat of a prompt sees a fresh conversation: same prompt tokens, same digest.
    assert_eq!(first[0].token_digest, first[2].token_digest);
    assert_eq!(first[0].prompt_tokens, first[2].prompt_tokens);
    assert_ne!(first[0].token_digest, first[1].token_digest);
    let report: Report = super::support::report(first);
    assert_eq!(report.summary.runs, 4);
}

#[test]
fn the_first_failing_run_ends_the_benchmark() {
    let tokenizer = tokenizer();
    let mut generate =
        |_: GenerationRequest, _: &mut dyn TokenSink| Err(CliError::MissingStopToken);
    let result = run_prompts(
        &settings(&args(), STOP),
        &tokenizer,
        &mut generate,
        &["x".to_owned()],
        1,
        0,
        None,
    );
    assert!(matches!(result, Err(CliError::MissingStopToken)));
}

#[test]
fn a_transient_check_counts_every_repeat_after_the_first_of_each_prompt() {
    let tokenizer = tokenizer();
    let prompts = vec!["a first prompt".to_owned(), "b second".to_owned()];
    let mut generate = fake;
    let mut check = TransientCheck::new(0);
    ok(run_prompts(
        &settings(&args(), STOP),
        &tokenizer,
        &mut generate,
        &prompts,
        3,
        1,
        Some(&mut check),
    ));
    assert_eq!(
        check.summary_line(),
        "TRANSIENT_SUMMARY generations_checked=4 generations_differing=0"
    );
}
