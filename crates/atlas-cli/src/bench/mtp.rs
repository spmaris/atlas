//! `bench --mtp-draft`: each prompt generated plainly, then drafting with the
//! multi-token-prediction head; every step of the two must be equal.

use std::{fs, path::Path, time::Instant};

use atlas_backend::ModelBackend;
use atlas_core::{ExecutionTraceId, TokenId};
use atlas_runtime::{
    DraftStats, GenerationControl, GenerationObserver, GenerationOutcome, GenerationRequest,
    GenerationStep, Runtime,
};
use serde::Serialize;

use super::{
    stats::{self, LatencyStats},
    streams::Inputs,
    streams_run::check_context,
};
use crate::error::CliError;

#[derive(Debug, Serialize)]
pub struct DraftRun {
    pub prompt_tokens: usize,
    pub generated_tokens: usize,
    pub digest: String,
    pub equal: bool,
    /// The first step whose fields differ from plain generation.
    pub first_difference: Option<usize>,
    pub drafted: u64,
    pub accepted: u64,
    pub rollbacks: u64,
    pub trunk_walks: u64,
}

#[derive(Debug, Serialize)]
pub struct DraftTotals {
    pub tau: f32,
    pub plain_step_ms: Option<LatencyStats>,
    pub draft_step_ms: Option<LatencyStats>,
    pub plain_tokens_per_second: Option<f64>,
    pub draft_tokens_per_second: Option<f64>,
    /// Trunk walks that carried a drafted row, over all trunk walks.
    pub draft_rate: Option<f64>,
    /// Accepted drafts over drafted ones.
    pub acceptance: Option<f64>,
    pub tokens_per_walk: Option<f64>,
    pub head_ms: Option<f64>,
    pub drafted: u64,
    pub accepted: u64,
    pub rollbacks: u64,
    pub trunk_walks: u64,
    pub all_equal: bool,
    pub digest: String,
}

#[derive(Debug, Serialize)]
pub struct DraftReport {
    pub prompts: Vec<DraftRun>,
    pub totals: DraftTotals,
}

/// Milliseconds between consecutive emitted tokens; the first counts from
/// the start of the generation.
struct Clock {
    last: Instant,
    gaps: Vec<f64>,
}

impl GenerationObserver for Clock {
    fn generated(&mut self, _step: &GenerationStep) -> GenerationControl {
        let now = Instant::now();
        self.gaps
            .push(stats::nanoseconds_to_ms((now - self.last).as_nanos()));
        self.last = now;
        GenerationControl::Continue
    }
}

fn timed<B: ModelBackend>(
    runtime: &mut Runtime<B>,
    request: GenerationRequest,
) -> Result<(GenerationOutcome, Vec<f64>), CliError> {
    let mut clock = Clock {
        last: Instant::now(),
        gaps: Vec::new(),
    };
    let outcome = runtime
        .generate_observed(request, &mut clock)
        .map_err(CliError::Generation)?;
    Ok((outcome, clock.gaps))
}

/// Every step field but the timings.
fn fields(step: &GenerationStep) -> (u64, u64, u64, u32, u64, u64, u64) {
    (
        step.input_token().value(),
        step.position().value(),
        step.selected_token().value(),
        step.selected_logit().to_bits(),
        step.logits_digest(),
        step.kv_committed_rows(),
        step.kv_capacity_rows(),
    )
}

fn first_difference(plain: &GenerationOutcome, draft: &GenerationOutcome) -> Option<usize> {
    let (a, b) = (plain.steps(), draft.steps());
    let index = a.iter().zip(b).position(|(a, b)| fields(a) != fields(b));
    let ended = plain.stop_reason() != draft.stop_reason() || a.len() != b.len();
    index.or(ended.then(|| a.len().min(b.len())))
}

fn add(sum: &mut DraftStats, run: DraftStats) {
    sum.drafted += run.drafted;
    sum.accepted += run.accepted;
    sum.rollbacks += run.rollbacks;
    sum.trunk_walks += run.trunk_walks;
    sum.head_calls += run.head_calls;
    sum.head_nanoseconds += run.head_nanoseconds;
}

fn ratio(numerator: f64, denominator: f64) -> Option<f64> {
    (denominator > 0.0).then(|| numerator / denominator)
}

/// Generates every prompt plainly and drafting at `tau`; returns the report
/// and the prompts whose steps differ.
pub fn run<B: ModelBackend>(
    runtime: &mut Runtime<B>,
    inputs: &Inputs<'_>,
    tau: f32,
) -> Result<(DraftReport, Vec<usize>), CliError> {
    check_context(inputs)?;
    let warmup = usize::try_from(inputs.args.warmup_tokens).unwrap_or(usize::MAX);
    let (mut plain_ms, mut draft_ms) = (Vec::new(), Vec::new());
    let mut sum = DraftStats::default();
    let mut generated = 0_u64;
    let mut runs = Vec::with_capacity(inputs.prompts.len());
    let mut diverged = Vec::new();
    for (number, prompt) in inputs.prompts.iter().enumerate() {
        let request = GenerationRequest::from_prompt(
            ExecutionTraceId::new(number as u64),
            prompt.clone(),
            inputs.args.max_new_tokens,
        )
        .with_stop_token(TokenId::new(u64::from(inputs.stop_token)));
        let mut run = DraftStats::default();
        let mut found = None;
        let mut tokens = Vec::new();
        for _ in 0..inputs.args.repeats {
            let (plain, gaps) = timed(runtime, request.clone())?;
            plain_ms.extend(gaps.into_iter().skip(warmup));
            let (draft, gaps) = timed(runtime, request.clone().with_draft(tau))?;
            draft_ms.extend(gaps.into_iter().skip(warmup));
            add(&mut run, runtime.qwen4_draft_stats().unwrap_or_default());
            generated += draft.tokens().len() as u64;
            found = found.or(first_difference(&plain, &draft));
            tokens = plain.tokens().iter().map(|token| token.value()).collect();
        }
        if let Some(index) = found {
            eprintln!("prompt {number}: drafting differs from plain generation at step {index}");
            diverged.push(number);
        }
        add(&mut sum, run);
        runs.push(DraftRun {
            prompt_tokens: prompt.len(),
            generated_tokens: tokens.len(),
            digest: stats::hex(stats::fnv1a(&tokens)),
            equal: found.is_none(),
            first_difference: found,
            drafted: run.drafted,
            accepted: run.accepted,
            rollbacks: run.rollbacks,
            trunk_walks: run.trunk_walks,
        });
    }
    let digests: Vec<u64> = runs
        .iter()
        .map(|run| u64::from_str_radix(&run.digest, 16).unwrap_or_default())
        .collect();
    let rate = |ms: &[f64]| ratio(ms.len() as f64 * 1000.0, ms.iter().sum());
    let totals = DraftTotals {
        tau,
        plain_tokens_per_second: rate(&plain_ms),
        draft_tokens_per_second: rate(&draft_ms),
        plain_step_ms: stats::latency_stats(&plain_ms),
        draft_step_ms: stats::latency_stats(&draft_ms),
        draft_rate: ratio(sum.drafted as f64, sum.trunk_walks as f64),
        acceptance: ratio(sum.accepted as f64, sum.drafted as f64),
        tokens_per_walk: ratio(generated as f64, sum.trunk_walks as f64),
        head_ms: ratio(
            stats::nanoseconds_to_ms(sum.head_nanoseconds),
            sum.head_calls as f64,
        ),
        drafted: sum.drafted,
        accepted: sum.accepted,
        rollbacks: sum.rollbacks,
        trunk_walks: sum.trunk_walks,
        all_equal: diverged.is_empty(),
        digest: stats::hex(stats::fnv1a(&digests)),
    };
    Ok((
        DraftReport {
            prompts: runs,
            totals,
        },
        diverged,
    ))
}

pub fn write(path: &Path, report: &DraftReport) -> Result<(), CliError> {
    let text = serde_json::to_string_pretty(report).map_err(CliError::ReportSerialize)?;
    fs::write(path, text).map_err(|source| CliError::ReportWrite {
        path: path.to_path_buf(),
        source,
    })
}

pub fn table(report: &DraftReport) -> String {
    let p50 = |stats: &Option<LatencyStats>| stats.as_ref().map_or(f64::NAN, |s| s.p50);
    let value = |value: Option<f64>| value.unwrap_or(f64::NAN);
    let mut text = String::from(
        "prompt  prompt_tok  gen_tok  digest            equal  drafted  accepted  walks\n",
    );
    for (index, run) in report.prompts.iter().enumerate() {
        text.push_str(&format!(
            "{index:>6}  {:>10}  {:>7}  {}  {:>5}  {:>7}  {:>8}  {:>5}\n",
            run.prompt_tokens,
            run.generated_tokens,
            run.digest,
            run.equal,
            run.drafted,
            run.accepted,
            run.trunk_walks
        ));
    }
    let t = &report.totals;
    text.push_str(&format!(
        "mtp_draft tau={} plain_tok/s={:.1} draft_tok/s={:.1} plain_p50_ms={:.2} draft_p50_ms={:.2} draft_rate={:.3} acceptance={:.3} tok/walk={:.3} head_ms={:.2} rollbacks={} all_equal={} digest={}",
        t.tau,
        value(t.plain_tokens_per_second),
        value(t.draft_tokens_per_second),
        p50(&t.plain_step_ms),
        p50(&t.draft_step_ms),
        value(t.draft_rate),
        value(t.acceptance),
        value(t.tokens_per_walk),
        value(t.head_ms),
        t.rollbacks,
        t.all_equal,
        t.digest
    ));
    text
}
