//! `bench --pair-rows`: each prompt decoded plainly, then with every step
//! carrying two rows of the sequence, the second one fed the token the plain
//! run picked next.

use std::{fs, path::Path, time::Instant};

use atlas_backend::ModelBackend;
use atlas_core::TokenId;
use atlas_runtime::{Qwen4Streams, Runtime, RuntimeError};
use serde::Serialize;

use super::{
    stats::{self, LatencyStats},
    streams::Inputs,
    streams_alone::first_divergence,
    streams_run::check_context,
};
use crate::error::CliError;

#[derive(Debug, Serialize)]
pub struct PairRun {
    pub prompt_tokens: usize,
    pub generated_tokens: usize,
    pub plain_digest: String,
    pub paired_digest: String,
    pub equal: bool,
    pub first_divergence: Option<usize>,
}

#[derive(Debug, Serialize)]
pub struct PairTotals {
    pub plain_step_ms: Option<LatencyStats>,
    pub pair_step_ms: Option<LatencyStats>,
    pub pair_extra_ms: Option<f64>,
    pub plain_tokens_per_second: Option<f64>,
    pub paired_tokens_per_second: Option<f64>,
    /// Two-row steps after the warmup.
    pub pair_steps: usize,
    /// Plain steps after the warmup.
    pub plain_steps: usize,
    pub all_equal: bool,
    pub digest: String,
}

#[derive(Debug, Serialize)]
pub struct PairReport {
    pub prompts: Vec<PairRun>,
    pub totals: PairTotals,
}

/// One decode step: the index of its first token, the tokens it produced
/// and its milliseconds.
struct Step {
    index: usize,
    width: usize,
    ms: f64,
}

/// The tokens of one decode and its steps.
type Decode = (Vec<u64>, Vec<Step>);

fn runtime_error(source: RuntimeError) -> CliError {
    CliError::Generation(source)
}

fn elapsed_ms(started: Instant) -> f64 {
    stats::nanoseconds_to_ms(started.elapsed().as_nanos())
}

/// One row per step until the stop token or the token limit.
fn plain<B: ModelBackend>(
    runtime: &mut Runtime<B>,
    streams: &mut Qwen4Streams<B::Allocation>,
    inputs: &Inputs<'_>,
    mut next: TokenId,
) -> Result<Decode, CliError> {
    let stop = u64::from(inputs.stop_token);
    let limit = usize::try_from(inputs.args.max_new_tokens).unwrap_or(usize::MAX);
    let mut tokens = Vec::new();
    let mut steps = Vec::new();
    while tokens.last() != Some(&stop) && tokens.len() < limit {
        let started = Instant::now();
        let chosen = runtime
            .run_qwen4_streams_greedy(streams, &[(0, next)])
            .map_err(runtime_error)?;
        let ms = elapsed_ms(started);
        next = *chosen
            .first()
            .ok_or(runtime_error(RuntimeError::ForwardContract))?;
        steps.push(Step {
            index: tokens.len(),
            width: 1,
            ms,
        });
        tokens.push(next.value());
    }
    Ok((tokens, steps))
}

/// Two rows per step over the plain tokens `expected`: the known token and
/// the one the model picks next. Feeds the picked tokens forward, and stops
/// at the first token that is not the plain run's.
fn paired<B: ModelBackend>(
    runtime: &mut Runtime<B>,
    streams: &mut Qwen4Streams<B::Allocation>,
    mut known: TokenId,
    expected: &[u64],
) -> Result<Decode, CliError> {
    let mut tokens = Vec::new();
    let mut steps = Vec::new();
    while tokens.len() < expected.len() {
        let index = tokens.len();
        let started = Instant::now();
        let picks = if index + 1 < expected.len() {
            let rows = [known, TokenId::new(expected[index])];
            runtime.run_qwen4_stream_greedy_rows(streams, 0, &rows)
        } else {
            runtime.run_qwen4_streams_greedy(streams, &[(0, known)])
        }
        .map_err(runtime_error)?;
        let ms = elapsed_ms(started);
        known = *picks
            .last()
            .ok_or(runtime_error(RuntimeError::ForwardContract))?;
        steps.push(Step {
            index,
            width: picks.len(),
            ms,
        });
        tokens.extend(picks.iter().map(|pick| pick.value()));
        if tokens[index..] != expected[index..tokens.len().min(expected.len())] {
            break;
        }
    }
    Ok((tokens, steps))
}

/// The steps whose first token is at or past the warmup.
fn warm(steps: &[Step], warmup: usize) -> impl Iterator<Item = &Step> {
    steps.iter().filter(move |step| step.index >= warmup)
}

/// Tokens per second over the steps' milliseconds; `None` when none ran.
fn rate(tokens: usize, ms: f64) -> Option<f64> {
    (tokens > 0 && ms > 0.0).then(|| tokens as f64 / (ms / 1000.0))
}

/// Decodes every prompt plainly and with two-row steps, in a single
/// sequence's state; returns the report and the prompts whose tokens differ.
pub fn run<B: ModelBackend>(
    runtime: &mut Runtime<B>,
    inputs: &Inputs<'_>,
) -> Result<(PairReport, Vec<usize>), CliError> {
    check_context(inputs)?;
    let mut streams = runtime
        .new_qwen4_streams(1, inputs.context_rows)
        .map_err(runtime_error)?;
    let result = measure(runtime, &mut streams, inputs);
    let released = runtime
        .release_qwen4_streams(streams)
        .map_err(runtime_error);
    let out = result?;
    released?;
    Ok(out)
}

fn measure<B: ModelBackend>(
    runtime: &mut Runtime<B>,
    streams: &mut Qwen4Streams<B::Allocation>,
    inputs: &Inputs<'_>,
) -> Result<(PairReport, Vec<usize>), CliError> {
    let warmup = usize::try_from(inputs.args.warmup_tokens).unwrap_or(usize::MAX);
    let mut plain_steps = Vec::new();
    let mut pair_steps = Vec::new();
    let mut runs = Vec::with_capacity(inputs.prompts.len());
    let mut diverged = Vec::new();
    for (number, prompt) in inputs.prompts.iter().enumerate() {
        let (last, earlier) = prompt.split_last().ok_or(CliError::EmptyPromptSet {
            source_name: "rendered prompt".to_owned(),
        })?;
        let mut digests = None;
        let mut found = None;
        for _ in 0..inputs.args.repeats {
            runtime
                .reset_qwen4_stream(streams, 0)
                .map_err(runtime_error)?;
            runtime
                .read_qwen4_stream_prompt(streams, 0, earlier)
                .map_err(runtime_error)?;
            let (expected, steps) = plain(runtime, streams, inputs, *last)?;
            plain_steps.extend(steps);
            runtime
                .reset_qwen4_stream(streams, 0)
                .map_err(runtime_error)?;
            runtime
                .read_qwen4_stream_prompt(streams, 0, earlier)
                .map_err(runtime_error)?;
            let (tokens, steps) = paired(runtime, streams, *last, &expected)?;
            pair_steps.extend(steps);
            found = found.or(first_divergence(number, &tokens, &expected));
            digests = digests.or(Some((expected, tokens)));
        }
        let (expected, tokens) = digests.unwrap_or_default();
        if found.is_some() {
            diverged.push(number);
        }
        runs.push(PairRun {
            prompt_tokens: prompt.len(),
            generated_tokens: expected.len(),
            plain_digest: stats::hex(stats::fnv1a(&expected)),
            paired_digest: stats::hex(stats::fnv1a(&tokens)),
            equal: found.is_none(),
            first_divergence: found.map(|found| found.index),
        });
    }
    let plain_ms: Vec<f64> = warm(&plain_steps, warmup).map(|step| step.ms).collect();
    let pair_ms: Vec<f64> = warm(&pair_steps, warmup)
        .filter(|step| step.width == 2)
        .map(|step| step.ms)
        .collect();
    let plain_step_ms = stats::latency_stats(&plain_ms);
    let pair_step_ms = stats::latency_stats(&pair_ms);
    let pair_extra_ms = match (&plain_step_ms, &pair_step_ms) {
        (Some(plain), Some(pair)) => Some(pair.p50 - plain.p50),
        _ => None,
    };
    let produced: usize = warm(&pair_steps, warmup).map(|step| step.width).sum();
    let paired_ms: f64 = warm(&pair_steps, warmup).map(|step| step.ms).sum();
    let digests: Vec<u64> = runs
        .iter()
        .map(|run| u64::from_str_radix(&run.plain_digest, 16).unwrap_or_default())
        .collect();
    let totals = PairTotals {
        plain_tokens_per_second: rate(plain_ms.len(), plain_ms.iter().sum()),
        paired_tokens_per_second: rate(produced, paired_ms),
        pair_steps: pair_ms.len(),
        plain_steps: plain_ms.len(),
        plain_step_ms,
        pair_step_ms,
        pair_extra_ms,
        all_equal: diverged.is_empty(),
        digest: stats::hex(stats::fnv1a(&digests)),
    };
    Ok((
        PairReport {
            prompts: runs,
            totals,
        },
        diverged,
    ))
}

pub fn write(path: &Path, report: &PairReport) -> Result<(), CliError> {
    let text = serde_json::to_string_pretty(report).map_err(CliError::ReportSerialize)?;
    fs::write(path, text).map_err(|source| CliError::ReportWrite {
        path: path.to_path_buf(),
        source,
    })
}

pub fn table(report: &PairReport) -> String {
    let ms = |stats: &Option<LatencyStats>| stats.as_ref().map_or(f64::NAN, |s| s.p50);
    let totals = &report.totals;
    let mut text = String::from("prompt  prompt_tok  gen_tok  plain_digest      equal\n");
    for (index, run) in report.prompts.iter().enumerate() {
        text.push_str(&format!(
            "{index:>6}  {:>10}  {:>7}  {}  {}\n",
            run.prompt_tokens, run.generated_tokens, run.plain_digest, run.equal
        ));
    }
    text.push_str(&format!(
        "pair_rows prompts={} plain_step_p50_ms={:.2} pair_step_p50_ms={:.2} pair_extra_ms={:.2} plain_tok/s={:.1} paired_tok/s={:.1} pair_steps={} all_equal={} token_digest={}",
        report.prompts.len(),
        ms(&totals.plain_step_ms),
        ms(&totals.pair_step_ms),
        totals.pair_extra_ms.unwrap_or(f64::NAN),
        totals.plain_tokens_per_second.unwrap_or(f64::NAN),
        totals.paired_tokens_per_second.unwrap_or(f64::NAN),
        totals.pair_steps,
        totals.all_equal,
        totals.digest
    ));
    text
}
