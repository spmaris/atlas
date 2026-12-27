//! The measured batch of `bench --streams`: prompts read one stream at a
//! time, then decode steps of every running stream together.

use crate::chat::args::{arithmetic_of, resolved_summation, summation_of};
use std::{fs, path::Path, time::Instant};

use atlas_backend::ModelBackend;
use atlas_core::TokenId;
use atlas_runtime::Runtime;
use serde::Serialize;

use super::{
    stats::{self, LatencyStats},
    streams::Inputs,
    streams_alone::{self, Divergence},
};
use crate::error::CliError;

#[derive(Debug, Serialize)]
pub struct StreamRun {
    pub prompt_tokens: usize,
    pub token_ids: Vec<u64>,
    pub token_digest: String,
    pub alone_equal: Option<bool>,
    pub first_divergence: Option<usize>,
}

#[derive(Debug, Serialize)]
pub struct StreamsReport {
    pub streams: usize,
    pub summation: &'static str,
    pub arithmetic: &'static str,
    pub kv_cache_bytes: u64,
    pub prefill_ms: f64,
    pub decode_ms: f64,
    pub generated_tokens: usize,
    pub tokens_per_second: f64,
    /// Steps after the warmup that ran every stream.
    pub full_steps: usize,
    pub full_step_ms: Option<LatencyStats>,
    pub per_stream_tokens_per_second: Option<f64>,
    /// The first stream decoded alone afterwards, the same tokens; absent
    /// when the alone runs are skipped.
    pub alone_step_ms: Option<LatencyStats>,
    pub marginal_ms_per_extra_stream: Option<f64>,
    pub alone_equal: Option<bool>,
    pub peak_device_used_bytes: Option<u64>,
    pub digest: String,
    pub runs: Vec<StreamRun>,
}

/// The tokens of each stream, every step's width and milliseconds, and the
/// milliseconds the prompts took.
pub(super) type Decoded = (Vec<Vec<u64>>, Vec<(usize, f64)>, f64);

fn runtime_error(source: atlas_runtime::RuntimeError) -> CliError {
    CliError::Generation(source)
}

/// Decodes every prompt together until each stops; returns the tokens of
/// each stream and the latency of every step with the streams it ran.
pub(super) fn decode<B: ModelBackend>(
    runtime: &mut Runtime<B>,
    inputs: &Inputs<'_>,
    prompts: &[Vec<TokenId>],
    peak: &mut Option<u64>,
) -> Result<Decoded, CliError> {
    let count = prompts.len() as u64;
    let mut streams = runtime
        .new_qwen4_streams(count, inputs.context_rows)
        .map_err(runtime_error)?;
    let sample = |peak: &mut Option<u64>| {
        if let Some(used) = (inputs.used_memory)() {
            *peak = Some(peak.map_or(used, |seen| seen.max(used)));
        }
    };
    let result = (|| {
        let started = Instant::now();
        let mut next = Vec::with_capacity(prompts.len());
        for (slot, prompt) in prompts.iter().enumerate() {
            let (last, earlier) = prompt.split_last().ok_or(CliError::EmptyPromptSet {
                source_name: "rendered prompt".to_owned(),
            })?;
            runtime
                .read_qwen4_stream_prompt(&mut streams, slot, earlier)
                .map_err(runtime_error)?;
            next.push(*last);
        }
        let prefill_ms = stats::nanoseconds_to_ms(started.elapsed().as_nanos());
        sample(peak);
        let mut tokens = vec![Vec::new(); prompts.len()];
        let mut done = vec![false; prompts.len()];
        let mut steps = Vec::new();
        let stop = u64::from(inputs.stop_token);
        let limit = usize::try_from(inputs.args.max_new_tokens).unwrap_or(usize::MAX);
        loop {
            let batch: Vec<(usize, TokenId)> = (0..prompts.len())
                .filter(|slot| !done[*slot])
                .map(|slot| (slot, next[slot]))
                .collect();
            if batch.is_empty() {
                break;
            }
            let step = Instant::now();
            let chosen = runtime
                .run_qwen4_streams_greedy(&mut streams, &batch)
                .map_err(runtime_error)?;
            steps.push((
                batch.len(),
                stats::nanoseconds_to_ms(step.elapsed().as_nanos()),
            ));
            for ((slot, _), token) in batch.iter().zip(chosen) {
                tokens[*slot].push(token.value());
                next[*slot] = token;
                done[*slot] = token.value() == stop || tokens[*slot].len() >= limit;
            }
        }
        sample(peak);
        Ok((tokens, steps, prefill_ms))
    })();
    let released = runtime
        .release_qwen4_streams(streams)
        .map_err(runtime_error);
    let out = result?;
    released?;
    Ok(out)
}

/// Refuses a prompt whose decode would not fit the context.
pub(super) fn check_context(inputs: &Inputs<'_>) -> Result<(), CliError> {
    for prompt in &inputs.prompts {
        let needed = (prompt.len() as u64 + inputs.args.max_new_tokens).saturating_sub(1);
        if needed > inputs.context_rows {
            return Err(CliError::ContextTooLong {
                needed,
                available: inputs.context_rows,
            });
        }
    }
    Ok(())
}

pub fn run<B: ModelBackend>(
    runtime: &mut Runtime<B>,
    inputs: &Inputs<'_>,
    kv_cache_bytes: u64,
) -> Result<(StreamsReport, Vec<Divergence>), CliError> {
    let count = inputs.prompts.len();
    check_context(inputs)?;
    let mut peak = None;
    let (tokens, steps, prefill_ms) = decode(runtime, inputs, &inputs.prompts, &mut peak)?;
    let alone = if inputs.args.skip_alone_check {
        None
    } else {
        Some(streams_alone::check(runtime, inputs, &tokens)?)
    };
    let warmup = usize::try_from(inputs.args.warmup_tokens).unwrap_or(usize::MAX);
    let full: Vec<f64> = steps
        .iter()
        .skip(warmup)
        .filter(|(width, _)| *width == count)
        .map(|(_, ms)| *ms)
        .collect();
    let alone_ms: Vec<f64> = alone.as_ref().map_or_else(Vec::new, |alone| {
        alone
            .first_steps
            .iter()
            .skip(warmup)
            .map(|(_, ms)| *ms)
            .collect()
    });
    let full_step_ms = stats::latency_stats(&full);
    let alone_step_ms = stats::latency_stats(&alone_ms);
    let marginal = match (&full_step_ms, &alone_step_ms) {
        (Some(full), Some(alone)) if count > 1 => Some((full.p50 - alone.p50) / (count - 1) as f64),
        _ => None,
    };
    let decode_ms: f64 = steps.iter().map(|(_, ms)| ms).sum();
    let generated_tokens: usize = tokens.iter().map(Vec::len).sum();
    let runs: Vec<StreamRun> = inputs
        .prompts
        .iter()
        .zip(&tokens)
        .enumerate()
        .map(|(slot, (prompt, ids))| {
            let verdict = alone.as_ref().map(|alone| &alone.divergences[slot]);
            StreamRun {
                prompt_tokens: prompt.len(),
                token_digest: stats::hex(stats::fnv1a(ids)),
                token_ids: ids.clone(),
                alone_equal: verdict.map(Option::is_none),
                first_divergence: verdict.and_then(|found| found.as_ref().map(|d| d.index)),
            }
        })
        .collect();
    let digests: Vec<u64> = tokens.iter().map(|ids| stats::fnv1a(ids)).collect();
    let alone_equal = alone
        .as_ref()
        .map(|alone| alone.divergences.iter().all(Option::is_none));
    let divergences = alone.map_or_else(Vec::new, |alone| {
        alone.divergences.into_iter().flatten().collect()
    });
    let report = StreamsReport {
        streams: count,
        summation: super::summation_name(resolved_summation(
            arithmetic_of(inputs.args.precise),
            summation_of(inputs.args.parallel_sum),
            runtime.plan().holds_packed_experts(),
        )),
        arithmetic: super::arithmetic_name(arithmetic_of(inputs.args.precise)),
        kv_cache_bytes,
        prefill_ms,
        decode_ms,
        generated_tokens,
        tokens_per_second: generated_tokens as f64 / (decode_ms / 1000.0),
        full_steps: full.len(),
        per_stream_tokens_per_second: full_step_ms.as_ref().map(|s| 1000.0 / s.p50),
        full_step_ms,
        alone_step_ms,
        marginal_ms_per_extra_stream: marginal,
        alone_equal,
        peak_device_used_bytes: peak,
        digest: stats::hex(stats::fnv1a(&digests)),
        runs,
    };
    Ok((report, divergences))
}

pub fn write(path: &Path, report: &StreamsReport) -> Result<(), CliError> {
    let text = serde_json::to_string_pretty(report).map_err(CliError::ReportSerialize)?;
    fs::write(path, text).map_err(|source| CliError::ReportWrite {
        path: path.to_path_buf(),
        source,
    })
}

pub fn table(report: &StreamsReport) -> String {
    let ms = |stats: &Option<LatencyStats>| stats.as_ref().map_or(f64::NAN, |s| s.p50);
    let mut text = String::from("stream  prompt_tok  gen_tok  token_digest\n");
    for (slot, run) in report.runs.iter().enumerate() {
        text.push_str(&format!(
            "{slot:>6}  {:>10}  {:>7}  {}\n",
            run.prompt_tokens,
            run.token_ids.len(),
            run.token_digest
        ));
    }
    text.push_str(&format!(
        "streams={} gen_tok={} tok/s={:.1} per_stream_tok/s={:.1} full_step_p50_ms={:.2} full_steps={} alone_step_p50_ms={:.2} marginal_ms={:.2} alone_equal={} peak_used_bytes={} prefill_ms={:.0} token_digest={}",
        report.streams,
        report.generated_tokens,
        report.tokens_per_second,
        report.per_stream_tokens_per_second.unwrap_or(f64::NAN),
        ms(&report.full_step_ms),
        report.full_steps,
        ms(&report.alone_step_ms),
        report.marginal_ms_per_extra_stream.unwrap_or(f64::NAN),
        report.alone_equal.map_or("skipped".to_owned(), |equal| equal.to_string()),
        report.peak_device_used_bytes.unwrap_or(0),
        report.prefill_ms,
        report.digest
    ));
    text
}
