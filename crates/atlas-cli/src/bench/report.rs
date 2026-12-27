use serde::{Deserialize, Serialize};

use super::stats::{self, LatencyStats};
use crate::chat::session::{StepRecord, TurnStats};

/// Version of the report layout; `bench-compare` refuses to mix versions.
pub const SCHEMA: u32 = 1;

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
pub struct Report {
    pub schema: u32,
    pub meta: Meta,
    /// Start-up load of the required weights, outside every run's timing;
    /// reports written before it existed read as zero.
    #[serde(default)]
    pub required_weight_load_ms: f64,
    /// Start-up load of every routed expert group under a packed expert pack
    /// (zero otherwise), and the bytes it uploaded.
    #[serde(default)]
    pub resident_weight_load_ms: f64,
    #[serde(default)]
    pub resident_weight_bytes: u64,
    /// Whether every step carried the digest of its logits; reports written
    /// before the switch existed always did.
    #[serde(default = "digests_on")]
    pub logits_digests: bool,
    pub runs: Vec<Run>,
    pub summary: Summary,
}

fn digests_on() -> bool {
    true
}

fn sequential() -> String {
    "sequential".to_owned()
}

fn precise() -> String {
    "precise".to_owned()
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
pub struct Meta {
    pub atlas_version: String,
    pub backend: String,
    pub numerics: String,
    /// `sequential` or `parallel`; reports written before the field existed read as `sequential`.
    #[serde(default = "sequential")]
    pub summation: String,
    /// `precise` or `fast` linear kernels; reports written before the field
    /// existed read as `precise`.
    #[serde(default = "precise")]
    pub arithmetic: String,
    pub device_name: String,
    pub device_memory_bytes: u64,
    pub max_new_tokens: u64,
    pub repeats: u64,
    pub warmup_tokens: u64,
    pub prompt_source: String,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
pub struct Routing {
    pub storage_hits: f64,
    pub ram_hits: f64,
    pub vram_hits: f64,
    pub device_evictions: f64,
    pub host_evictions: f64,
    pub checkpoint_bytes: f64,
    pub h2d_bytes: f64,
    pub preparation_ms: f64,
    pub payload_read_ms: f64,
    pub payload_wait_ms: f64,
    #[serde(default)]
    pub device_allocation_ms: f64,
    pub h2d_copy_ms: f64,
    pub eviction_ms: f64,
    pub execution_ms: f64,
    pub synchronization_ms: f64,
    pub barrier_ms: f64,
    pub logits_readback_ms: f64,
    #[serde(default)]
    pub score_readback_ms: f64,
}

impl Routing {
    pub fn of(step: &StepRecord) -> Self {
        Self {
            storage_hits: step.summary.storage_hits as f64,
            ram_hits: step.summary.ram_hits as f64,
            vram_hits: step.summary.vram_hits as f64,
            device_evictions: step.summary.device_evictions as f64,
            host_evictions: step.summary.host_evictions as f64,
            checkpoint_bytes: step.summary.checkpoint_bytes as f64,
            h2d_bytes: step.summary.h2d_bytes as f64,
            preparation_ms: stats::nanoseconds_to_ms(step.summary.preparation_nanoseconds),
            payload_read_ms: stats::nanoseconds_to_ms(step.summary.payload_read_nanoseconds),
            payload_wait_ms: stats::nanoseconds_to_ms(step.summary.payload_wait_nanoseconds),
            device_allocation_ms: stats::nanoseconds_to_ms(
                step.summary.device_allocation_nanoseconds,
            ),
            h2d_copy_ms: stats::nanoseconds_to_ms(step.summary.h2d_copy_nanoseconds),
            eviction_ms: stats::nanoseconds_to_ms(step.summary.eviction_nanoseconds),
            execution_ms: stats::nanoseconds_to_ms(step.summary.execution_nanoseconds),
            synchronization_ms: stats::nanoseconds_to_ms(step.summary.synchronization_nanoseconds),
            barrier_ms: stats::nanoseconds_to_ms(step.summary.barrier_nanoseconds),
            logits_readback_ms: stats::nanoseconds_to_ms(step.summary.logits_readback_nanoseconds),
            score_readback_ms: stats::nanoseconds_to_ms(step.summary.score_readback_nanoseconds),
        }
    }

    pub fn mean(steps: &[StepRecord]) -> Option<Self> {
        if steps.is_empty() {
            return None;
        }
        let count = steps.len() as f64;
        let count_mean = |field: fn(&StepRecord) -> u64| {
            steps.iter().map(|step| field(step) as f64).sum::<f64>() / count
        };
        let time_mean = |field: fn(&StepRecord) -> u128| {
            steps
                .iter()
                .map(|step| stats::nanoseconds_to_ms(field(step)))
                .sum::<f64>()
                / count
        };
        Some(Self {
            storage_hits: count_mean(|step| step.summary.storage_hits),
            ram_hits: count_mean(|step| step.summary.ram_hits),
            vram_hits: count_mean(|step| step.summary.vram_hits),
            device_evictions: count_mean(|step| step.summary.device_evictions),
            host_evictions: count_mean(|step| step.summary.host_evictions),
            checkpoint_bytes: count_mean(|step| step.summary.checkpoint_bytes),
            h2d_bytes: count_mean(|step| step.summary.h2d_bytes),
            preparation_ms: time_mean(|step| step.summary.preparation_nanoseconds),
            payload_read_ms: time_mean(|step| step.summary.payload_read_nanoseconds),
            payload_wait_ms: time_mean(|step| step.summary.payload_wait_nanoseconds),
            device_allocation_ms: time_mean(|step| step.summary.device_allocation_nanoseconds),
            h2d_copy_ms: time_mean(|step| step.summary.h2d_copy_nanoseconds),
            eviction_ms: time_mean(|step| step.summary.eviction_nanoseconds),
            execution_ms: time_mean(|step| step.summary.execution_nanoseconds),
            synchronization_ms: time_mean(|step| step.summary.synchronization_nanoseconds),
            barrier_ms: time_mean(|step| step.summary.barrier_nanoseconds),
            logits_readback_ms: time_mean(|step| step.summary.logits_readback_nanoseconds),
            score_readback_ms: time_mean(|step| step.summary.score_readback_nanoseconds),
        })
    }
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
pub struct Run {
    pub prompt_index: usize,
    pub repeat: u64,
    pub prompt: String,
    pub prompt_tokens: u64,
    pub generated_tokens: u64,
    pub stop_reason: String,
    /// The prefill forwards whose logits were discarded (every prompt token but the last).
    pub prefill_ms: f64,
    /// Prefill plus the first step, whose forward is the last prompt token's.
    pub time_to_first_token_ms: Option<f64>,
    pub token_latency_ms: Option<LatencyStats>,
    pub warm_token_latency_ms: Option<LatencyStats>,
    pub tokens_per_second: Option<f64>,
    pub warm_tokens_per_second: Option<f64>,
    /// Milliseconds from the first generated token being reported to the last
    /// one, covering everything between (forward, pick, digest, observer, output).
    #[serde(default)]
    pub wall_decode_ms: Option<f64>,
    /// `generated_tokens - 1` over `wall_decode_ms`; `None` below two tokens.
    #[serde(default)]
    pub wall_tok_s: Option<f64>,
    /// FNV-1a 64 over the generated token ids as little-endian u64, hex.
    pub token_digest: String,
    /// FNV-1a 64 over the logits digests of all steps in order, hex. `None`
    /// unless every step has one: equal tokens do not show equal logits.
    #[serde(default)]
    pub logits_digest: Option<String>,
    pub text: String,
    pub token_ids: Vec<u64>,
    pub token_latencies_ms: Vec<f64>,
    pub routing_per_token: Option<Routing>,
    /// One entry per generated token, in step order (same indexing as token_latencies_ms).
    #[serde(default)]
    pub routing_series: Vec<Routing>,
}

/// The digest over the logits of every step, if each step has its own.
fn chained_logits_digest(turn: &TurnStats) -> Option<String> {
    let steps: Option<Vec<u64>> = turn.steps.iter().map(|step| step.logits_digest).collect();
    match steps {
        Some(digests) if !digests.is_empty() => Some(stats::hex(stats::fnv1a(&digests))),
        _ => None,
    }
}

/// Wall-clock decode window of a turn in milliseconds, when two or more
/// tokens were reported.
fn wall_window_ms(turn: &TurnStats) -> Option<f64> {
    let (first, last) = turn.generated_window?;
    if turn.generated_tokens < 2 {
        return None;
    }
    Some(last.saturating_duration_since(first).as_secs_f64() * 1000.0)
}

/// Tokens after the first per second over a window; `None` for an empty window.
pub fn wall_tokens_per_second(generated_tokens: u64, window_ms: f64) -> Option<f64> {
    if generated_tokens < 2 || window_ms <= 0.0 {
        return None;
    }
    Some((generated_tokens - 1) as f64 / (window_ms / 1000.0))
}

fn warm<T>(values: &[T], warmup: u64) -> &[T] {
    let start = usize::try_from(warmup).unwrap_or(usize::MAX);
    values.get(start..).unwrap_or(&[])
}

impl Run {
    pub fn from_turn(
        prompt_index: usize,
        repeat: u64,
        prompt: &str,
        text: String,
        turn: &TurnStats,
        warmup_tokens: u64,
    ) -> Self {
        let token_ids: Vec<u64> = turn.steps.iter().map(|step| step.token).collect();
        let token_latencies_ms: Vec<f64> = turn
            .steps
            .iter()
            .map(|step| stats::nanoseconds_to_ms(step.latency_nanoseconds))
            .collect();
        let prefill_ms = turn.prompt_nanoseconds as f64 / 1.0e6;
        let warm_latencies = warm(&token_latencies_ms, warmup_tokens);
        let wall_decode_ms = wall_window_ms(turn);
        Self {
            prompt_index,
            repeat,
            prompt: prompt.to_owned(),
            prompt_tokens: turn.prompt_tokens,
            generated_tokens: turn.generated_tokens,
            stop_reason: format!("{:?}", turn.stop_reason),
            prefill_ms,
            time_to_first_token_ms: token_latencies_ms.first().map(|first| prefill_ms + first),
            token_latency_ms: stats::latency_stats(&token_latencies_ms),
            warm_token_latency_ms: stats::latency_stats(warm_latencies),
            tokens_per_second: stats::tokens_per_second(&token_latencies_ms),
            warm_tokens_per_second: stats::tokens_per_second(warm_latencies),
            wall_decode_ms,
            wall_tok_s: wall_decode_ms
                .and_then(|window| wall_tokens_per_second(turn.generated_tokens, window)),
            token_digest: stats::hex(stats::fnv1a(&token_ids)),
            logits_digest: chained_logits_digest(turn),
            text,
            token_ids,
            token_latencies_ms,
            routing_per_token: Routing::mean(&turn.steps),
            routing_series: turn.steps.iter().map(Routing::of).collect(),
        }
    }
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
pub struct Summary {
    pub runs: usize,
    pub total_prompt_tokens: u64,
    pub total_generated_tokens: u64,
    pub mean_time_to_first_token_ms: Option<f64>,
    pub warm_token_latency_ms: Option<LatencyStats>,
    pub tokens_per_second: Option<f64>,
    pub warm_tokens_per_second: Option<f64>,
    /// Pooled over the runs: the sum of `generated_tokens - 1` over the sum of
    /// their wall decode windows.
    #[serde(default)]
    pub wall_tok_s: Option<f64>,
    /// FNV-1a 64 over the run token digests in order, hex. Token ids only.
    pub digest: String,
    /// The same over the runs' logits digests; `None` unless every run has one.
    #[serde(default)]
    pub logits_digest: Option<String>,
}

impl Summary {
    pub fn from_runs(runs: &[Run], warmup_tokens: u64) -> Self {
        let all: Vec<f64> = runs
            .iter()
            .flat_map(|run| run.token_latencies_ms.iter().copied())
            .collect();
        let pooled_warm: Vec<f64> = runs
            .iter()
            .flat_map(|run| warm(&run.token_latencies_ms, warmup_tokens).iter().copied())
            .collect();
        let first_tokens: Vec<f64> = runs
            .iter()
            .filter_map(|run| run.time_to_first_token_ms)
            .collect();
        let digests: Vec<u64> = runs
            .iter()
            .map(|run| u64::from_str_radix(&run.token_digest, 16).unwrap_or(0))
            .collect();
        let logits_digests: Option<Vec<u64>> = runs
            .iter()
            .map(|run| match &run.logits_digest {
                // A digest that does not parse counts as absent.
                Some(digest) => u64::from_str_radix(digest, 16).ok(),
                None => None,
            })
            .collect();
        let (wall_tokens, wall_ms) = runs
            .iter()
            .filter_map(|run| {
                let window = run.wall_decode_ms?;
                (window > 0.0).then_some((run.generated_tokens.saturating_sub(1), window))
            })
            .fold((0_u64, 0.0_f64), |(tokens, ms), (more, window)| {
                (tokens + more, ms + window)
            });
        Self {
            runs: runs.len(),
            total_prompt_tokens: runs.iter().map(|run| run.prompt_tokens).sum(),
            total_generated_tokens: runs.iter().map(|run| run.generated_tokens).sum(),
            mean_time_to_first_token_ms: if first_tokens.is_empty() {
                None
            } else {
                Some(first_tokens.iter().sum::<f64>() / first_tokens.len() as f64)
            },
            warm_token_latency_ms: stats::latency_stats(&pooled_warm),
            tokens_per_second: stats::tokens_per_second(&all),
            warm_tokens_per_second: stats::tokens_per_second(&pooled_warm),
            wall_tok_s: wall_tokens_per_second(wall_tokens.saturating_add(1), wall_ms),
            digest: stats::hex(stats::fnv1a(&digests)),
            logits_digest: match logits_digests {
                Some(digests) if !digests.is_empty() => Some(stats::hex(stats::fnv1a(&digests))),
                _ => None,
            },
        }
    }
}

fn cell(value: Option<f64>) -> String {
    match value {
        Some(value) => format!("{value:.2}"),
        None => "-".to_owned(),
    }
}

pub fn table(report: &Report) -> String {
    let mut text = format!(
        "summation: {}\narithmetic: {}\n",
        report.meta.summation, report.meta.arithmetic
    );
    text.push_str(
        "run  prompt  rep  prompt_tok  gen_tok  ttft_ms  warm_p50_ms  warm_p90_ms  tok/s  warm_tok/s  wall_tok/s  token_digest      logits_digest\n",
    );
    for (index, run) in report.runs.iter().enumerate() {
        let warm = run.warm_token_latency_ms.as_ref();
        text.push_str(&format!(
            "{index:<4} {:<7} {:<4} {:<11} {:<8} {:<8} {:<12} {:<12} {:<6} {:<11} {:<11} {:<17} {}\n",
            run.prompt_index,
            run.repeat,
            run.prompt_tokens,
            run.generated_tokens,
            cell(run.time_to_first_token_ms),
            cell(warm.map(|stats| stats.p50)),
            cell(warm.map(|stats| stats.p90)),
            cell(run.tokens_per_second),
            cell(run.warm_tokens_per_second),
            cell(run.wall_tok_s),
            run.token_digest,
            run.logits_digest.as_deref().unwrap_or("-"),
        ));
    }
    let summary = &report.summary;
    let warm = summary.warm_token_latency_ms.as_ref();
    text.push_str(&format!(
        "all  runs={} prompt_tok={} gen_tok={} ttft_ms={} warm_p50_ms={} warm_p90_ms={} warm_p99_ms={} tok/s={} wall_tok/s={} warm_tok/s={} logits_digests={} token_digest={}",
        summary.runs,
        summary.total_prompt_tokens,
        summary.total_generated_tokens,
        cell(summary.mean_time_to_first_token_ms),
        cell(warm.map(|stats| stats.p50)),
        cell(warm.map(|stats| stats.p90)),
        cell(warm.map(|stats| stats.p99)),
        cell(summary.tokens_per_second),
        cell(summary.wall_tok_s),
        cell(summary.warm_tokens_per_second),
        if report.logits_digests { "on" } else { "off" },
        summary.digest,
    ));
    if let Some(digest) = &summary.logits_digest {
        text.push_str(&format!(" logits_digest={digest}"));
    }
    text
}
