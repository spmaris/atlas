use atlas_core::{ExecutionContext, ExecutionTraceId, TokenId, TokenPosition};
use atlas_runtime::{GenerationStopReason, TokenExecution};

use crate::{
    bench::report::{Meta, Report, Run, SCHEMA, Summary},
    chat::session::{StepRecord, TurnStats},
};

pub fn step(token: u64, latency_nanoseconds: u128, storage_hits: u64) -> StepRecord {
    let mut summary = TokenExecution::new(ExecutionContext::new(
        ExecutionTraceId::new(0),
        TokenId::new(token),
        TokenPosition::new(0),
    ))
    .finish();
    summary.storage_hits = storage_hits;
    StepRecord {
        token,
        latency_nanoseconds,
        selected_logit_bits: 0,
        logits_digest: None,
        summary,
    }
}

pub fn turn(steps: Vec<StepRecord>, prompt_nanoseconds: u64) -> TurnStats {
    TurnStats {
        prompt_tokens: 4,
        reused_tokens: 0,
        generated_tokens: steps.len() as u64,
        stop_reason: GenerationStopReason::TokenLimit,
        prompt_nanoseconds,
        total_nanoseconds: 0,
        steps,
        generated_window: None,
    }
}

pub fn run(prompt_index: usize, ids: &[u64], latency_ms: u128) -> Run {
    let steps = ids
        .iter()
        .map(|id| step(*id, latency_ms * 1_000_000, 0))
        .collect();
    Run::from_turn(
        prompt_index,
        0,
        "prompt",
        "text".to_owned(),
        &turn(steps, 2_000_000),
        1,
    )
}

pub fn report(runs: Vec<Run>) -> Report {
    let summary = Summary::from_runs(&runs, 1);
    Report {
        schema: SCHEMA,
        meta: Meta {
            atlas_version: "0.0.0".to_owned(),
            backend: "cpu".to_owned(),
            numerics: "f32".to_owned(),
            summation: "sequential".to_owned(),
            arithmetic: "precise".to_owned(),
            device_name: "test".to_owned(),
            device_memory_bytes: 1,
            max_new_tokens: 4,
            repeats: 1,
            warmup_tokens: 1,
            prompt_source: "builtin".to_owned(),
        },
        required_weight_load_ms: 12.5,
        resident_weight_load_ms: 0.0,
        resident_weight_bytes: 0,
        logits_digests: true,
        runs,
        summary,
    }
}
