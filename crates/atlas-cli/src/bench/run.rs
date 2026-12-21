use atlas_runtime::TokenSelection;
use atlas_tokenizer::{ChatRenderOptions, Tokenizer};

use super::{
    args::BenchArgs,
    report::Run,
    transient::{StepFingerprint, TransientCheck},
};
use crate::{
    chat::{
        capacity,
        session::{GenerateFn, Session, Settings},
    },
    error::CliError,
};

pub fn settings(args: &BenchArgs, stop_token: u32) -> Settings {
    Settings {
        system: None,
        prompt: None,
        max_new_tokens: args.max_new_tokens,
        stop_token,
        context_rows: capacity::CONTEXT_ROWS,
        selection: TokenSelection::Greedy,
        logits_digests: !args.no_logits_digest,
        render: ChatRenderOptions::default(),
    }
}

/// Runs every prompt `repeats` times, sweep after sweep so a repeat never
/// follows itself. Each run is a fresh single-turn [`Session`]; the runtime
/// builds and evicts its KV caches per request, so runs share no position
/// state. The first failing run ends the benchmark with its error.
pub fn run_prompts(
    settings: &Settings,
    tokenizer: &Tokenizer,
    generate: &mut GenerateFn<'_>,
    prompts: &[String],
    repeats: u64,
    warmup_tokens: u64,
    mut check: Option<&mut TransientCheck>,
) -> Result<Vec<Run>, CliError> {
    let mut runs = Vec::new();
    for repeat in 0..repeats {
        for (index, prompt) in prompts.iter().enumerate() {
            let mut session = Session::new(settings, tokenizer);
            let mut sink = Vec::new();
            let stats = match session.turn(generate, prompt, &mut sink) {
                Ok(value) => value,
                Err(error) => return Err(error),
            };
            if let Some(check) = check.as_deref_mut() {
                let steps = stats.steps.iter().map(StepFingerprint::of_record).collect();
                check.check("plain", (index, repeat), steps);
            }
            let text = String::from_utf8_lossy(&sink).into_owned();
            tracing::info!(
                prompt_index = index,
                repeat,
                generated_tokens = stats.generated_tokens,
                "bench run"
            );
            runs.push(Run::from_turn(
                index,
                repeat,
                prompt,
                text,
                &stats,
                warmup_tokens,
            ));
        }
    }
    Ok(runs)
}
