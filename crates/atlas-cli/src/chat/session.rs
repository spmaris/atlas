use std::{
    io::{BufRead, Write},
    time::Instant,
};

use atlas_core::{ExecutionTraceId, TokenId};
use atlas_runtime::{GenerationRequest, GenerationStopReason, TokenSelection, TokenSummary};
use atlas_tokenizer::{ChatRenderOptions, Tokenizer};

use super::{
    conversation::Conversation,
    stream::{TokenSink, TokenStream},
};
use crate::error::CliError;

#[derive(Clone, Debug)]
pub struct StepRecord {
    pub token: u64,
    pub latency_nanoseconds: u128,
    /// The bits of the selected token's logit.
    pub selected_logit_bits: u32,
    /// The digest of the full logits, when the request asked for it.
    pub logits_digest: Option<u64>,
    pub summary: TokenSummary,
}

#[derive(Clone, Debug)]
pub struct TurnStats {
    pub prompt_tokens: u64,
    /// Leading prompt tokens the retained sequence state already held.
    pub reused_tokens: u64,
    pub generated_tokens: u64,
    pub stop_reason: GenerationStopReason,
    pub prompt_nanoseconds: u64,
    pub total_nanoseconds: u128,
    pub steps: Vec<StepRecord>,
    /// When the first and the last generated token were reported to the
    /// observer; `None` when none was.
    pub generated_window: Option<(Instant, Instant)>,
}

impl TurnStats {
    /// Milliseconds per generated token over the time after the prompt prefill;
    /// `None` when nothing was generated.
    pub fn milliseconds_per_token(&self) -> Option<f64> {
        if self.generated_tokens == 0 {
            return None;
        }
        let decode = self
            .total_nanoseconds
            .saturating_sub(u128::from(self.prompt_nanoseconds));
        Some(decode as f64 / self.generated_tokens as f64 / 1.0e6)
    }
}

pub type GenerateFn<'a> =
    dyn FnMut(GenerationRequest, &mut dyn TokenSink) -> Result<TurnStats, CliError> + 'a;

pub struct Settings {
    pub system: Option<String>,
    pub prompt: Option<String>,
    pub max_new_tokens: u64,
    pub stop_token: u32,
    pub context_rows: u64,
    pub selection: TokenSelection,
    /// Whether every step carries the digest of its logits, which costs one
    /// digest of the full vocabulary per step; only the benchmarks compare them.
    pub logits_digests: bool,
    pub render: ChatRenderOptions,
}

pub struct Session<'a> {
    tokenizer: &'a Tokenizer,
    max_new_tokens: u64,
    stop_token: u32,
    context_rows: u64,
    selection: TokenSelection,
    logits_digests: bool,
    conversation: Conversation,
    turn: u64,
}

impl<'a> Session<'a> {
    pub fn new(settings: &Settings, tokenizer: &'a Tokenizer) -> Self {
        Self {
            tokenizer,
            max_new_tokens: settings.max_new_tokens,
            stop_token: settings.stop_token,
            context_rows: settings.context_rows,
            selection: settings.selection,
            logits_digests: settings.logits_digests,
            conversation: Conversation::with_options(
                settings.system.as_deref(),
                settings.render.clone(),
            ),
            turn: 0,
        }
    }

    /// A failed turn leaves the conversation as it was.
    pub fn turn(
        &mut self,
        generate: &mut GenerateFn<'_>,
        text: &str,
        output: &mut dyn Write,
    ) -> Result<TurnStats, CliError> {
        self.conversation.push_user(text);
        let result = self.generate_reply(generate, output);
        match result {
            Ok((stats, reply)) => {
                self.conversation.push_assistant(&reply);
                self.turn = self.turn.saturating_add(1);
                Ok(stats)
            }
            Err(error) => {
                self.conversation.discard_last();
                Err(error)
            }
        }
    }

    fn generate_reply(
        &self,
        generate: &mut GenerateFn<'_>,
        output: &mut dyn Write,
    ) -> Result<(TurnStats, String), CliError> {
        let prompt = match self.conversation.prompt_tokens(self.tokenizer) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        // The run needs `prompt + max_new - 1` rows in every cache.
        let needed = match u64::try_from(prompt.len())
            .ok()
            .and_then(|length| length.checked_add(self.max_new_tokens))
        {
            Some(total) => total.saturating_sub(1),
            None => u64::MAX,
        };
        if needed > self.context_rows {
            return Err(CliError::ContextTooLong {
                needed,
                available: self.context_rows,
            });
        }
        let request = GenerationRequest::from_prompt(
            ExecutionTraceId::new(self.turn),
            prompt,
            self.max_new_tokens,
        )
        .with_stop_token(TokenId::new(u64::from(self.stop_token)))
        .with_selection(self.selection)
        .with_logits_digests(self.logits_digests);
        let mut stream = TokenStream::new(self.tokenizer, self.stop_token, output);
        let outcome = generate(request, &mut stream);
        let reply = stream.finish();
        match (outcome, reply) {
            (Ok(stats), Ok(reply)) => Ok((stats, reply)),
            (Err(error), _) | (Ok(_), Err(error)) => Err(error),
        }
    }
}

/// Plain line chat: the one `--prompt` turn, or every non-empty input line
/// until end of input. The first failing turn ends the chat with its error.
pub fn run_plain(
    settings: &Settings,
    tokenizer: &Tokenizer,
    generate: &mut GenerateFn<'_>,
    input: &mut dyn BufRead,
    output: &mut dyn Write,
) -> Result<(), CliError> {
    let mut session = Session::new(settings, tokenizer);
    if let Some(prompt) = &settings.prompt {
        return plain_turn(&mut session, generate, prompt, output);
    }
    loop {
        let mut line = String::new();
        match input.read_line(&mut line) {
            Ok(0) => return Ok(()),
            Ok(_) => {}
            Err(source) => return Err(CliError::Input(source)),
        }
        let text = line.trim_end_matches(['\n', '\r']);
        if text.is_empty() {
            continue;
        }
        if let Err(error) = plain_turn(&mut session, generate, text, output) {
            return Err(error);
        }
    }
}

fn plain_turn(
    session: &mut Session<'_>,
    generate: &mut GenerateFn<'_>,
    text: &str,
    output: &mut dyn Write,
) -> Result<(), CliError> {
    let stats = match session.turn(generate, text, output) {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    if let Err(source) = output.write_all(b"\n").and_then(|()| output.flush()) {
        return Err(CliError::Output(source));
    }
    tracing::info!(
        prompt_tokens = stats.prompt_tokens,
        reused_tokens = stats.reused_tokens,
        generated_tokens = stats.generated_tokens,
        stop_reason = ?stats.stop_reason,
        prompt_ms = stats.prompt_nanoseconds as f64 / 1.0e6,
        ms_per_generated_token = stats.milliseconds_per_token(),
        "chat turn"
    );
    Ok(())
}
