use std::io::Cursor;

use atlas_runtime::{GenerationControl, GenerationRequest, GenerationStopReason, TokenSelection};
use atlas_tokenizer::ChatRenderOptions;

use super::support::{STOP, ok, tokenizer};
use crate::{
    chat::{
        session::{Settings, TurnStats, run_plain},
        stream::TokenSink,
    },
    error::CliError,
};

fn settings(prompt: Option<&str>) -> Settings {
    Settings {
        system: None,
        prompt: prompt.map(str::to_owned),
        max_new_tokens: 8,
        stop_token: STOP,
        context_rows: 4096,
        selection: TokenSelection::Greedy,
        logits_digests: false,
        render: ChatRenderOptions::default(),
    }
}

fn answer(request: &GenerationRequest, sink: &mut dyn TokenSink) -> TurnStats {
    for byte in b"ok" {
        assert!(matches!(
            sink.accept(u64::from(*byte)),
            GenerationControl::Continue
        ));
    }
    let _ = sink.accept(u64::from(STOP));
    TurnStats {
        prompt_tokens: request.prompt().len() as u64,
        reused_tokens: 0,
        generated_tokens: 3,
        stop_reason: GenerationStopReason::StopToken,
        prompt_nanoseconds: 0,
        total_nanoseconds: 3_000_000,
        steps: Vec::new(),
        generated_window: None,
    }
}

#[test]
fn prompt_mode_runs_exactly_one_turn_and_ignores_the_input() {
    let tokenizer = tokenizer();
    let mut calls = 0;
    let mut stops = Vec::new();
    let mut generate = |request: GenerationRequest, sink: &mut dyn TokenSink| {
        calls += 1;
        stops.push(request.stop_token());
        Ok(answer(&request, sink))
    };
    let mut input = Cursor::new(b"ignored\n".to_vec());
    let mut output = Vec::new();
    ok(run_plain(
        &settings(Some("2+2?")),
        &tokenizer,
        &mut generate,
        &mut input,
        &mut output,
    ));
    assert_eq!(calls, 1);
    assert_eq!(output, b"ok\n");
    assert_eq!(stops, [Some(atlas_core::TokenId::new(u64::from(STOP)))]);
}

#[test]
fn interactive_mode_answers_each_line_and_ends_at_end_of_input() {
    let tokenizer = tokenizer();
    let mut prompts = Vec::new();
    let mut generate = |request: GenerationRequest, sink: &mut dyn TokenSink| {
        prompts.push(request.prompt().len());
        Ok(answer(&request, sink))
    };
    let mut input = Cursor::new(b"first\n\nsecond\r\n".to_vec());
    let mut output = Vec::new();
    ok(run_plain(
        &settings(None),
        &tokenizer,
        &mut generate,
        &mut input,
        &mut output,
    ));
    assert_eq!(output, b"ok\nok\n");
    assert_eq!(prompts.len(), 2);
    assert!(prompts[1] > prompts[0]);
}

#[test]
fn a_generation_error_ends_the_chat_with_that_error() {
    let tokenizer = tokenizer();
    let mut generate =
        |_: GenerationRequest, _: &mut dyn TokenSink| Err(CliError::MissingStopToken);
    let mut input = Cursor::new(b"first\nsecond\n".to_vec());
    let mut output = Vec::new();
    let result = run_plain(
        &settings(None),
        &tokenizer,
        &mut generate,
        &mut input,
        &mut output,
    );
    assert!(matches!(result, Err(CliError::MissingStopToken)));
    assert!(output.is_empty());
}

#[test]
fn a_conversation_longer_than_the_cache_is_refused_before_generating() {
    let tokenizer = tokenizer();
    let mut calls = 0;
    let mut generate = |request: GenerationRequest, sink: &mut dyn TokenSink| {
        calls += 1;
        Ok(answer(&request, sink))
    };
    let mut small = settings(Some("hello"));
    small.context_rows = 8;
    let mut input = Cursor::new(Vec::new());
    let mut output = Vec::new();
    let result = run_plain(&small, &tokenizer, &mut generate, &mut input, &mut output);
    assert!(matches!(result, Err(CliError::ContextTooLong { .. })));
    assert_eq!(calls, 0);
}

#[test]
fn milliseconds_per_token_counts_only_the_time_after_the_prompt() {
    let stats = TurnStats {
        prompt_tokens: 5,
        reused_tokens: 0,
        generated_tokens: 4,
        stop_reason: GenerationStopReason::TokenLimit,
        prompt_nanoseconds: 2_000_000,
        total_nanoseconds: 10_000_000,
        steps: Vec::new(),
        generated_window: None,
    };
    assert_eq!(stats.milliseconds_per_token(), Some(2.0));
    let none = TurnStats {
        generated_tokens: 0,
        ..stats
    };
    assert_eq!(none.milliseconds_per_token(), None);
}

#[test]
fn every_request_carries_the_chat_selection() {
    let tokenizer = tokenizer();
    let selection =
        TokenSelection::Sample(ok(atlas_runtime::SamplingConfig::new(0.5, None, None, 3)));
    let mut settings = settings(Some("hi"));
    settings.selection = selection;
    let mut seen = Vec::new();
    let mut generate = |request: GenerationRequest, sink: &mut dyn TokenSink| {
        seen.push(request.selection());
        Ok(answer(&request, sink))
    };
    let mut input = Cursor::new(Vec::new());
    let mut output = Vec::new();
    ok(run_plain(
        &settings,
        &tokenizer,
        &mut generate,
        &mut input,
        &mut output,
    ));
    assert_eq!(seen, [selection]);
}
