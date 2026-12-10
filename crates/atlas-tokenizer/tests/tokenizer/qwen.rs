//! Fixtures come from Hugging Face `tokenizers` and the checkpoint's
//! `encoding_qwen4.py`. The ignored tests need the real Qwen4 `tokenizer.json`:
//! `ATLAS_QWEN4_TOKENIZER`, or `models/Qwen4-35B-A3B-OBLITERATED/tokenizer-compat/`
//! in the workspace root.

use std::{path::PathBuf, time::Instant};

use atlas_tokenizer::{
    ChatFormat, ChatMessage, ChatRenderOptions, ChatRole, ThinkingMode, Tokenizer, render_chat,
};
use serde::Deserialize;

use super::support::ok;

#[derive(Deserialize)]
struct EncodeCase {
    name: String,
    text: String,
    ids: Vec<u32>,
    decoded: String,
    decoded_skip_special: String,
}

#[derive(Deserialize)]
struct EncodeFixture {
    vocabulary_size: usize,
    encode_cases: Vec<EncodeCase>,
}

#[derive(Deserialize)]
struct CaseMessage {
    role: String,
    content: String,
    reasoning: Option<String>,
}

#[derive(Deserialize)]
struct ChatCase {
    name: String,
    messages: Vec<CaseMessage>,
    thinking_mode: String,
    drop_thinking: bool,
    expected: String,
    ids: Vec<u32>,
}

#[derive(Deserialize)]
struct ChatFixture {
    cases: Vec<ChatCase>,
}

fn fixture<T: for<'a> Deserialize<'a>>(name: &str) -> T {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/tokenizer")
        .join(name);
    ok(serde_json::from_slice(&ok(std::fs::read(path))))
}

fn real_tokenizer() -> Tokenizer {
    let path = match std::env::var_os("ATLAS_QWEN4_TOKENIZER") {
        Some(path) => PathBuf::from(path),
        None => PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../models/Qwen4-35B-A3B-OBLITERATED/tokenizer-compat/tokenizer.json"),
    };
    ok(Tokenizer::from_file(&path))
}

fn render_case(case: &ChatCase) -> String {
    let messages: Vec<ChatMessage> = case
        .messages
        .iter()
        .map(|message| match message.role.as_str() {
            "system" => ChatMessage::system(message.content.clone()),
            "user" => ChatMessage::user(message.content.clone()),
            "assistant" => {
                ChatMessage::assistant(message.content.clone(), message.reasoning.clone())
            }
            "developer" => ChatMessage::new(ChatRole::Developer, message.content.clone()),
            other => panic!("fixture role {other} is not supported"),
        })
        .collect();
    let options = ChatRenderOptions {
        format: ChatFormat::ChatMl,
        thinking_mode: match case.thinking_mode.as_str() {
            "chat" => ThinkingMode::Chat,
            "thinking" => ThinkingMode::Thinking,
            other => panic!("fixture thinking mode {other} is not supported"),
        },
        drop_thinking: case.drop_thinking,
        ..ChatRenderOptions::default()
    };
    ok(render_chat(&messages, &options))
}

#[test]
fn chat_fixture_renders_exactly() {
    let fixture: ChatFixture = fixture("qwen_chat_golden.json");
    assert!(fixture.cases.len() >= 40, "fixture has too few cases");
    let failures: Vec<&str> = fixture
        .cases
        .iter()
        .filter(|case| render_case(case) != case.expected)
        .map(|case| case.name.as_str())
        .collect();
    assert!(failures.is_empty(), "render differs: {failures:?}");
}

#[test]
#[ignore = "requires the local Qwen4 tokenizer.json"]
fn encode_and_decode_match_hugging_face() {
    let tokenizer = real_tokenizer();
    let fixture: EncodeFixture = fixture("qwen_golden.json");
    assert!(fixture.encode_cases.len() >= 40);
    assert_eq!(tokenizer.vocabulary_size(), fixture.vocabulary_size);
    let mut failures = Vec::new();
    for case in &fixture.encode_cases {
        let ids = ok(tokenizer.encode(&case.text));
        let plain = ok(tokenizer.decode(&case.ids, false));
        let skipped = ok(tokenizer.decode(&case.ids, true));
        if ids != case.ids || plain != case.decoded || skipped != case.decoded_skip_special {
            failures.push(case.name.clone());
        }
        assert_eq!(plain, case.text, "{} does not round-trip", case.name);
    }
    assert!(failures.is_empty(), "cases differ: {failures:?}");
}

#[test]
#[ignore = "requires the local Qwen4 tokenizer.json"]
fn chat_ids_match_hugging_face() {
    let tokenizer = real_tokenizer();
    let fixture: ChatFixture = fixture("qwen_chat_golden.json");
    let failures: Vec<&str> = fixture
        .cases
        .iter()
        .filter(|case| ok(tokenizer.encode(&render_case(case))) != case.ids)
        .map(|case| case.name.as_str())
        .collect();
    assert!(failures.is_empty(), "ids differ: {failures:?}");
}

/// Timing report, not a correctness check. Run with `--nocapture`.
#[test]
#[ignore = "requires the local Qwen4 tokenizer.json; prints timings"]
fn report_load_time_and_encode_throughput() {
    let started = Instant::now();
    let tokenizer = real_tokenizer();
    let load = started.elapsed();
    let fixture: EncodeFixture = fixture("qwen_golden.json");
    let mut text = String::new();
    while text.len() < 10_000 {
        for case in &fixture.encode_cases {
            text.push_str(&case.text);
            text.push('\n');
        }
    }
    let started = Instant::now();
    let rounds = 100usize;
    let mut tokens = 0usize;
    for _ in 0..rounds {
        tokens += ok(tokenizer.encode(&text)).len();
    }
    let elapsed = started.elapsed().as_secs_f64();
    eprintln!(
        "load {load:?}; {} bytes x {rounds}: {:.2} MB/s, {:.0} tokens/s",
        text.len(),
        (text.len() * rounds) as f64 / 1.0e6 / elapsed,
        tokens as f64 / elapsed
    );
}
