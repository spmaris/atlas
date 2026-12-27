//! `ChatML` prompts of every reasoning effort, against `Qwen4ChatEncoder`
//! with its default of keeping the reasoning of earlier turns.

use std::path::PathBuf;

use atlas_tokenizer::{
    ChatFeature, ChatFormat, ChatMessage, ChatRenderOptions, ChatTemplateError, PromptSegment,
    ReasoningEffort, ThinkingMode, ToolCall, ToolDefinition, render_chat, render_chat_segments,
};
use serde::Deserialize;
use serde_json::Value;

use super::support::ok;

#[derive(Deserialize)]
struct Case {
    name: String,
    effort: String,
    messages: Vec<Value>,
    tools: Vec<String>,
    prompt: String,
    pieces: Vec<(String, bool)>,
}

fn options(mode: ThinkingMode, effort: Option<ReasoningEffort>) -> ChatRenderOptions {
    ChatRenderOptions {
        format: ChatFormat::ChatMl,
        thinking_mode: mode,
        drop_thinking: false,
        reasoning_effort: effort,
        ..ChatRenderOptions::default()
    }
}

fn level(name: &str) -> ChatRenderOptions {
    let thinking = |effort| options(ThinkingMode::Thinking, Some(effort));
    match name {
        "off" => options(ThinkingMode::Chat, None),
        "low" => thinking(ReasoningEffort::Low),
        "high" => thinking(ReasoningEffort::High),
        "xhigh" => thinking(ReasoningEffort::XHigh),
        other => panic!("fixture effort {other:?} is not known"),
    }
}

fn message(value: &Value) -> ChatMessage {
    let text = |value: &Value| value.as_str().unwrap_or_default().to_owned();
    let content = text(&value["content"]);
    match value["role"].as_str() {
        Some("system") => ChatMessage::system(content),
        Some("user") => ChatMessage::user(content),
        Some("tool") => ChatMessage::tool_result(content, Some(text(&value["tool_call_id"]))),
        Some("assistant") => {
            let reasoning = value["reasoning_content"]
                .as_str()
                .or(value["reasoning"].as_str())
                .map(str::to_owned);
            let calls = value["tool_calls"].as_array().cloned().unwrap_or_default();
            let call = |call: Value| ToolCall {
                id: Some(text(&call["id"])),
                namespace: None,
                name: text(&call["function"]["name"]),
                arguments: text(&call["function"]["arguments"]),
            };
            ChatMessage::assistant(content, reasoning)
                .with_tool_calls(calls.into_iter().map(call).collect())
        }
        other => panic!("fixture role {other:?} is not supported"),
    }
}

/// Neighbouring pieces of one kind, joined.
fn joined(pieces: impl IntoIterator<Item = (String, bool)>) -> Vec<(String, bool)> {
    let mut joined: Vec<(String, bool)> = Vec::new();
    for (text, special) in pieces {
        match joined.last_mut() {
            Some(last) if last.1 == special => last.0.push_str(&text),
            _ => joined.push((text, special)),
        }
    }
    joined
}

#[test]
fn every_effort_renders_as_the_encoder_renders_it() {
    let path =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/tokenizer/qwen_thinking_golden.json");
    let cases: Vec<Case> = ok(serde_json::from_slice(&ok(std::fs::read(path))));
    assert_eq!(cases.len(), 28);
    for case in cases {
        let mut messages: Vec<ChatMessage> = case.messages.iter().map(message).collect();
        let tools: Vec<ToolDefinition> = case
            .tools
            .iter()
            .map(|tool| ok(ToolDefinition::from_json(tool)))
            .collect();
        if let Some(first) = messages.first_mut() {
            *first = first.clone().with_tools(tools);
        }
        let options = level(&case.effort);
        assert_eq!(
            ok(render_chat(&messages, &options)),
            case.prompt,
            "{}",
            case.name
        );
        let segments = ok(render_chat_segments(&messages, &options));
        let pieces: Vec<(String, bool)> = segments
            .iter()
            .filter(|segment| **segment != PromptSegment::Boundary)
            .map(|segment| {
                let special = matches!(segment, PromptSegment::Template(_));
                (segment.text().to_owned(), special)
            })
            .collect();
        // Only a conversation with tools is tokenised piece by piece.
        match segments.contains(&PromptSegment::Boundary) {
            true => assert_eq!(pieces, case.pieces, "{}", case.name),
            false => assert_eq!(pieces, joined(case.pieces), "{}", case.name),
        }
    }
}

#[test]
fn an_effort_a_format_cannot_express_is_refused() {
    let refused = Err(ChatTemplateError::UnsupportedFeature {
        feature: ChatFeature::ReasoningEffort,
    });
    let messages = [ChatMessage::user("x")];
    for (mode, effort) in [
        (ThinkingMode::Thinking, Some(ReasoningEffort::Max)),
        (ThinkingMode::Thinking, Some(ReasoningEffort::Budget(50))),
        (ThinkingMode::Chat, Some(ReasoningEffort::Low)),
        (ThinkingMode::Chat, Some(ReasoningEffort::XHigh)),
    ] {
        assert_eq!(render_chat(&messages, &options(mode, effort)), refused);
    }
    let v41 = ChatRenderOptions {
        format: ChatFormat::DeepSeekV41,
        reasoning_effort: Some(ReasoningEffort::XHigh),
        ..ChatRenderOptions::default()
    };
    assert_eq!(render_chat(&messages, &v41), refused);
}
