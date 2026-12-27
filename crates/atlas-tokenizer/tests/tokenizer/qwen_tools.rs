//! ChatML prompts with tools, against `Qwen4ChatEncoder`: its text, and in
//! the ignored test its ids, each piece tokenised by itself.

use std::path::PathBuf;

use atlas_tokenizer::{
    ChatFeature, ChatFormat, ChatMessage, ChatRenderOptions, ChatRole, ChatTemplateError,
    PromptSegment, ThinkingMode, Tokenizer, ToolCall, ToolDefinition, render_chat,
    render_chat_segments,
};
use serde::Deserialize;
use serde_json::Value;

use super::support::ok;

#[derive(Deserialize)]
struct Case {
    name: String,
    messages: Vec<Value>,
    tools: Vec<String>,
    thinking: bool,
    drop_thinking: bool,
    prompt: String,
    ids: Vec<u32>,
    /// The encoder's pieces, each with whether it may hold control tokens.
    pieces: Vec<(String, bool)>,
}

fn cases() -> Vec<Case> {
    let path =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/tokenizer/qwen_tools_golden.json");
    ok(serde_json::from_slice(&ok(std::fs::read(path))))
}

fn text(value: &Value) -> String {
    match value {
        Value::String(text) => text.clone(),
        Value::Array(parts) => parts.iter().map(|part| text(&part["text"])).collect(),
        _ => String::new(),
    }
}

fn message(value: &Value) -> ChatMessage {
    let content = text(&value["content"]);
    match value["role"].as_str() {
        Some("system") => ChatMessage::system(content),
        Some("user") => ChatMessage::user(content),
        Some("tool") => {
            let id = value["tool_call_id"].as_str().map(str::to_owned);
            ChatMessage::tool_result(content, id)
        }
        Some("assistant") => {
            let reasoning = value["reasoning_content"].as_str().map(str::to_owned);
            let calls = value["tool_calls"].as_array().cloned().unwrap_or_default();
            let call = |call: Value| ToolCall {
                id: call["id"].as_str().map(str::to_owned),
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

fn conversation(case: &Case) -> (Vec<ChatMessage>, ChatRenderOptions) {
    let mut messages: Vec<ChatMessage> = case.messages.iter().map(message).collect();
    let tools: Vec<ToolDefinition> = case
        .tools
        .iter()
        .map(|tool| ok(ToolDefinition::from_json(tool)))
        .collect();
    if let Some(first) = messages.first_mut() {
        *first = first.clone().with_tools(tools);
    }
    let options = ChatRenderOptions {
        format: ChatFormat::ChatMl,
        thinking_mode: match case.thinking {
            true => ThinkingMode::Thinking,
            false => ThinkingMode::Chat,
        },
        drop_thinking: case.drop_thinking,
        ..ChatRenderOptions::default()
    };
    (messages, options)
}

#[test]
fn tool_prompts_render_as_the_encoder_renders_them() {
    let cases = cases();
    assert!(cases.len() >= 20, "fixture has too few cases");
    for case in &cases {
        let (messages, options) = conversation(case);
        assert_eq!(
            ok(render_chat(&messages, &options)),
            case.prompt,
            "{}",
            case.name
        );
    }
}

/// Text of a user, a tool or a call must never become control tokens, and the
/// ids are the encoder's only if the pieces end where its own do.
#[test]
fn tool_prompts_split_into_the_encoders_pieces() {
    for case in &cases() {
        let (messages, options) = conversation(case);
        let segments = ok(render_chat_segments(&messages, &options));
        let pieces: Vec<(String, bool)> = segments
            .split(|segment| *segment == PromptSegment::Boundary)
            .filter(|piece| !piece.is_empty())
            .map(|piece| {
                assert_eq!(piece.len(), 1, "{}: {piece:?}", case.name);
                let special = matches!(piece[0], PromptSegment::Template(_));
                (piece[0].text().to_owned(), special)
            })
            .collect();
        assert_eq!(pieces, case.pieces, "{}", case.name);
    }
}

#[test]
#[ignore = "requires the local Qwen4 tokenizer.json"]
fn tool_prompt_ids_match_the_encoder() {
    let path = match std::env::var_os("ATLAS_QWEN4_TOKENIZER") {
        Some(path) => PathBuf::from(path),
        None => PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../models/Qwen4-35B-A3B-OBLITERATED/tokenizer-compat/tokenizer.json"),
    };
    let tokenizer = ok(Tokenizer::from_file(&path));
    for case in &cases() {
        let (messages, options) = conversation(case);
        let segments = ok(render_chat_segments(&messages, &options));
        assert_eq!(
            ok(tokenizer.encode_segments(&segments)),
            case.ids,
            "{}",
            case.name
        );
        eprintln!("{}: {} tokens", case.name, case.ids.len());
    }
}

#[test]
fn what_the_encoder_would_refuse_is_refused() {
    let options = ChatRenderOptions {
        format: ChatFormat::ChatMl,
        ..ChatRenderOptions::default()
    };
    let call = ToolCall {
        id: Some("c".to_owned()),
        namespace: None,
        name: "f".to_owned(),
        arguments: String::new(),
    };
    for arguments in ["not json", "3", "[1]", "\"{}\""] {
        let call = ToolCall {
            arguments: arguments.to_owned(),
            ..call.clone()
        };
        let turn = ChatMessage::assistant("", None).with_tool_calls(vec![call]);
        assert_eq!(
            render_chat(&[turn], &options),
            Err(ChatTemplateError::ToolArguments {
                name: "f".to_owned()
            }),
            "{arguments}"
        );
    }
    assert_eq!(
        render_chat(
            &[ChatMessage::user("x").with_tool_calls(vec![call])],
            &options
        ),
        Err(ChatTemplateError::UnsupportedFeature {
            feature: ChatFeature::ToolCalls
        })
    );
    assert_eq!(
        render_chat(&[ChatMessage::new(ChatRole::LatestReminder, "x")], &options),
        Err(ChatTemplateError::UnsupportedRole {
            role: ChatRole::LatestReminder
        })
    );
}
