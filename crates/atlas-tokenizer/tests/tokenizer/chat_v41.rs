//! Compares prompts with those of the official DeepSeek-V4.1 `encoding.py`. The
//! ids need `ATLAS_DEEPSEEK_V41_ROOT`, a directory with the released
//! `tokenizer.json`.

use std::path::PathBuf;

use atlas_tokenizer::{
    ChatFeature, ChatFormat, ChatMessage, ChatRenderOptions, ChatRole, ChatTemplateError,
    END_OF_SENTENCE_TOKEN, PromptSegment, ReasoningEffort, ThinkingMode, Tokenizer, ToolCall,
    ToolDefinition, ToolDefinitionError, render_chat, render_chat_segments,
};
use serde::Deserialize;
use serde_json::Value;

use super::support::ok;

#[derive(Deserialize)]
struct Function {
    name: String,
    arguments: String,
    namespace: Option<String>,
}

#[derive(Deserialize)]
struct Call {
    id: Option<String>,
    namespace: Option<String>,
    function: Function,
}

#[derive(Deserialize)]
struct Message {
    role: String,
    content: String,
    reasoning_content: Option<String>,
    tool_call_id: Option<String>,
    #[serde(default)]
    tools: Vec<String>,
    #[serde(default)]
    tool_calls: Vec<Call>,
}

#[derive(Deserialize)]
struct Case {
    name: String,
    messages: Vec<Message>,
    thinking: bool,
    effort: Value,
    drop_thinking: bool,
    add_bos: bool,
    prompt: String,
    ids: Vec<u32>,
}

fn cases() -> Vec<Case> {
    let cases: Vec<Case> = ok(serde_json::from_str(include_str!("chat_v41_golden.json")));
    assert_eq!(cases.len(), 51);
    cases
}

fn message(source: Message) -> ChatMessage {
    match source.role.as_str() {
        "system" => {
            let tools = source.tools.iter();
            ChatMessage::system(source.content).with_tools(
                tools
                    .map(|tool| ok(ToolDefinition::from_json(tool)))
                    .collect(),
            )
        }
        "user" => ChatMessage::user(source.content),
        "assistant" => {
            let calls = source.tool_calls.into_iter().map(|call| ToolCall {
                id: call.id,
                namespace: call.namespace.or(call.function.namespace),
                name: call.function.name,
                arguments: call.function.arguments,
            });
            ChatMessage::assistant(source.content, source.reasoning_content)
                .with_tool_calls(calls.collect())
        }
        "tool" => ChatMessage::tool_result(source.content, source.tool_call_id),
        "latest_reminder" => ChatMessage::new(ChatRole::LatestReminder, source.content),
        other => panic!("role {other} is not in the fixture"),
    }
}

fn effort(value: &Value) -> Option<ReasoningEffort> {
    match (value.as_str(), value.as_u64()) {
        (Some("low"), _) => Some(ReasoningEffort::Low),
        (Some("high"), _) => Some(ReasoningEffort::High),
        (Some("max"), _) => Some(ReasoningEffort::Max),
        (_, Some(budget)) => Some(ReasoningEffort::Budget(ok(u8::try_from(budget)))),
        _ => None,
    }
}

fn v41(thinking_mode: ThinkingMode) -> ChatRenderOptions {
    ChatRenderOptions {
        format: ChatFormat::DeepSeekV41,
        thinking_mode,
        ..ChatRenderOptions::default()
    }
}

fn rendered(case: Case) -> Vec<PromptSegment> {
    let options = ChatRenderOptions {
        drop_thinking: case.drop_thinking,
        add_bos: case.add_bos,
        reasoning_effort: effort(&case.effort),
        ..v41(if case.thinking {
            ThinkingMode::Thinking
        } else {
            ThinkingMode::Chat
        })
    };
    let messages: Vec<ChatMessage> = case.messages.into_iter().map(message).collect();
    ok(render_chat_segments(&messages, &options))
}

#[test]
fn prompts_equal_the_official_encoder() {
    for case in cases() {
        let (name, expected) = (case.name.clone(), case.prompt.clone());
        let text: String = rendered(case)
            .iter()
            .map(|segment| segment.text().to_owned())
            .collect();
        assert_eq!(text, expected, "{name}");
    }
}

#[test]
#[ignore = "requires ATLAS_DEEPSEEK_V41_ROOT (the released DeepSeek-V4.1-Flash tokenizer.json)"]
fn prompt_ids_equal_the_official_encoder() {
    let root = match std::env::var_os("ATLAS_DEEPSEEK_V41_ROOT") {
        Some(root) => PathBuf::from(root),
        None => panic!("ATLAS_DEEPSEEK_V41_ROOT is not set"),
    };
    let tokenizer = ok(Tokenizer::from_file(&root.join("tokenizer.json")));
    for case in cases() {
        let (name, expected) = (case.name.clone(), case.ids.clone());
        let ids = ok(tokenizer.encode_segments(&rendered(case)));
        assert_eq!(ids, expected, "{name}");
    }
}

fn refusal(message: ChatMessage) -> ChatTemplateError {
    match render_chat(&[message], &v41(ThinkingMode::Chat)) {
        Err(error) => error,
        Ok(prompt) => panic!("rendered {prompt:?}"),
    }
}

#[test]
fn what_the_format_does_not_render_is_refused() {
    let unsupported = |feature| ChatTemplateError::UnsupportedFeature { feature };
    let tool = || ok(ToolDefinition::from_json(r#"{"function": {"name": "f"}}"#));
    let call = |namespace: Option<&str>, name: &str| ToolCall {
        id: None,
        namespace: namespace.map(str::to_owned),
        name: name.to_owned(),
        arguments: "{}".to_owned(),
    };
    for (message, expected) in [
        (
            ChatMessage::user("x").requesting(ChatFeature::ToolCalls),
            unsupported(ChatFeature::ToolCalls),
        ),
        (
            ChatMessage::user("x").with_tools(vec![tool()]),
            unsupported(ChatFeature::Tools),
        ),
        (
            ChatMessage::user("x").with_tool_calls(vec![call(None, "f")]),
            unsupported(ChatFeature::ToolCalls),
        ),
        (
            ChatMessage::new(ChatRole::Developer, "x"),
            ChatTemplateError::UnsupportedRole {
                role: ChatRole::Developer,
            },
        ),
        (
            ChatMessage::user("a <｜deepseek_image｜>"),
            ChatTemplateError::ImagePlaceholder,
        ),
        (
            ChatMessage::assistant("", None).with_tool_calls(vec![call(Some("a"), "b::f")]),
            ChatTemplateError::ToolNamespace {
                name: "b::f".to_owned(),
            },
        ),
        (
            ChatMessage::assistant("", None).with_tool_calls(vec![call(None, "a::b::f")]),
            ChatTemplateError::ToolNamespace {
                name: "a::b::f".to_owned(),
            },
        ),
    ] {
        assert_eq!(refusal(message), expected);
    }
    for budget in [0, 101] {
        let options = ChatRenderOptions {
            reasoning_effort: Some(ReasoningEffort::Budget(budget)),
            ..v41(ThinkingMode::Thinking)
        };
        assert_eq!(
            render_chat(&[ChatMessage::user("x")], &options),
            Err(ChatTemplateError::ReasoningBudget { budget })
        );
    }
}

#[test]
fn the_other_formats_still_refuse_tools() {
    let tool = ok(ToolDefinition::from_json(r#"{"function": {"name": "f"}}"#));
    let messages = [ChatMessage::system("s").with_tools(vec![tool])];
    for format in [ChatFormat::DeepSeekV4, ChatFormat::ChatMl] {
        let options = ChatRenderOptions {
            format,
            ..ChatRenderOptions::default()
        };
        assert_eq!(
            render_chat(&messages, &options),
            Err(ChatTemplateError::UnsupportedFeature {
                feature: ChatFeature::Tools
            })
        );
    }
}

#[test]
fn unusable_tool_definitions_are_refused() {
    let field = |text: &str| match ToolDefinition::from_json(text) {
        Err(ToolDefinitionError::Field { field }) => field,
        other => panic!("{text}: {other:?}"),
    };
    assert_eq!(field("[]"), "object");
    assert_eq!(field("{}"), "function");
    assert_eq!(field(r#"{"function": {}}"#), "name");
    assert_eq!(
        field(r#"{"function": {"name": "f"}, "namespace": 3}"#),
        "namespace"
    );
    for text in [
        "{",
        r#"{"function": {"name": "f", "x": 18446744073709551616}}"#,
    ] {
        assert!(matches!(
            ToolDefinition::from_json(text),
            Err(ToolDefinitionError::Json(_))
        ));
    }
    assert!(matches!(
        ToolDefinition::from_json(r#"{"function": {"name": "b::f"}, "namespace": "a"}"#),
        Err(ToolDefinitionError::Name(
            ChatTemplateError::ToolNamespace { .. }
        ))
    ));
}

#[test]
fn a_reply_ends_with_the_end_of_sentence_token() {
    assert_eq!(
        ChatFormat::DeepSeekV41.stop_tokens(),
        [END_OF_SENTENCE_TOKEN]
    );
}
