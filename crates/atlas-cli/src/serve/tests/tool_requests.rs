use atlas_tokenizer::{ChatFormat, ChatMessage, ToolCall};
use serde_json::{Value, json};

use crate::serve::request::{ChatRequest, parse};

fn parsed(body: &Value) -> ChatRequest {
    match parse(body.to_string().as_bytes(), "model-a", ChatFormat::ChatMl) {
        Ok(value) => value,
        Err(error) => panic!("{body} was refused: {error:?}"),
    }
}

fn refused(body: &Value, format: ChatFormat) -> (Option<&'static str>, String) {
    match parse(body.to_string().as_bytes(), "model-a", format) {
        Ok(value) => panic!("{body} was accepted: {value:?}"),
        Err(error) => {
            assert_eq!(error.status, 400);
            (error.param, error.message)
        }
    }
}

fn tool() -> Value {
    json!({"type": "function", "function": {"name": "read", "parameters": {}}})
}

fn call() -> Value {
    json!({"id": "c1", "type": "function", "function": {"name": "read", "arguments": "{}"}})
}

fn turn(extra: &Value) -> Value {
    let mut body = json!({
        "tools": [tool()],
        "messages": [
            {"role": "user", "content": "read it"},
            {"role": "assistant", "content": null, "tool_calls": [call()],
             "reasoning_content": "hm"},
            {"role": "tool", "tool_call_id": "c1", "content": [{"type": "text", "text": "al"},
                                                             {"type": "text", "text": "pha"}]},
        ],
    });
    if let (Value::Object(map), Value::Object(more)) = (&mut body, extra) {
        map.extend(more.clone());
    }
    body
}

#[test]
fn a_tool_turn_maps_to_chat_messages() {
    let request = parsed(&turn(&json!({"tool_choice": "auto", "store": false})));
    assert_eq!(request.tools.len(), 1);
    let expected_call = ToolCall {
        id: Some("c1".to_owned()),
        namespace: None,
        name: "read".to_owned(),
        arguments: "{}".to_owned(),
    };
    assert_eq!(
        request.messages,
        [
            ChatMessage::user("read it").with_tools(request.tools.clone()),
            ChatMessage::assistant("", Some("hm".to_owned())).with_tool_calls(vec![expected_call]),
            ChatMessage::tool_result("alpha", Some("c1".to_owned())),
        ]
    );
}

#[test]
fn tool_choice_none_declares_no_tools() {
    let request = parsed(&turn(&json!({"tool_choice": "none"})));
    assert!(request.tools.is_empty());
    assert_eq!(request.messages[0], ChatMessage::user("read it"));
}

#[test]
fn what_cannot_be_honoured_is_refused() {
    for choice in [
        json!("required"),
        json!({"type": "function", "function": {"name": "read"}}),
        json!("any"),
    ] {
        let (param, _) = refused(&turn(&json!({"tool_choice": choice})), ChatFormat::ChatMl);
        assert_eq!(param, Some("tool_choice"));
    }
    for tools in [
        json!([{"type": "function"}]),
        json!([{"type": "retrieval", "function": {"name": "f"}}]),
        json!([{"function": {"name": "f"}}]),
        json!({}),
        json!("read"),
    ] {
        let (param, message) = refused(&turn(&json!({"tools": tools})), ChatFormat::ChatMl);
        assert_eq!(param, Some("tools"), "{message}");
    }
    let user = json!({"role": "user", "content": "hi"});
    for messages in [
        json!([{"role": "tool", "content": "x"}]),
        json!([{"role": "tool", "content": null, "tool_call_id": "c"}]),
        json!([{"role": "assistant", "content": "", "tool_calls": [{"id": "1"}]}, user]),
        json!([{"role": "assistant", "tool_calls": [{"id": "1", "type": "custom",
                "function": {"name": "f"}}]}, user]),
        json!([{"role": "user", "content": [{"type": "input_audio"}]}]),
        json!([user, {"role": "assistant", "content": "x"}]),
    ] {
        let (param, message) = refused(&json!({"messages": messages}), ChatFormat::ChatMl);
        assert_eq!(param, Some("messages"), "{message}");
    }
}

#[test]
fn an_image_part_is_named_in_the_refusal() {
    let body = json!({"messages": [{"role": "user", "content": [
        {"type": "text", "text": "what"},
        {"type": "image_url", "image_url": {"url": "data:,"}},
    ]}]});
    for format in [ChatFormat::ChatMl, ChatFormat::DeepSeekV41] {
        let (_, message) = refused(&body, format);
        assert!(message.contains("image content parts"), "{message}");
    }
}

#[test]
fn other_families_still_refuse_tools() {
    for format in [ChatFormat::DeepSeekV4, ChatFormat::DeepSeekV41] {
        let (param, message) = refused(&turn(&json!({})), format);
        assert_eq!(param, Some("tools"), "{message}");
        let user = json!([{"role": "user", "content": "hi"}]);
        let (param, _) = refused(&json!({"messages": user, "tool_choice": "auto"}), format);
        assert_eq!(param, Some("tool_choice"));
        let history = turn(&json!({"tools": []}));
        let (param, _) = refused(&history, format);
        assert_eq!(param, Some("messages"));
        let called = json!([{"role": "assistant", "content": "", "tool_calls": [call()]},
                            {"role": "user", "content": "hi"}]);
        let (param, _) = refused(&json!({"messages": called}), format);
        assert_eq!(param, Some("tool_calls"));
    }
}

/// The captured second turns of both clients (`mock/capture.sh` of the work
/// that added tools), shortened.
#[test]
fn the_requests_of_both_clients_are_accepted() {
    for (body, tools, messages) in [
        (include_str!("fixtures/opencode_tool_turn.json"), 12, 4),
        (include_str!("fixtures/dsh_tool_turn.json"), 25, 5),
    ] {
        let request = match parse(body.as_bytes(), "tiny-qwen4", ChatFormat::ChatMl) {
            Ok(value) => value,
            Err(error) => panic!("{error:?}"),
        };
        assert_eq!(request.tools.len(), tools);
        assert_eq!(request.messages.len(), messages);
        assert!(request.stream && request.include_usage);
    }
}
