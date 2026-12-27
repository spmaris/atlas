use atlas_runtime::TokenSelection;
use atlas_tokenizer::{ChatFormat, ChatMessage};
use serde_json::{Value, json};

use crate::serve::request::{ChatRequest, parse};

fn parsed(body: &Value) -> ChatRequest {
    match parse(
        body.to_string().as_bytes(),
        "model-a",
        ChatFormat::DeepSeekV4,
    ) {
        Ok(value) => value,
        Err(error) => panic!("{body} was refused: {error:?}"),
    }
}

fn refused(body: &Value) -> (Option<&'static str>, String) {
    match parse(
        body.to_string().as_bytes(),
        "model-a",
        ChatFormat::DeepSeekV4,
    ) {
        Ok(value) => panic!("{body} was accepted: {value:?}"),
        Err(error) => {
            assert_eq!(error.status, 400);
            (error.param, error.message)
        }
    }
}

fn with(extra: &Value) -> Value {
    let mut body = json!({"messages": [{"role": "user", "content": "hi"}]});
    if let (Value::Object(map), Value::Object(more)) = (&mut body, extra) {
        map.extend(more.clone());
    }
    body
}

#[test]
fn a_plain_request_is_greedy_and_unbounded() {
    let request = parsed(&with(&json!({"unknown_field": 3, "user": "me"})));
    assert_eq!(request.messages, vec![ChatMessage::user("hi")]);
    assert_eq!(request.max_tokens, None);
    assert!(!request.stream);
    assert!(request.stops.is_empty());
    assert_eq!(request.selection, TokenSelection::Greedy);
}

#[test]
fn roles_map_to_chat_messages() {
    let request = parsed(&json!({"model": "model-a", "messages": [
        {"role": "system", "content": "be brief"},
        {"role": "user", "content": "a"},
        {"role": "assistant", "content": "b"},
        {"role": "user", "content": "c"},
    ]}));
    assert_eq!(
        request.messages,
        vec![
            ChatMessage::system("be brief"),
            ChatMessage::user("a"),
            ChatMessage::assistant("b", None),
            ChatMessage::user("c"),
        ]
    );
}

#[test]
fn max_completion_tokens_wins_over_max_tokens() {
    let request = parsed(&with(&json!({"max_tokens": 5, "max_completion_tokens": 7})));
    assert_eq!(request.max_tokens, Some(7));
    assert_eq!(
        refused(&with(&json!({"max_tokens": 0}))).0,
        Some("max_tokens")
    );
}

#[test]
fn stop_takes_a_string_or_a_short_list() {
    assert_eq!(parsed(&with(&json!({"stop": "END"}))).stops, ["END"]);
    assert_eq!(
        parsed(&with(&json!({"stop": ["a", "b"]}))).stops,
        ["a", "b"]
    );
    assert!(parsed(&with(&json!({"stop": null}))).stops.is_empty());
    for bad in [
        json!(""),
        json!([1]),
        json!(["a", "b", "c", "d", "e"]),
        json!(3),
    ] {
        assert_eq!(refused(&with(&json!({"stop": bad}))).0, Some("stop"));
    }
}

#[test]
fn sampling_is_honoured_or_refused() {
    assert_eq!(
        parsed(&with(&json!({"temperature": 0.0}))).selection,
        TokenSelection::Greedy
    );
    assert_eq!(
        parsed(&with(&json!({"temperature": 0, "top_p": 1.0}))).selection,
        TokenSelection::Greedy
    );
    let sampled = parsed(&with(&json!({"temperature": 0.7, "top_p": 0.9, "seed": 3})));
    match sampled.selection {
        TokenSelection::Sample(config) => {
            assert!((config.temperature() - 0.7).abs() < 1e-6);
            assert_eq!(config.top_p(), Some(0.9));
            assert_eq!(config.seed(), 3);
        }
        TokenSelection::Greedy => panic!("expected sampling"),
    }
    assert!(matches!(
        parsed(&with(&json!({"top_p": 0.5}))).selection,
        TokenSelection::Sample(_)
    ));
    refused(&with(&json!({"temperature": -1.0})));
    refused(&with(&json!({"temperature": 0.0, "top_p": 0.5})));
    refused(&with(&json!({"top_p": 1.5})));
}

#[test]
fn unsupported_features_are_refused_by_name() {
    for (field, value) in [
        (
            "tools",
            json!([{"type": "function", "function": {"name": "f"}}]),
        ),
        ("tool_choice", json!("auto")),
        ("functions", json!([{"name": "f"}])),
        ("logprobs", json!(true)),
        ("presence_penalty", json!(0.5)),
        ("response_format", json!({"type": "json_object"})),
    ] {
        let mut extra = serde_json::Map::new();
        extra.insert(field.to_owned(), value);
        let (param, message) = refused(&with(&Value::Object(extra)));
        assert_eq!(param, Some(field), "{message}");
    }
    let (_, message) = refused(&with(&json!({"tools": [{"type": "function"}]})));
    assert!(message.contains("not supported yet"), "{message}");
    assert_eq!(refused(&with(&json!({"n": 2}))).0, Some("n"));
    parsed(&with(
        &json!({"tools": [], "tool_choice": "none", "n": 1, "logprobs": false,
                "presence_penalty": 0, "response_format": {"type": "text"}}),
    ));
}

#[test]
fn message_shapes_are_checked() {
    for messages in [
        json!([]),
        json!([{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "x"}}]}]),
        json!([{"role": "user", "content": null}]),
        json!([{"role": "user"}]),
        json!([{"role": "developer", "content": "x"}, {"role": "user", "content": "hi"}]),
        json!([{"role": "user", "content": "hi"}, {"role": "assistant", "content": "x"}]),
        json!([{"role": "assistant", "content": null, "tool_calls": [{"id": "1"}]},
               {"role": "user", "content": "hi"}]),
    ] {
        refused(&json!({"messages": messages}));
    }
    refused(&json!({"stream": true}));
}

#[test]
fn model_must_match_when_given() {
    let error = match parse(
        json!({"model": "other", "messages": [{"role": "user", "content": "hi"}]})
            .to_string()
            .as_bytes(),
        "model-a",
        ChatFormat::DeepSeekV4,
    ) {
        Err(error) => error,
        Ok(_) => panic!("accepted"),
    };
    assert_eq!(error.code, Some("model_not_found"));
    let body = error.body();
    assert_eq!(body["error"]["type"], "invalid_request_error");
    assert_eq!(body["error"]["param"], "model");
}

#[test]
fn bodies_that_are_not_requests_are_refused() {
    for body in [
        "",
        "{",
        "[]",
        "\"text\"",
        r#"{"messages": "hi"}"#,
        r#"{"stream": "yes", "messages": []}"#,
    ] {
        let parsed = parse(body.as_bytes(), "model-a", ChatFormat::DeepSeekV4);
        assert!(parsed.is_err(), "{body}");
    }
}
