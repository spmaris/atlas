//! The `messages` of a request, as chat messages.

use atlas_tokenizer::{ChatMessage, ToolCall};
use serde::Deserialize;
use serde_json::Value;

use super::api_error::ApiError;

#[derive(Debug, Default, Deserialize)]
pub(super) struct RawMessage {
    role: String,
    #[serde(default)]
    content: Value,
    #[serde(default)]
    tool_calls: Value,
    #[serde(default)]
    tool_call_id: Value,
    #[serde(default)]
    reasoning_content: Value,
    #[serde(default)]
    reasoning: Value,
}

#[derive(Debug, Deserialize)]
struct RawToolCall {
    id: String,
    #[serde(default, rename = "type")]
    kind: Option<String>,
    function: RawFunction,
}

#[derive(Debug, Deserialize)]
struct RawFunction {
    name: String,
    #[serde(default)]
    arguments: Option<String>,
}

fn invalid(message: impl Into<String>) -> ApiError {
    ApiError::invalid(message, Some("messages"))
}

/// A string, or text parts joined in order; `None` for null.
fn text(value: Value, field: &str) -> Result<Option<String>, ApiError> {
    let parts = match value {
        Value::Null => return Ok(None),
        Value::String(text) => return Ok(Some(text)),
        Value::Array(parts) => parts,
        _ => {
            return Err(invalid(format!(
                "message {field} must be a string or a list of text parts"
            )));
        }
    };
    let mut joined = String::new();
    for part in parts {
        let kind = part.get("type").and_then(Value::as_str);
        match (kind, part.get("text").and_then(Value::as_str)) {
            (Some("text"), Some(text)) => joined.push_str(text),
            (Some("text"), None) => return Err(invalid("a text part has no text")),
            (Some("image" | "image_url"), _) => {
                return Err(invalid("image content parts are not supported"));
            }
            _ => {
                return Err(invalid(format!(
                    "content part type {:?} is not supported; only text parts are",
                    kind.unwrap_or("none")
                )));
            }
        }
    }
    Ok(Some(joined))
}

fn required(value: Value) -> Result<String, ApiError> {
    match text(value, "content") {
        Ok(Some(value)) => Ok(value),
        Ok(None) => Err(invalid("message content must not be null")),
        Err(error) => Err(error),
    }
}

fn tool_calls(value: Value) -> Result<Vec<ToolCall>, ApiError> {
    if value.is_null() {
        return Ok(Vec::new());
    }
    let calls: Vec<RawToolCall> = match serde_json::from_value(value) {
        Ok(value) => value,
        Err(error) => return Err(invalid(format!("tool_calls are not valid: {error}"))),
    };
    let call = |call: RawToolCall| {
        if call.kind.is_some_and(|kind| kind != "function") {
            return Err(invalid("only tool calls of type function are supported"));
        }
        Ok(ToolCall {
            id: Some(call.id),
            namespace: None,
            name: call.function.name,
            arguments: call.function.arguments.unwrap_or_default(),
        })
    };
    calls.into_iter().map(call).collect()
}

fn refused_role(role: &str) -> ApiError {
    invalid(format!(
        "message role {role:?} is not supported; use system, user or assistant"
    ))
}

/// A message of a family without tools.
fn plain(raw: RawMessage) -> Result<ChatMessage, ApiError> {
    let empty = |value: &Value| match value {
        Value::Null => true,
        Value::Array(items) => items.is_empty(),
        _ => false,
    };
    if !empty(&raw.tool_calls) {
        return Err(ApiError::invalid(
            "tool_calls is not supported yet",
            Some("tool_calls"),
        ));
    }
    let content = match required(raw.content) {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    match raw.role.as_str() {
        "system" => Ok(ChatMessage::system(content)),
        "user" => Ok(ChatMessage::user(content)),
        "assistant" => Ok(ChatMessage::assistant(content, None)),
        other => Err(refused_role(other)),
    }
}

/// A message of a family with tools.
fn with_tools(raw: RawMessage) -> Result<ChatMessage, ApiError> {
    match raw.role.as_str() {
        "assistant" => {
            let calls = match tool_calls(raw.tool_calls) {
                Ok(value) => value,
                Err(error) => return Err(error),
            };
            let content = match text(raw.content, "content") {
                Ok(value) => value.unwrap_or_default(),
                Err(error) => return Err(error),
            };
            // The encoder takes `reasoning` where `reasoning_content` is absent.
            let reasoning = match raw.reasoning_content {
                Value::Null => raw.reasoning,
                value => value,
            };
            match text(reasoning, "reasoning_content") {
                Ok(reasoning) => {
                    Ok(ChatMessage::assistant(content, reasoning).with_tool_calls(calls))
                }
                Err(error) => Err(error),
            }
        }
        "tool" => {
            let id = match raw.tool_call_id {
                Value::String(id) if !id.is_empty() => id,
                _ => return Err(invalid("a tool message needs a tool_call_id")),
            };
            match required(raw.content) {
                Ok(content) => Ok(ChatMessage::tool_result(content, Some(id))),
                Err(error) => Err(error),
            }
        }
        _ => plain(raw),
    }
}

/// The conversation, which must end with a turn the model has to answer.
pub(super) fn messages(
    raw: Option<Vec<RawMessage>>,
    tool_family: bool,
) -> Result<Vec<ChatMessage>, ApiError> {
    let raw = match raw {
        Some(value) if !value.is_empty() => value,
        _ => return Err(invalid("messages must not be empty")),
    };
    let answerable =
        |last: &RawMessage| last.role == "user" || (tool_family && last.role == "tool");
    if !raw.last().is_some_and(answerable) {
        return Err(invalid(match tool_family {
            true => "the last message must come from the user or a tool",
            false => "the last message must come from the user",
        }));
    }
    let convert = match tool_family {
        true => with_tools,
        false => plain,
    };
    raw.into_iter().map(convert).collect()
}
