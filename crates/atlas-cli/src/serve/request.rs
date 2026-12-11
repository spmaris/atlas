use atlas_runtime::{SamplingConfig, TokenSelection};
use atlas_tokenizer::ChatMessage;
use serde::Deserialize;
use serde_json::Value;

use super::api_error::ApiError;

const MAX_STOPS: usize = 4;

#[derive(Debug, Default, Deserialize)]
struct RawMessage {
    role: String,
    #[serde(default)]
    content: Value,
    #[serde(default)]
    tool_calls: Value,
}

#[derive(Debug, Default, Deserialize)]
struct StreamOptions {
    #[serde(default)]
    include_usage: bool,
}

/// The request body as sent; fields this server does not know are ignored.
#[derive(Debug, Default, Deserialize)]
struct RawRequest {
    model: Option<String>,
    messages: Option<Vec<RawMessage>>,
    max_tokens: Option<u64>,
    max_completion_tokens: Option<u64>,
    stream: Option<bool>,
    stream_options: Option<StreamOptions>,
    #[serde(default)]
    stop: Value,
    temperature: Option<f32>,
    top_p: Option<f32>,
    seed: Option<u64>,
    n: Option<u64>,
    #[serde(default)]
    tools: Value,
    #[serde(default)]
    tool_choice: Value,
    #[serde(default)]
    functions: Value,
    #[serde(default)]
    function_call: Value,
    logprobs: Option<bool>,
    #[serde(default)]
    top_logprobs: Value,
    presence_penalty: Option<f32>,
    frequency_penalty: Option<f32>,
    #[serde(default)]
    response_format: Value,
}

/// A validated chat completion request.
#[derive(Debug, PartialEq)]
pub struct ChatRequest {
    pub messages: Vec<ChatMessage>,
    pub max_tokens: Option<u64>,
    pub stream: bool,
    pub include_usage: bool,
    pub stops: Vec<String>,
    pub selection: TokenSelection,
}

fn is_absent(value: &Value) -> bool {
    match value {
        Value::Null => true,
        Value::Array(items) => items.is_empty(),
        _ => false,
    }
}

fn unsupported(field: &'static str) -> ApiError {
    ApiError::invalid(format!("{field} is not supported yet"), Some(field))
}

fn refuse_unsupported(raw: &RawRequest) -> Result<(), ApiError> {
    for (field, value) in [
        ("tools", &raw.tools),
        ("functions", &raw.functions),
        ("function_call", &raw.function_call),
        ("top_logprobs", &raw.top_logprobs),
    ] {
        if !is_absent(value) {
            return Err(unsupported(field));
        }
    }
    if !(is_absent(&raw.tool_choice) || raw.tool_choice == "none") {
        return Err(unsupported("tool_choice"));
    }
    if raw.logprobs == Some(true) {
        return Err(unsupported("logprobs"));
    }
    if raw.n.is_some_and(|n| n != 1) {
        return Err(ApiError::invalid("only n = 1 is supported", Some("n")));
    }
    for (field, value) in [
        ("presence_penalty", raw.presence_penalty),
        ("frequency_penalty", raw.frequency_penalty),
    ] {
        if value.is_some_and(|penalty| penalty != 0.0) {
            return Err(unsupported(field));
        }
    }
    match &raw.response_format {
        Value::Null => Ok(()),
        Value::Object(map) if map.get("type") == Some(&Value::from("text")) => Ok(()),
        _ => Err(unsupported("response_format")),
    }
}

fn message(raw: RawMessage) -> Result<ChatMessage, ApiError> {
    if !is_absent(&raw.tool_calls) {
        return Err(unsupported("tool_calls"));
    }
    let Value::String(content) = raw.content else {
        return Err(ApiError::invalid(
            "message content must be a string",
            Some("messages"),
        ));
    };
    match raw.role.as_str() {
        "system" => Ok(ChatMessage::system(content)),
        "user" => Ok(ChatMessage::user(content)),
        "assistant" => Ok(ChatMessage::assistant(content, None)),
        other => Err(ApiError::invalid(
            format!("message role {other:?} is not supported; use system, user or assistant"),
            Some("messages"),
        )),
    }
}

fn messages(raw: Option<Vec<RawMessage>>) -> Result<Vec<ChatMessage>, ApiError> {
    let raw = match raw {
        Some(value) if !value.is_empty() => value,
        _ => {
            return Err(ApiError::invalid(
                "messages must not be empty",
                Some("messages"),
            ));
        }
    };
    if raw.last().is_none_or(|last| last.role != "user") {
        return Err(ApiError::invalid(
            "the last message must come from the user",
            Some("messages"),
        ));
    }
    raw.into_iter().map(message).collect()
}

fn stops(value: Value) -> Result<Vec<String>, ApiError> {
    let invalid = || {
        ApiError::invalid(
            format!("stop must be a non-empty string or a list of at most {MAX_STOPS} of them"),
            Some("stop"),
        )
    };
    let list = match value {
        Value::Null => Vec::new(),
        Value::String(text) => vec![text],
        Value::Array(items) => {
            let mut list = Vec::with_capacity(items.len());
            for item in items {
                match item {
                    Value::String(text) => list.push(text),
                    _ => return Err(invalid()),
                }
            }
            list
        }
        _ => return Err(invalid()),
    };
    if list.len() > MAX_STOPS || list.iter().any(String::is_empty) {
        return Err(invalid());
    }
    Ok(list)
}

/// Greedy unless the request asks for sampling; temperature 0 is greedy.
fn selection(raw: &RawRequest) -> Result<TokenSelection, ApiError> {
    let greedy_top_p = raw.top_p.is_none_or(|value| value == 1.0);
    match raw.temperature {
        None if raw.top_p.is_none() => return Ok(TokenSelection::Greedy),
        Some(0.0) => {
            if greedy_top_p {
                return Ok(TokenSelection::Greedy);
            }
            return Err(ApiError::invalid(
                "top_p needs a temperature above 0",
                Some("top_p"),
            ));
        }
        _ => {}
    }
    match SamplingConfig::new(
        raw.temperature.unwrap_or(1.0),
        None,
        raw.top_p,
        raw.seed.unwrap_or(0),
    ) {
        Ok(config) => Ok(TokenSelection::Sample(config)),
        Err(error) => Err(ApiError::invalid(error.to_string(), Some("temperature"))),
    }
}

/// Parses and checks a body; `model_id` is the only model name accepted.
pub fn parse(body: &[u8], model_id: &str) -> Result<ChatRequest, ApiError> {
    let mut raw: RawRequest = match serde_json::from_slice(body) {
        Ok(value) => value,
        Err(error) => {
            return Err(ApiError::invalid(
                format!("the body is not a valid request: {error}"),
                None,
            ));
        }
    };
    if let Some(model) = &raw.model
        && model != model_id
    {
        return Err(ApiError::invalid(
            format!("model {model:?} is not served here; this server serves {model_id:?}"),
            Some("model"),
        )
        .with_code("model_not_found"));
    }
    if let Err(error) = refuse_unsupported(&raw) {
        return Err(error);
    }
    let max_tokens = raw.max_completion_tokens.or(raw.max_tokens);
    if max_tokens == Some(0) {
        return Err(ApiError::invalid(
            "max_tokens must be at least 1",
            Some("max_tokens"),
        ));
    }
    let selection = match selection(&raw) {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    let stops = match stops(std::mem::take(&mut raw.stop)) {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    let stream = raw.stream.unwrap_or(false);
    let include_usage = raw
        .stream_options
        .as_ref()
        .is_some_and(|options| options.include_usage);
    let messages = match messages(raw.messages) {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    Ok(ChatRequest {
        messages,
        max_tokens,
        stream,
        include_usage,
        stops,
        selection,
    })
}
