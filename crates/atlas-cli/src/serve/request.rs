use atlas_runtime::{SamplingConfig, TokenSelection};
use atlas_tokenizer::{ChatFormat, ChatMessage, ReasoningEffort, ToolDefinition};
use serde::Deserialize;
use serde_json::{Value, value::RawValue};

use super::{
    api_error::ApiError,
    message::{self, RawMessage},
    thinking,
};

const MAX_STOPS: usize = 4;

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
    /// Kept as text: the order of a tool's keys is part of the prompt.
    tools: Option<Box<RawValue>>,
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
    #[serde(default)]
    reasoning_effort: Value,
    #[serde(default)]
    chat_template_kwargs: Value,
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
    /// The tools the reply may call; empty when it is not read for calls.
    pub tools: Vec<ToolDefinition>,
    /// The level of a reply that starts in a think block; `None` is off, as
    /// it always is for the DeepSeek families.
    pub thinking: Option<ReasoningEffort>,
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
        ("functions", &raw.functions),
        ("function_call", &raw.function_call),
        ("top_logprobs", &raw.top_logprobs),
    ] {
        if !is_absent(value) {
            return Err(unsupported(field));
        }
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

/// The tools the prompt declares. Nothing constrains the decoding, so a call
/// cannot be required, and `none` leaves the tools out of the prompt.
fn tools(raw: &RawRequest, tool_family: bool) -> Result<Vec<ToolDefinition>, ApiError> {
    let invalid = |message: String| ApiError::invalid(message, Some("tools"));
    let listed: Vec<Box<RawValue>> = match &raw.tools {
        None => Vec::new(),
        Some(value) => match serde_json::from_str(value.get()) {
            Ok(value) => value,
            Err(_) if !tool_family => return Err(unsupported("tools")),
            Err(error) => return Err(invalid(format!("tools must be a list: {error}"))),
        },
    };
    if !tool_family {
        if !listed.is_empty() {
            return Err(unsupported("tools"));
        }
        if !(is_absent(&raw.tool_choice) || raw.tool_choice == "none") {
            return Err(unsupported("tool_choice"));
        }
        return Ok(Vec::new());
    }
    let declared = match &raw.tool_choice {
        choice if is_absent(choice) || choice == "auto" => true,
        choice if choice == "none" => false,
        _ => {
            return Err(ApiError::invalid(
                "tool_choice must be \"auto\" or \"none\": nothing constrains the decoding, \
                 so a call cannot be required",
                Some("tool_choice"),
            ));
        }
    };
    let mut tools = Vec::with_capacity(listed.len());
    for tool in &listed {
        let kind = serde_json::from_str::<Value>(tool.get())
            .ok()
            .and_then(|tool| tool.get("type").cloned());
        if kind.is_none_or(|kind| kind != "function") {
            return Err(invalid(
                "only tools of type function are supported".to_owned(),
            ));
        }
        match ToolDefinition::from_json(tool.get()) {
            Ok(value) => tools.push(value),
            Err(error) => return Err(invalid(crate::error_reporting::format_error_chain(&error))),
        }
    }
    if !declared {
        tools.clear();
    }
    Ok(tools)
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

/// Parses and checks a body; `model_id` is the only model name accepted, and
/// `format` decides whether tools and the thinking switch are.
pub fn parse(body: &[u8], model_id: &str, format: ChatFormat) -> Result<ChatRequest, ApiError> {
    let tool_family = format == ChatFormat::ChatMl;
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
    let tools = match tools(&raw, tool_family) {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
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
    let thinking = match tool_family {
        true => match thinking::level(&raw.reasoning_effort, &raw.chat_template_kwargs) {
            Ok(value) => value,
            Err(error) => return Err(error),
        },
        false => None,
    };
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
    let mut messages = match message::messages(raw.messages, tool_family) {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    if !tools.is_empty()
        && let Some(first) = messages.first_mut()
    {
        *first = first.clone().with_tools(tools.clone());
    }
    Ok(ChatRequest {
        messages,
        max_tokens,
        stream,
        include_usage,
        stops,
        selection,
        tools,
        thinking,
    })
}
