//! The thinking switch of a Qwen4 request: `reasoning_effort` and
//! `chat_template_kwargs.enable_thinking`, after `THINKING_MAPPING` of the
//! checkpoint's `encoding_qwen4.py`. A request with neither has thinking off,
//! unlike there.

use atlas_tokenizer::{ChatFormat, ChatRenderOptions, ReasoningEffort, ThinkingMode};
use serde_json::Value;

use super::api_error::ApiError;

const ACCEPTED: &str = "none, off, minimal, low, medium, high, xhigh or max";

/// What `reasoning_effort` asks for.
enum Asked {
    Nothing,
    Off,
    On(ReasoningEffort),
}

fn asked(effort: &Value) -> Result<Asked, ApiError> {
    let name = match effort {
        Value::Null => return Ok(Asked::Nothing),
        value => value.as_str(),
    };
    match name {
        Some("none" | "off") => Ok(Asked::Off),
        Some("minimal" | "low") => Ok(Asked::On(ReasoningEffort::Low)),
        Some("medium" | "high") => Ok(Asked::On(ReasoningEffort::High)),
        Some("xhigh" | "max") => Ok(Asked::On(ReasoningEffort::XHigh)),
        _ => Err(ApiError::invalid(
            format!("reasoning_effort {effort} is not accepted; use {ACCEPTED}"),
            Some("reasoning_effort"),
        )),
    }
}

fn template_error(message: &str) -> ApiError {
    ApiError::invalid(message, Some("chat_template_kwargs"))
}

fn enabled(template: &Value) -> Result<Option<bool>, ApiError> {
    let map = match template {
        Value::Null => return Ok(None),
        Value::Object(map) => map,
        _ => return Err(template_error("chat_template_kwargs must be an object")),
    };
    match map.get("enable_thinking") {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Bool(value)) => Ok(Some(*value)),
        Some(_) => Err(template_error("enable_thinking must be true or false")),
    }
}

/// The level the request asks for; `None` is off.
pub(super) fn level(effort: &Value, template: &Value) -> Result<Option<ReasoningEffort>, ApiError> {
    let asked = match asked(effort) {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    let enabled = match enabled(template) {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    match (enabled, asked) {
        (None | Some(false), Asked::Nothing | Asked::Off) => Ok(None),
        (None | Some(true), Asked::On(level)) => Ok(Some(level)),
        (Some(true), Asked::Nothing) => Ok(Some(ReasoningEffort::High)),
        (Some(false), Asked::On(_)) | (Some(true), Asked::Off) => Err(template_error(
            "enable_thinking contradicts reasoning_effort",
        )),
    }
}

/// The served model's render options for a request of this level. `ChatMl`
/// keeps the reasoning of earlier turns: dropping it would rewrite them, and
/// no prompt could go on from the one before.
pub(super) fn render_options(
    served: &ChatRenderOptions,
    level: Option<ReasoningEffort>,
) -> ChatRenderOptions {
    let mut options = served.clone();
    if options.format == ChatFormat::ChatMl {
        options.drop_thinking = false;
        if level.is_some() {
            options.thinking_mode = ThinkingMode::Thinking;
            options.reasoning_effort = level;
        }
    }
    options
}
