use serde_json::{Value, json};

use super::job::Finish;

pub const DONE: &str = "data: [DONE]\n\n";

/// What every reply of one request repeats.
#[derive(Debug, Clone)]
pub struct Header {
    pub id: String,
    pub created: u64,
    pub model: String,
}

#[must_use]
pub fn usage(finish: &Finish) -> Value {
    json!({
        "prompt_tokens": finish.prompt_tokens,
        "completion_tokens": finish.completion_tokens,
        "total_tokens": finish.prompt_tokens.saturating_add(finish.completion_tokens),
    })
}

#[must_use]
pub fn atlas(finish: &Finish) -> Value {
    json!({
        "reused_prompt_tokens": finish.reused_prompt_tokens,
        "queue_ms": finish.queue_ms,
        "ttft_ms": finish.ttft_ms,
        "tokens_per_second": finish.tokens_per_second,
        "token_ids": finish.token_ids,
    })
}

#[must_use]
pub fn completion(header: &Header, text: &str, finish: &Finish) -> Value {
    json!({
        "id": header.id,
        "object": "chat.completion",
        "created": header.created,
        "model": header.model,
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": text},
            "logprobs": null,
            "finish_reason": finish.reason.as_str(),
        }],
        "usage": usage(finish),
        "atlas": atlas(finish),
    })
}

/// One `chat.completion.chunk` with a single choice.
#[must_use]
pub fn chunk(header: &Header, delta: Value, finish_reason: Option<&str>) -> Value {
    json!({
        "id": header.id,
        "object": "chat.completion.chunk",
        "created": header.created,
        "model": header.model,
        "choices": [{
            "index": 0,
            "delta": delta,
            "logprobs": null,
            "finish_reason": finish_reason,
        }],
    })
}

/// The chunk after the final one when the client asked for usage.
#[must_use]
pub fn usage_chunk(header: &Header, finish: &Finish) -> Value {
    json!({
        "id": header.id,
        "object": "chat.completion.chunk",
        "created": header.created,
        "model": header.model,
        "choices": [],
        "usage": usage(finish),
        "atlas": atlas(finish),
    })
}

/// The SSE events that close a stream: the finish chunk (with the `atlas`
/// timings), usage if asked, `[DONE]`.
#[must_use]
pub fn closing_events(header: &Header, finish: &Finish, include_usage: bool) -> String {
    let mut last = chunk(header, json!({}), Some(finish.reason.as_str()));
    last["atlas"] = atlas(finish);
    let mut text = event(&last);
    if include_usage {
        text.push_str(&event(&usage_chunk(header, finish)));
    }
    text.push_str(DONE);
    text
}

#[must_use]
pub fn event(value: &Value) -> String {
    format!("data: {value}\n\n")
}

#[must_use]
pub fn models(model: &str, created: u64) -> Value {
    json!({
        "object": "list",
        "data": [{
            "id": model,
            "object": "model",
            "created": created,
            "owned_by": "atlas",
        }],
    })
}
