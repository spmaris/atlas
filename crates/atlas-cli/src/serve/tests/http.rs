use serde_json::{Value, json};

use super::support::{
    TestServer, chat, open_stream, post, request, tiny_service, write_checkpoint,
};
use atlas_testkit::ok;

const CONTEXT: u64 = 256;

fn tiny_server() -> (tempfile::TempDir, TestServer) {
    let root = ok(tempfile::tempdir());
    write_checkpoint(root.path());
    let path = root.path().to_path_buf();
    let server = TestServer::start(move || tiny_service(&path, CONTEXT));
    (root, server)
}

fn content(reply: &Value) -> String {
    reply["choices"][0]["message"]["content"]
        .as_str()
        .unwrap_or_default()
        .to_owned()
}

#[test]
fn health_and_models_answer() {
    let (_root, server) = tiny_server();
    let health = request(server.address, "GET", "/health", "");
    assert_eq!(health.status, 200);
    assert_eq!(health.json(), json!({"status": "ok"}));
    let models = request(server.address, "GET", "/v1/models", "");
    assert_eq!(models.status, 200);
    assert_eq!(models.json()["data"][0]["id"], "tiny-qwen4");
}

#[test]
fn non_stream_reply_carries_usage_and_timings() {
    let (_root, server) = tiny_server();
    let reply = post(server.address, &chat("Hello there", 6, false));
    assert_eq!(reply.status, 200, "{}", reply.body);
    let body = reply.json();
    assert_eq!(body["object"], "chat.completion");
    assert_eq!(body["model"], "tiny-qwen4");
    let usage = &body["usage"];
    let prompt = usage["prompt_tokens"].as_u64().unwrap_or(0);
    let completion = usage["completion_tokens"].as_u64().unwrap_or(0);
    assert!(prompt > 0);
    assert!((1..=6).contains(&completion));
    assert_eq!(usage["total_tokens"].as_u64(), Some(prompt + completion));
    let reason = body["choices"][0]["finish_reason"].as_str().unwrap_or("");
    assert!(reason == "length" || reason == "stop", "{reason}");
    let atlas = &body["atlas"];
    assert!(atlas["ttft_ms"].as_f64().is_some_and(|ms| ms > 0.0));
    assert_eq!(atlas["reused_prompt_tokens"].as_u64(), Some(0));
    assert_eq!(
        atlas["token_ids"].as_array().map(Vec::len),
        usize::try_from(completion).ok()
    );
}

#[test]
fn stream_events_arrive_in_order_and_match_the_plain_reply() {
    let (_root, server) = tiny_server();
    let plain = post(server.address, &chat("Count with me", 6, false)).json();
    let reply = post(server.address, &chat("Count with me", 6, true));
    assert_eq!(reply.status, 200, "{}", reply.body);
    let events = reply.events();
    assert_eq!(events.last().map(String::as_str), Some("[DONE]"));
    let chunks: Vec<Value> = events[..events.len() - 1]
        .iter()
        .map(|event| ok(serde_json::from_str::<Value>(event)))
        .collect();
    assert!(chunks.len() >= 2);
    assert_eq!(chunks[0]["object"], "chat.completion.chunk");
    assert_eq!(chunks[0]["choices"][0]["delta"]["role"], "assistant");
    let last = &chunks[chunks.len() - 1];
    assert_eq!(
        last["choices"][0]["finish_reason"],
        plain["choices"][0]["finish_reason"]
    );
    for middle in &chunks[..chunks.len() - 1] {
        assert!(middle["choices"][0]["finish_reason"].is_null());
    }
    let streamed: String = chunks
        .iter()
        .filter_map(|chunk| chunk["choices"][0]["delta"]["content"].as_str())
        .collect();
    assert_eq!(streamed, content(&plain));
    assert_eq!(last["atlas"]["token_ids"], plain["atlas"]["token_ids"]);
}

#[test]
fn a_follow_up_turn_reuses_the_conversation_prefix() {
    let (_root, server) = tiny_server();
    let first = post(server.address, &chat("Tell me a story", 4, false)).json();
    assert_eq!(first["atlas"]["reused_prompt_tokens"].as_u64(), Some(0));
    let prompt = first["usage"]["prompt_tokens"].as_u64().unwrap_or(0);
    let follow_up = json!({
        "messages": [
            {"role": "user", "content": "Tell me a story"},
            {"role": "assistant", "content": content(&first)},
            {"role": "user", "content": "And then?"},
        ],
        "max_tokens": 4,
    });
    let second = post(server.address, &follow_up).json();
    let reused = second["atlas"]["reused_prompt_tokens"]
        .as_u64()
        .unwrap_or(0);
    assert!(reused >= prompt, "{second}");
}

#[test]
fn a_dropped_stream_leaves_the_server_answering() {
    let (_root, server) = tiny_server();
    let stream = open_stream(server.address, &chat("Go on and on", 60, true));
    drop(stream);
    let reply = post(server.address, &chat("Still there?", 3, false));
    assert_eq!(reply.status, 200, "{}", reply.body);
    assert!(
        reply.json()["usage"]["completion_tokens"]
            .as_u64()
            .unwrap_or(0)
            > 0
    );
}

#[test]
fn bad_bodies_are_refused_with_openai_errors() {
    let (_root, server) = tiny_server();
    let long = "x".repeat(300);
    let cases = [
        json!("not an object").to_string(),
        "{".to_owned(),
        json!({"messages": []}).to_string(),
        json!({"messages": [{"role": "user", "content": [{"type": "text", "text": "hi"}]}]})
            .to_string(),
        json!({"messages": [{"role": "tool", "content": "hi"}]}).to_string(),
        json!({"model": "other", "messages": [{"role": "user", "content": "hi"}]}).to_string(),
        json!({"messages": [{"role": "user", "content": "hi"}], "tools": [{"type": "function"}]})
            .to_string(),
        json!({"messages": [{"role": "user", "content": long}]}).to_string(),
        json!({"messages": [{"role": "user", "content": "hi"}], "max_tokens": CONTEXT}).to_string(),
        json!({"messages": [{"role": "user", "content": "hi"}], "temperature": -1.0}).to_string(),
    ];
    for body in cases {
        let reply = request(server.address, "POST", "/v1/chat/completions", &body);
        assert_eq!(reply.status, 400, "{body} -> {}", reply.body);
        assert_eq!(
            reply.json()["error"]["type"],
            "invalid_request_error",
            "{body}"
        );
    }
    let after = post(server.address, &chat("hi", 2, false));
    assert_eq!(after.status, 200, "{}", after.body);
}
