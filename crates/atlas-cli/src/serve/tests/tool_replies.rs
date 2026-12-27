//! Replies with tool calls over HTTP: a scripted model for what it says, the
//! tiny checkpoint for how the runtime takes a tool conversation.

use std::{
    collections::VecDeque,
    sync::{Arc, Mutex},
};

use atlas_core::TokenId;
use atlas_runtime::{
    GenerationControl, GenerationRequest, GenerationStopReason, RuntimeError, StreamOutput,
    StreamToken,
};
use atlas_testkit::ok;
use serde_json::{Value, json};

use super::support::{
    IM_END, THINK, THINK_END, TOOL_CALL, TOOL_CALL_END, TestServer, chat, model, post,
    tiny_streams_service, tools_tokenizer, write_checkpoint,
};
use crate::{
    chat::{session::TurnStats, stream::TokenSink, stream_set::StreamSet},
    serve::{
        Service,
        worker::{Engine, JobLoop, Launch},
    },
};

/// The tokens of a reply: text as its bytes, tags as their control tokens.
pub(super) fn tokens(reply: &str) -> Vec<u64> {
    let tags = [
        ("<tool_call>", TOOL_CALL),
        ("</tool_call>", TOOL_CALL_END),
        ("<think>", THINK),
        ("</think>", THINK_END),
    ];
    let mut tokens = Vec::new();
    let mut rest = reply;
    'text: while let Some(first) = rest.chars().next() {
        for (tag, id) in tags {
            if let Some(after) = rest.strip_prefix(tag) {
                tokens.push(u64::from(id));
                rest = after;
                continue 'text;
            }
        }
        let (character, after) = rest.split_at(first.len_utf8());
        tokens.extend(character.bytes().map(u64::from));
        rest = after;
    }
    tokens
}

/// A server whose model answers each request with the next reply, ending in
/// the stop token, or cut off by the reply's budget.
pub(super) fn scripted(replies: &[&str]) -> TestServer {
    scripted_tokens(replies.iter().map(|reply| tokens(reply)).collect())
}

pub(super) fn scripted_tokens(replies: VecDeque<Vec<u64>>) -> TestServer {
    let replies = Arc::new(Mutex::new(replies));
    let launch: Launch = Box::new(move |jobs: &mut JobLoop<'_>| {
        let mut generate = |request: GenerationRequest, sink: &mut dyn TokenSink| {
            let mut script =
                ok(replies.lock().map(|mut left| left.pop_front())).unwrap_or_default();
            script.push(u64::from(IM_END));
            let mut generated = 0_u64;
            let mut stop_reason = GenerationStopReason::StopToken;
            for token in script {
                if generated == request.max_generated_tokens() {
                    stop_reason = GenerationStopReason::TokenLimit;
                    break;
                }
                generated += 1;
                if sink.accept(token) == GenerationControl::Stop {
                    stop_reason = GenerationStopReason::Observer;
                    break;
                }
            }
            Ok(TurnStats {
                prompt_tokens: u64::try_from(request.prompt().len()).unwrap_or(0),
                reused_tokens: 0,
                generated_tokens: generated,
                stop_reason,
                prompt_nanoseconds: 0,
                total_nanoseconds: 0,
                steps: Vec::new(),
                generated_window: None,
            })
        };
        jobs(Engine::Single(&mut generate))
    });
    serving(launch)
}

/// A server with the tool-call tags in its tokenizer.
pub(super) fn serving(launch: Launch) -> TestServer {
    TestServer::start(move || {
        let mut model = model("fake", 4096);
        model.tokenizer = Arc::new(tools_tokenizer());
        model.default_max_tokens = 2048;
        Service {
            model,
            queue: 4,
            stop_token: IM_END,
            launch,
        }
    })
}

pub(super) fn tools() -> Value {
    json!([{"type": "function", "function": {"name": "read", "parameters": {
        "type": "object",
        "properties": {"path": {"type": "string"}, "limit": {"type": "integer"}},
    }}}])
}

fn request(stream: bool) -> Value {
    json!({"messages": [{"role": "user", "content": "read a.txt"}], "tools": tools(),
           "stream": stream, "stream_options": {"include_usage": true}})
}

const CALL: &str = "Looking.\n<tool_call>\n<function=read>\n<parameter=path>\n\u{e9}.txt\n\
</parameter>\n<parameter=limit>\n5\n</parameter>\n</function>\n</tool_call>\n\
<tool_call>\n<function=read>\n<parameter=path>\nb\n</parameter>\n</function>\n</tool_call>";

pub(super) fn chunks(body: &[String]) -> Vec<Value> {
    assert_eq!(body.last().map(String::as_str), Some("[DONE]"));
    body[..body.len() - 1]
        .iter()
        .map(|event| ok(serde_json::from_str::<Value>(event)))
        .collect()
}

/// The deltas of a stream, added up as a client does.
pub(super) fn assembled(chunks: &[Value]) -> (String, String, Vec<Value>, Value) {
    let (mut content, mut reasoning, mut calls) = (String::new(), String::new(), Vec::new());
    let mut reason = Value::Null;
    for chunk in chunks {
        let choice = &chunk["choices"][0];
        let delta = &choice["delta"];
        content.push_str(delta["content"].as_str().unwrap_or_default());
        reasoning.push_str(delta["reasoning_content"].as_str().unwrap_or_default());
        for call in delta["tool_calls"].as_array().into_iter().flatten() {
            assert_eq!(call["index"], json!(calls.len()));
            let mut call = call.clone();
            if let Some(map) = call.as_object_mut() {
                map.remove("index");
            }
            calls.push(call);
        }
        if !choice["finish_reason"].is_null() {
            reason = choice["finish_reason"].clone();
        }
    }
    (content, reasoning, calls, reason)
}

#[test]
fn calls_arrive_as_deltas_and_as_a_message() {
    let server = scripted(&[CALL, CALL]);
    let plain = post(server.address, &request(false)).json();
    let choice = &plain["choices"][0];
    assert_eq!(choice["finish_reason"], "tool_calls");
    assert_eq!(choice["message"]["content"], "Looking.\n");
    let calls = choice["message"]["tool_calls"].clone();
    assert_eq!(calls[0]["type"], "function");
    assert_eq!(calls[0]["function"]["name"], "read");
    assert_eq!(
        calls[0]["function"]["arguments"],
        "{\"path\": \"\u{e9}.txt\", \"limit\": 5}"
    );
    assert_eq!(calls[1]["function"]["arguments"], "{\"path\": \"b\"}");
    assert_ne!(calls[0]["id"], calls[1]["id"]);

    let reply = post(server.address, &request(true));
    assert_eq!(reply.status, 200, "{}", reply.body);
    let chunks = chunks(&reply.events());
    let (usage, chunks) = (&chunks[chunks.len() - 1], &chunks[..chunks.len() - 1]);
    assert!(usage["usage"]["completion_tokens"].as_u64() > Some(0));
    let (content, reasoning, streamed, reason) = assembled(chunks);
    assert_eq!(content, "Looking.\n");
    assert_eq!(reasoning, "");
    assert_eq!(reason, "tool_calls");
    assert_eq!(streamed.len(), 2);
    for (streamed, whole) in streamed.iter().zip(calls.as_array().into_iter().flatten()) {
        assert_eq!(streamed["function"], whole["function"]);
        // Every reply has ids of its own.
        assert_ne!(streamed["id"], whole["id"]);
    }
}

#[test]
fn think_blocks_are_reasoning_and_hold_no_calls() {
    let reply =
        "<think>I could <tool_call>\n<function=read>\n</function>\n</tool_call></think>Done.";
    let server = scripted(&[reply, reply]);
    let plain = post(server.address, &request(false)).json();
    let message = &plain["choices"][0]["message"];
    assert_eq!(message["content"], "Done.");
    assert_eq!(
        message["reasoning_content"],
        "I could <tool_call>\n<function=read>\n</function>\n</tool_call>"
    );
    assert!(message["tool_calls"].is_null());
    assert_eq!(plain["choices"][0]["finish_reason"], "stop");
    let streamed = post(server.address, &request(true));
    let chunks = chunks(&streamed.events());
    let (content, reasoning, calls, _) = assembled(&chunks[..chunks.len() - 1]);
    assert_eq!(content, "Done.");
    assert_eq!(json!(reasoning), message["reasoning_content"]);
    assert!(calls.is_empty());
}

#[test]
fn a_reply_cut_inside_a_call_keeps_its_text_and_invents_none() {
    let server = scripted(&[CALL, CALL]);
    let mut body = request(false);
    body["max_tokens"] = json!(40);
    let plain = post(server.address, &body).json();
    let message = &plain["choices"][0]["message"];
    assert_eq!(plain["choices"][0]["finish_reason"], "length");
    assert!(message["tool_calls"].is_null());
    let content = message["content"].as_str().unwrap_or_default();
    assert!(
        content.starts_with("Looking.\n<tool_call>\n<function=read>"),
        "{content}"
    );
    body["stream"] = json!(true);
    let streamed = post(server.address, &body);
    let chunks = chunks(&streamed.events());
    assert_eq!(assembled(&chunks).0, content);
}

#[test]
fn a_request_without_tools_gets_the_text_as_before() {
    let server = scripted(&[CALL, CALL]);
    // The control tokens are dropped, as every special token is.
    let expected = CALL.replace("<tool_call>", "").replace("</tool_call>", "");
    let plain = post(server.address, &chat("read a.txt", 2048, false)).json();
    assert_eq!(
        plain["choices"][0]["message"],
        json!({"role": "assistant", "content": expected})
    );
    assert_eq!(plain["choices"][0]["finish_reason"], "stop");
    let streamed = post(server.address, &chat("read a.txt", 2048, true));
    let chunks = chunks(&streamed.events());
    let (content, _, calls, reason) = assembled(&chunks);
    assert_eq!((content, reason), (expected, json!("stop")));
    assert!(calls.is_empty());
}

#[test]
fn a_max_tokens_above_the_context_is_cut_to_it() {
    let long = "a".repeat(5000);
    let server = scripted(&[&long]);
    let mut body = request(false);
    body["max_tokens"] = json!(32000);
    let reply = post(server.address, &body);
    assert_eq!(reply.status, 200, "{}", reply.body);
    let reply = reply.json();
    let prompt = reply["usage"]["prompt_tokens"].as_u64().unwrap_or(0);
    // The context of `scripted` holds 4096 rows; the last token needs none.
    assert_eq!(
        reply["usage"]["completion_tokens"].as_u64(),
        Some(4096 - prompt + 1)
    );
    assert_eq!(reply["choices"][0]["finish_reason"], "length");
    let long = json!({"messages": [{"role": "user", "content": "x".repeat(5000)}]});
    let refused = post(server.address, &long);
    assert_eq!(refused.status, 400, "{}", refused.body);
    let error = refused.json()["error"].clone();
    assert_eq!(error["code"], "context_length_exceeded");
    let message = error["message"].as_str().unwrap_or_default();
    assert!(message.contains("exceeds the context window"), "{message}");
}

#[test]
fn bytes_of_a_cut_character_stay_ahead_of_a_tag() {
    let cut = |tag: u32, rest: &str| {
        let mut script = vec![0xC3, u64::from(tag)];
        script.extend(tokens(rest));
        script
    };
    let call = "\n<function=read>\n</function>\n</tool_call>";
    let server = scripted_tokens(VecDeque::from([
        cut(TOOL_CALL, call),
        cut(THINK, "hm</think>ok"),
    ]));
    let first = post(server.address, &request(false)).json();
    let message = &first["choices"][0]["message"];
    assert_eq!(message["content"], "\u{fffd}", "{first}");
    assert_eq!(message["tool_calls"][0]["function"]["name"], "read");
    let second = post(server.address, &request(false)).json();
    let message = &second["choices"][0]["message"];
    assert_eq!(message["content"], "\u{fffd}ok", "{second}");
    assert_eq!(message["reasoning_content"], "hm");
}

/// A set of one slot that answers with the tokens of `script`.
pub(super) struct ScriptedSet {
    pub(super) script: VecDeque<u64>,
}

impl StreamSet for ScriptedSet {
    fn slots(&self) -> usize {
        1
    }

    fn prompt_chunk(&self) -> usize {
        512
    }

    fn reset(&mut self, _slot: usize) -> Result<(), RuntimeError> {
        Ok(())
    }

    fn read_prompts(&mut self, _reads: &[(usize, &[TokenId])]) -> Result<(), RuntimeError> {
        Ok(())
    }

    fn step(&mut self, tokens: &[StreamToken]) -> Result<Vec<StreamOutput>, RuntimeError> {
        let token = self.script.pop_front().unwrap_or(u64::from(IM_END));
        Ok(tokens
            .iter()
            .map(|_| StreamOutput::Token(Ok(TokenId::new(token))))
            .collect())
    }

    fn rebuild(&mut self) -> Result<(), RuntimeError> {
        Ok(())
    }
}

#[test]
fn several_streams_read_calls_too() {
    let launch: Launch = Box::new(move |jobs: &mut JobLoop<'_>| {
        let mut set = ScriptedSet {
            script: tokens(CALL).into(),
        };
        jobs(Engine::Streams(&mut set))
    });
    let server = serving(launch);
    let reply = post(server.address, &request(false)).json();
    let choice = &reply["choices"][0];
    assert_eq!(choice["finish_reason"], "tool_calls", "{reply}");
    assert_eq!(choice["message"]["content"], "Looking.\n");
    let calls = choice["message"]["tool_calls"].as_array().map(Vec::len);
    assert_eq!(calls, Some(2));
}

const CONTEXT: u64 = 2048;

/// The first turn of a tool conversation, then that turn's reply as a call
/// and its result.
fn two_turns(address: std::net::SocketAddr) -> (Value, Value) {
    let mut body = request(false);
    body["max_tokens"] = json!(6);
    let first = post(address, &body);
    assert_eq!(first.status, 200, "{}", first.body);
    let first = first.json();
    let content = first["choices"][0]["message"]["content"].clone();
    let history = [
        json!({"role": "assistant", "content": content, "tool_calls": [{"id": "c1",
            "type": "function", "function": {"name": "read", "arguments": "{\"path\":\"a\"}"}}]}),
        json!({"role": "tool", "tool_call_id": "c1", "content": "alpha"}),
    ];
    if let Some(messages) = body["messages"].as_array_mut() {
        messages.extend(history);
    }
    let second = post(address, &body);
    assert_eq!(second.status, 200, "{}", second.body);
    (first, second.json())
}

#[test]
fn a_tool_turn_reuses_the_prefix_and_two_streams_agree() {
    let root = ok(tempfile::tempdir());
    write_checkpoint(root.path());
    let serve = |streams| {
        let path = root.path().to_path_buf();
        TestServer::start(move || tiny_streams_service(&path, CONTEXT, streams, 4))
    };
    let (first, second) = two_turns(serve(1).address);
    let prompt = first["usage"]["prompt_tokens"].as_u64().unwrap_or(0);
    let reused = second["atlas"]["reused_prompt_tokens"]
        .as_u64()
        .unwrap_or(0);
    eprintln!(
        "first prompt {prompt} tokens, second {} with {reused} reused",
        second["usage"]["prompt_tokens"]
    );
    assert!(reused >= prompt, "{second}");
    let (one, two) = two_turns(serve(2).address);
    assert_eq!(one["atlas"]["token_ids"], first["atlas"]["token_ids"]);
    assert_eq!(two["atlas"]["token_ids"], second["atlas"]["token_ids"]);
}
