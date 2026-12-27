//! Replies that start in a think block, over HTTP: a scripted model for what
//! it says, the tiny checkpoint for what the runtime reuses.

use std::{collections::VecDeque, path::Path};

use atlas_testkit::ok;
use serde_json::{Value, json};

use super::{
    support::{
        THINK_END, TestServer, chat, post, tiny_service, tiny_streams_service, write_checkpoint,
    },
    tool_replies::{
        ScriptedSet, assembled, chunks, scripted, scripted_tokens, serving, tokens, tools,
    },
};
use crate::serve::worker::{Engine, JobLoop, Launch};

/// What a client got of one reply.
#[derive(Debug, PartialEq)]
struct Got {
    content: String,
    reasoning: String,
    calls: usize,
    finish: String,
}

fn got(content: &str, reasoning: &str, calls: usize, finish: &str) -> Got {
    Got {
        content: content.to_owned(),
        reasoning: reasoning.to_owned(),
        calls,
        finish: finish.to_owned(),
    }
}

fn thinking(with_tools: bool) -> Value {
    let mut body = json!({"messages": [{"role": "user", "content": "q"}],
                          "reasoning_effort": "low"});
    if with_tools {
        body["tools"] = tools();
    }
    body
}

/// The reply to `body`, whole and streamed; both must agree.
fn both(server: &TestServer, body: &Value) -> Got {
    let mut body = body.clone();
    body["stream"] = json!(false);
    let whole = post(server.address, &body);
    assert_eq!(whole.status, 200, "{}", whole.body);
    let whole = whole.json();
    let message = &whole["choices"][0]["message"];
    let calls = message["tool_calls"].as_array().map_or(0, Vec::len);
    let text = |value: &Value| value.as_str().unwrap_or_default().to_owned();
    let reply = Got {
        content: text(&message["content"]),
        reasoning: text(&message["reasoning_content"]),
        calls,
        finish: text(&whole["choices"][0]["finish_reason"]),
    };
    // No reasoning, no field.
    let field = message.get("reasoning_content").is_some();
    assert_eq!(field, !reply.reasoning.is_empty(), "{whole}");
    body["stream"] = json!(true);
    let streamed = post(server.address, &body);
    assert_eq!(streamed.status, 200, "{}", streamed.body);
    let chunks = chunks(&streamed.events());
    // Reasoning never comes after the content it was ahead of.
    let (content, reasoning, streamed_calls, finish) = assembled(&chunks);
    assert_eq!(
        reply,
        Got {
            content,
            reasoning,
            calls: streamed_calls.len(),
            finish: text(&finish),
        }
    );
    reply
}

/// One scripted reply, asked for whole and streamed.
fn reply_to(script: &str, body: &Value) -> Got {
    let server = scripted(&[script, script]);
    both(&server, body)
}

#[test]
fn a_reply_starts_inside_the_block_with_and_without_tools() {
    for with_tools in [false, true] {
        assert_eq!(
            reply_to("a plan</think>\nthe answer", &thinking(with_tools)),
            got("\nthe answer", "a plan", 0, "stop")
        );
    }
}

#[test]
fn thinking_off_without_tools_reads_no_think_tags() {
    let mut body = chat("q", 64, false);
    body["reasoning_effort"] = json!("none");
    assert_eq!(
        reply_to("<think>a</think>b", &body),
        got("ab", "", 0, "stop")
    );
}

#[test]
fn an_immediate_end_gives_no_reasoning() {
    for with_tools in [false, true] {
        assert_eq!(
            reply_to("</think>yes", &thinking(with_tools)),
            got("yes", "", 0, "stop")
        );
    }
}

#[test]
fn think_tags_after_the_first_block_open_another_and_never_show() {
    let script = "<think>a</think>b</think><think>c</think>d";
    for with_tools in [false, true] {
        assert_eq!(
            reply_to(script, &thinking(with_tools)),
            got("bd", "ac", 0, "stop")
        );
    }
}

#[test]
fn a_reply_cut_inside_the_block_has_reasoning_and_no_content() {
    for with_tools in [false, true] {
        let mut body = thinking(with_tools);
        body["max_tokens"] = json!(5);
        assert_eq!(
            reply_to("abcdefgh</think>x", &body),
            got("", "abcde", 0, "length")
        );
    }
}

#[test]
fn stop_strings_apply_to_the_content_only() {
    for with_tools in [false, true] {
        let mut body = thinking(with_tools);
        body["stop"] = json!(["STOP"]);
        assert_eq!(
            reply_to("no STOP here</think>yes STOP no", &body),
            got("yes ", "no STOP here", 0, "stop")
        );
        // The start of a stop string at the end of the reasoning is kept there.
        assert_eq!(
            reply_to("go ST</think>OP", &body),
            got("OP", "go ST", 0, "stop")
        );
    }
}

#[test]
fn calls_are_read_from_the_content_only() {
    let call = "<tool_call>\n<function=read>\n</function>\n</tool_call>";
    let script = format!("I may {call}</think>{call}");
    assert_eq!(
        reply_to(&script, &thinking(true)),
        got("", &format!("I may {call}"), 1, "tool_calls")
    );
    // Without tools the control tokens are dropped, as every special token is.
    let dropped = call.replace("<tool_call>", "").replace("</tool_call>", "");
    assert_eq!(
        reply_to(&script, &thinking(false)),
        got(&dropped, &format!("I may {dropped}"), 0, "stop")
    );
}

#[test]
fn characters_stay_whole_on_their_side_of_the_tag() {
    let text = "\u{e9}\u{20ac}\u{1f980}";
    for with_tools in [false, true] {
        assert_eq!(
            reply_to(&format!("{text}</think>{text}"), &thinking(with_tools)),
            got(text, text, 0, "stop")
        );
        // A character cut by the tag ends ahead of it.
        let mut script = vec![0xC3, u64::from(THINK_END)];
        script.extend(tokens("ok"));
        let server = scripted_tokens(VecDeque::from([script.clone(), script]));
        assert_eq!(
            both(&server, &thinking(with_tools)),
            got("ok", "\u{fffd}", 0, "stop")
        );
    }
}

/// The boundary is the control token, as in the checkpoint's parser; the same
/// characters spelled out over several tokens are text.
#[test]
fn a_tag_spelled_out_in_pieces_is_text() {
    let mut script: Vec<u64> = "a</think>b".bytes().map(u64::from).collect();
    script.push(u64::from(THINK_END));
    script.extend(tokens("c"));
    let server = scripted_tokens(VecDeque::from([script.clone(), script]));
    assert_eq!(
        both(&server, &thinking(false)),
        got("c", "a</think>b", 0, "stop")
    );
}

#[test]
fn several_streams_send_reasoning_apart() {
    for with_tools in [false, true] {
        let launch: Launch = Box::new(move |jobs: &mut JobLoop<'_>| {
            let mut set = ScriptedSet {
                script: tokens("no STOP</think>yes STOP no").into(),
            };
            jobs(Engine::Streams(&mut set))
        });
        let server = serving(launch);
        let mut body = thinking(with_tools);
        body["stop"] = json!("STOP");
        let reply = post(server.address, &body).json();
        let message = &reply["choices"][0]["message"];
        assert_eq!(message["reasoning_content"], "no STOP", "{reply}");
        assert_eq!(message["content"], "yes ", "{reply}");
    }
}

const CONTEXT: u64 = 2048;

fn tiny(root: &Path) -> TestServer {
    let root = root.to_path_buf();
    TestServer::start(move || tiny_service(&root, CONTEXT))
}

fn ask(server: &TestServer, messages: &[Value], effort: Option<&str>) -> Value {
    let mut body = json!({"messages": messages, "max_tokens": 3});
    if let Some(effort) = effort {
        body["reasoning_effort"] = json!(effort);
    }
    let reply = post(server.address, &body);
    assert_eq!(reply.status, 200, "{}", reply.body);
    reply.json()
}

fn number(value: &Value) -> u64 {
    value.as_u64().unwrap_or_else(|| panic!("{value}"))
}

#[test]
fn two_streams_think_as_one_stream_does() {
    let root = ok(tempfile::tempdir());
    write_checkpoint(root.path());
    let path = root.path().to_path_buf();
    let two = TestServer::start(move || tiny_streams_service(&path, CONTEXT, 2, 4));
    let one = tiny(root.path());
    let question = [json!({"role": "user", "content": "hello"})];
    let (a, b) = (
        ask(&one, &question, Some("xhigh")),
        ask(&two, &question, Some("xhigh")),
    );
    assert_eq!(a["atlas"]["token_ids"], b["atlas"]["token_ids"]);
    assert_eq!(a["choices"][0]["message"], b["choices"][0]["message"]);
    assert_eq!(a["usage"], b["usage"]);
}

#[test]
fn off_is_the_prompt_of_a_request_that_does_not_ask() {
    let root = ok(tempfile::tempdir());
    write_checkpoint(root.path());
    let server = tiny(root.path());
    let question = [json!({"role": "user", "content": "hello"})];
    let plain = ask(&server, &question, None);
    let off = ask(&server, &question, Some("none"));
    assert_eq!(plain["atlas"]["token_ids"], off["atlas"]["token_ids"]);
    assert_eq!(plain["usage"], off["usage"]);
    // Only the closing tag is missing: "low" and "off" are as long, byte for byte.
    let low = ask(&server, &question, Some("low"));
    assert_eq!(
        number(&low["usage"]["prompt_tokens"]) + 1,
        number(&plain["usage"]["prompt_tokens"])
    );
}

/// The first turn of a conversation, sampled so that seeds give other replies.
fn open(server: &TestServer, question: &Value, seed: u64) -> Value {
    let body = json!({"messages": [question], "max_tokens": 3, "reasoning_effort": "low",
                      "temperature": 50.0, "seed": seed});
    let reply = post(server.address, &body);
    assert_eq!(reply.status, 200, "{}", reply.body);
    reply.json()
}

/// A seed whose reply is printable ASCII in the two tokens the server keeps
/// of it, so that the client can send it back as it was generated.
fn readable(server: &TestServer, question: &Value) -> (u64, Value) {
    for seed in 0..200 {
        let reply = open(server, question, seed);
        let ids = reply["atlas"]["token_ids"].as_array().cloned();
        let ids = ids.unwrap_or_default();
        let printable = |id: &Value| (33..127).contains(&number(id));
        if ids.len() == 3 && ids[..2].iter().all(printable) {
            return (seed, reply);
        }
    }
    panic!("no readable reply");
}

#[test]
fn a_follow_up_goes_on_from_the_prompt_before() {
    let root = ok(tempfile::tempdir());
    write_checkpoint(root.path());
    let server = tiny(root.path());
    let question = json!({"role": "user", "content": "hello"});
    let (seed, first) = readable(&server, &question);
    let prompt = number(&first["usage"]["prompt_tokens"]);
    let message = &first["choices"][0]["message"];
    assert_eq!(first["choices"][0]["finish_reason"], "length");
    assert_eq!(message["content"], "");
    let more = json!({"role": "user", "content": "more"});
    let history = |reply: Value| [question.clone(), reply, more.clone()];
    let kept = history(message.clone());
    let dropped = history(json!({"role": "assistant", "content": message["content"]}));
    for (name, messages, reused) in [("kept", &kept, prompt + 2), ("dropped", &dropped, prompt)] {
        let held = tiny(root.path());
        let again = open(&held, &question, seed);
        assert_eq!(again["atlas"]["token_ids"], first["atlas"]["token_ids"]);
        let next = ask(&held, messages, Some("low"));
        let fresh = ask(&tiny(root.path()), messages, Some("low"));
        assert_eq!(fresh["atlas"]["reused_prompt_tokens"], 0);
        assert_eq!(next["atlas"]["token_ids"], fresh["atlas"]["token_ids"]);
        assert_eq!(
            next["choices"][0]["message"],
            fresh["choices"][0]["message"]
        );
        let got = number(&next["atlas"]["reused_prompt_tokens"]);
        eprintln!(
            "reasoning {name}: first prompt {prompt} tokens, follow-up {} with {got} reused",
            next["usage"]["prompt_tokens"]
        );
        assert_eq!(got, reused, "{name}");
    }
    // Another level changes the first line.
    open(&server, &question, seed);
    let other = ask(&server, &kept, Some("high"));
    assert_eq!(other["atlas"]["reused_prompt_tokens"], 0);
}
