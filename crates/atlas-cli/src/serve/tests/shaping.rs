use serde_json::{Value, json};

use crate::serve::{
    job::{Finish, FinishReason},
    response::{self, Header},
    stops::StopMatcher,
};

fn header() -> Header {
    Header {
        id: "chatcmpl-1".to_owned(),
        created: 7,
        model: "m".to_owned(),
    }
}

fn finish(reason: FinishReason) -> Finish {
    Finish {
        reason,
        prompt_tokens: 10,
        reused_prompt_tokens: 4,
        completion_tokens: 3,
        queue_ms: 0.5,
        ttft_ms: Some(12.5),
        tokens_per_second: Some(40.0),
        token_ids: vec![1, 2, 3],
    }
}

fn data(event: &str) -> Value {
    let Some(payload) = event.strip_prefix("data: ") else {
        panic!("not an SSE data event: {event:?}");
    };
    match serde_json::from_str(payload.trim_end()) {
        Ok(value) => value,
        Err(error) => panic!("{payload}: {error}"),
    }
}

#[test]
fn completion_has_usage_and_atlas_extras() {
    let body = response::completion(&header(), "hello", &finish(FinishReason::Length));
    assert_eq!(body["object"], "chat.completion");
    assert_eq!(body["id"], "chatcmpl-1");
    assert_eq!(body["created"], 7);
    assert_eq!(
        body["choices"][0]["message"],
        json!({"role": "assistant", "content": "hello"})
    );
    assert_eq!(body["choices"][0]["finish_reason"], "length");
    assert_eq!(
        body["usage"],
        json!({"prompt_tokens": 10, "completion_tokens": 3, "total_tokens": 13})
    );
    assert_eq!(body["atlas"]["reused_prompt_tokens"], 4);
    assert_eq!(body["atlas"]["ttft_ms"], 12.5);
    assert_eq!(body["atlas"]["tokens_per_second"], 40.0);
}

#[test]
fn chunks_and_closing_events_follow_the_stream_shape() {
    let first = response::event(&response::chunk(
        &header(),
        json!({"role": "assistant", "content": ""}),
        None,
    ));
    assert!(first.ends_with("\n\n"));
    let first = data(&first);
    assert_eq!(first["object"], "chat.completion.chunk");
    assert!(first["choices"][0]["finish_reason"].is_null());

    let closing = response::closing_events(&header(), &finish(FinishReason::Stop), true);
    let events: Vec<&str> = closing.split_inclusive("\n\n").collect();
    assert_eq!(events.len(), 3);
    let last = data(events[0]);
    assert_eq!(last["choices"][0]["finish_reason"], "stop");
    assert_eq!(last["choices"][0]["delta"], json!({}));
    assert_eq!(last["atlas"]["token_ids"], json!([1, 2, 3]));
    let usage = data(events[1]);
    assert_eq!(usage["choices"], json!([]));
    assert_eq!(usage["usage"]["total_tokens"], 13);
    assert_eq!(events[2], response::DONE);

    let without = response::closing_events(&header(), &finish(FinishReason::Length), false);
    assert_eq!(without.split_inclusive("\n\n").count(), 2);
}

#[test]
fn models_lists_the_one_model() {
    let body = response::models("Qwen4", 5);
    assert_eq!(body["object"], "list");
    assert_eq!(body["data"][0]["id"], "Qwen4");
    assert_eq!(body["data"].as_array().map(Vec::len), Some(1));
}

#[test]
fn stop_matcher_holds_back_partial_matches() {
    let mut matcher = StopMatcher::new(vec!["END".to_owned()]);
    assert_eq!(matcher.push("abc E"), ("abc ".to_owned(), false));
    assert_eq!(matcher.push("N"), (String::new(), false));
    assert_eq!(matcher.push("Xy"), ("ENXy".to_owned(), false));
    assert_eq!(matcher.push("zzEN"), ("zz".to_owned(), false));
    assert_eq!(matcher.push("D tail"), (String::new(), true));
}

#[test]
fn stop_matcher_takes_the_earliest_stop_and_flushes_the_rest() {
    let mut matcher = StopMatcher::new(vec!["world".to_owned(), "lo".to_owned()]);
    assert_eq!(matcher.push("hello world"), ("hel".to_owned(), true));
    let mut open = StopMatcher::new(vec!["\n\n".to_owned()]);
    assert_eq!(open.push("line\n"), ("line".to_owned(), false));
    assert_eq!(open.finish(), "\n");
    let mut none = StopMatcher::new(Vec::new());
    assert_eq!(none.push("é"), ("é".to_owned(), false));
}

#[test]
fn stop_matcher_respects_character_boundaries() {
    let mut matcher = StopMatcher::new(vec!["éx".to_owned()]);
    assert_eq!(matcher.push("aé"), ("a".to_owned(), false));
    assert_eq!(matcher.push("y"), ("éy".to_owned(), false));
    assert_eq!(matcher.push("éx"), (String::new(), true));
}
