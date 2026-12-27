//! The thinking switch of a request, and the prompt it gives.

use std::{fs, path::PathBuf};

use atlas_testkit::ok;
use atlas_tokenizer::{ChatFormat, ChatRenderOptions, ReasoningEffort, render_chat};
use serde::Deserialize;
use serde_json::{Value, json};

use crate::{
    model_family::ModelFamily,
    serve::{
        request::{ChatRequest, parse},
        thinking::render_options,
    },
};

fn body(extra: &Value) -> Vec<u8> {
    let mut body = json!({"messages": [{"role": "user", "content": "hi"}]});
    if let (Value::Object(map), Value::Object(more)) = (&mut body, extra) {
        map.extend(more.clone());
    }
    body.to_string().into_bytes()
}

fn request(extra: &Value, format: ChatFormat) -> ChatRequest {
    match parse(&body(extra), "model-a", format) {
        Ok(value) => value,
        Err(error) => panic!("{extra} was refused: {error:?}"),
    }
}

fn level(extra: &Value) -> Option<ReasoningEffort> {
    request(extra, ChatFormat::ChatMl).thinking
}

fn refused(extra: &Value) -> (Option<&'static str>, String) {
    match parse(&body(extra), "model-a", ChatFormat::ChatMl) {
        Ok(value) => panic!("{extra} was accepted: {value:?}"),
        Err(error) => {
            assert_eq!(error.status, 400);
            (error.param, error.message)
        }
    }
}

const NAMES: [(&str, Option<ReasoningEffort>); 8] = [
    ("none", None),
    ("off", None),
    ("minimal", Some(ReasoningEffort::Low)),
    ("low", Some(ReasoningEffort::Low)),
    ("medium", Some(ReasoningEffort::High)),
    ("high", Some(ReasoningEffort::High)),
    ("xhigh", Some(ReasoningEffort::XHigh)),
    ("max", Some(ReasoningEffort::XHigh)),
];

fn enable(value: bool) -> Value {
    json!({"enable_thinking": value})
}

#[test]
fn a_request_with_neither_field_has_thinking_off() {
    for extra in [
        json!({}),
        json!({"reasoning_effort": null, "chat_template_kwargs": null}),
        json!({"chat_template_kwargs": {}}),
        json!({"chat_template_kwargs": {"enable_thinking": null, "preserve_thinking": false}}),
    ] {
        assert_eq!(level(&extra), None, "{extra}");
    }
}

#[test]
fn every_effort_and_switch_maps_to_its_level_or_is_a_conflict() {
    assert_eq!(level(&json!({"chat_template_kwargs": enable(false)})), None);
    assert_eq!(
        level(&json!({"chat_template_kwargs": enable(true)})),
        Some(ReasoningEffort::High)
    );
    for (name, expected) in NAMES {
        assert_eq!(
            level(&json!({"reasoning_effort": name})),
            expected,
            "{name}"
        );
        for switch in [false, true] {
            let extra = json!({"reasoning_effort": name,
                               "chat_template_kwargs": enable(switch)});
            if switch == expected.is_some() {
                assert_eq!(level(&extra), expected, "{extra}");
            } else {
                let (param, message) = refused(&extra);
                assert_eq!(param, Some("chat_template_kwargs"), "{extra}");
                assert!(message.contains("contradicts"), "{message}");
            }
        }
    }
}

#[test]
fn values_that_are_not_accepted_are_refused() {
    for effort in [
        json!("maximum"),
        json!("High"),
        json!(""),
        json!(3),
        json!(true),
    ] {
        let (param, message) = refused(&json!({"reasoning_effort": effort}));
        assert_eq!(param, Some("reasoning_effort"));
        assert!(
            message.contains("none, off, minimal, low, medium, high, xhigh or max"),
            "{message}"
        );
    }
    for kwargs in [
        json!("x"),
        json!([true]),
        json!({"enable_thinking": "false"}),
        json!({"enable_thinking": 1}),
    ] {
        let (param, _) = refused(&json!({"chat_template_kwargs": kwargs}));
        assert_eq!(param, Some("chat_template_kwargs"), "{kwargs}");
    }
}

#[test]
fn the_deepseek_families_ignore_both_fields() {
    for family in [ModelFamily::DeepSeekV4, ModelFamily::DeepSeekV41] {
        let served = family.render_options();
        for extra in [
            json!({"reasoning_effort": "high", "chat_template_kwargs": enable(true)}),
            json!({"reasoning_effort": 7, "chat_template_kwargs": "x"}),
            json!({"reasoning_effort": "low", "chat_template_kwargs": enable(false)}),
        ] {
            assert_eq!(request(&extra, served.format).thinking, None, "{extra}");
        }
        assert_eq!(render_options(&served, None), served);
    }
}

#[derive(Deserialize)]
struct Case {
    name: String,
    effort: String,
    messages: Value,
    /// Each as text: the order of its keys is part of the prompt.
    tools: Vec<String>,
    prompt: String,
}

/// From a request body to the text the model reads.
#[test]
fn requests_render_as_the_encoder_renders_them() {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../atlas-tokenizer/tests/tokenizer/qwen_thinking_golden.json");
    let cases: Vec<Case> = ok(serde_json::from_slice(&ok(fs::read(path))));
    let served: ChatRenderOptions = ModelFamily::Qwen4.render_options();
    for case in cases {
        let body = format!(
            r#"{{"messages":{},"tools":[{}],"reasoning_effort":"{}"}}"#,
            case.messages,
            case.tools.join(","),
            case.effort
        );
        let request = match parse(body.as_bytes(), "model-a", ChatFormat::ChatMl) {
            Ok(value) => value,
            Err(error) => panic!("{}: {error:?}", case.name),
        };
        let options = render_options(&served, request.thinking);
        assert_eq!(
            ok(render_chat(&request.messages, &options)),
            case.prompt,
            "{}",
            case.name
        );
    }
}
