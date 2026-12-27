//! Replies read by `ReplyParser`. The calls of the fixture are what the
//! checkpoint's `qwen4_detector.py` reads; `content` is the detector's too,
//! except where it would drop text (`detector_content` differs).

use std::path::PathBuf;

use atlas_tokenizer::{ReplyParser, ReplyPiece, ToolDefinition};
use serde::Deserialize;

use super::support::ok;

#[derive(Deserialize)]
struct Case {
    name: String,
    reply: String,
    calls: Vec<(String, String)>,
    content: String,
    detector_content: String,
}

#[derive(Deserialize)]
struct Fixture {
    tools: Vec<String>,
    cases: Vec<Case>,
}

fn fixture() -> Fixture {
    let path =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/tokenizer/qwen_reply_golden.json");
    ok(serde_json::from_slice(&ok(std::fs::read(path))))
}

/// The text and the calls a reply arriving in `parts` amounts to.
fn read(tools: &[ToolDefinition], parts: &[&str]) -> (String, Vec<(String, String)>) {
    let mut parser = ReplyParser::new(tools);
    let mut pieces = Vec::new();
    for part in parts {
        pieces.extend(parser.push(part));
    }
    pieces.extend(parser.finish());
    assert!(parser.finish().is_empty());
    let mut text = String::new();
    let mut calls = Vec::new();
    for piece in pieces {
        match piece {
            ReplyPiece::Text(part) => {
                assert!(!part.is_empty());
                text.push_str(&part);
            }
            ReplyPiece::Call { name, arguments } => calls.push((name, arguments)),
        }
    }
    (text, calls)
}

fn definitions(tools: &[String]) -> Vec<ToolDefinition> {
    tools
        .iter()
        .map(|tool| ok(ToolDefinition::from_json(tool)))
        .collect()
}

#[test]
fn replies_read_as_the_reference_detector_reads_them_at_every_split() {
    let fixture = fixture();
    let tools = definitions(&fixture.tools);
    assert!(fixture.cases.len() >= 40);
    for case in &fixture.cases {
        let reply = case.reply.as_str();
        let wanted = (case.content.clone(), case.calls.clone());
        assert_eq!(read(&tools, &[reply]), wanted, "{}", case.name);
        let places: Vec<usize> = reply.char_indices().map(|(at, _)| at).collect();
        for &at in &places {
            let (head, tail) = reply.split_at(at);
            assert_eq!(read(&tools, &[head, tail]), wanted, "{} at {at}", case.name);
        }
        let characters: Vec<String> = reply.chars().map(String::from).collect();
        let characters: Vec<&str> = characters.iter().map(String::as_str).collect();
        assert_eq!(
            read(&tools, &characters),
            wanted,
            "{} by character",
            case.name
        );
        // Where the detector would drop text, this parser keeps more of it.
        assert!(
            case.content.len() >= case.detector_content.len() || case.name == "empty_name",
            "{}",
            case.name
        );
    }
}

#[test]
fn text_is_held_back_only_while_it_could_open_a_call() {
    let mut parser = ReplyParser::new(&[]);
    assert_eq!(parser.push("a <"), [ReplyPiece::Text("a ".to_owned())]);
    assert_eq!(parser.push("b"), [ReplyPiece::Text("<b".to_owned())]);
    assert_eq!(parser.push("<tool_call"), []);
    assert_eq!(parser.push(">"), []);
    assert_eq!(
        parser.push("x"),
        [
            ReplyPiece::Text("<tool_call>".to_owned()),
            ReplyPiece::Text("x".to_owned())
        ]
    );
}

#[test]
fn whitespace_between_calls_is_dropped_for_good() {
    let call = "<tool_call>\n<function=f>\n</function>\n</tool_call>";
    let (text, calls) = read(&[], &[call, "\n\n", call, " end"]);
    assert_eq!(calls.len(), 2);
    assert_eq!(text, " end");
}

/// A value is never changed: an integer beyond a float's reach, or a float
/// too large to say which integer it is.
#[test]
fn large_numbers_keep_their_value() {
    let tool = r#"{"type":"function","function":{"name":"f","parameters":{"properties":{"i":{"type":"integer"},"n":{"type":"number"}}}}}"#;
    let tools = [ok(ToolDefinition::from_json(tool))];
    let typed = |name: &str, raw: &str| {
        let reply = format!(
            "<tool_call>\n<function=f>\n<parameter={name}>\n{raw}\n</parameter>\n</function>\n</tool_call>"
        );
        read(&tools, &[&reply]).1.remove(0).1
    };
    for (raw, arguments) in [
        ("-9223372036854775809", r#"{"i": -9223372036854775809}"#),
        ("100000000000000000000", r#"{"i": 100000000000000000000}"#),
        ("9007199254740991.0", r#"{"i": 9007199254740991}"#),
        ("9007199254740993.0", r#"{"i": "9007199254740993.0"}"#),
        ("1e20", r#"{"i": "1e20"}"#),
        ("1e40", r#"{"i": "1e40"}"#),
    ] {
        assert_eq!(typed("i", raw), arguments, "{raw}");
    }
    assert_eq!(typed("n", "1e20"), r#"{"n": 1e+20}"#);
    assert_eq!(typed("n", "1e400"), r#"{"n": "1e400"}"#);
}

#[test]
fn a_call_is_returned_as_soon_as_it_closes() {
    let tool = r#"{"type":"function","function":{"name":"f","parameters":{"properties":{"n":{"type":"integer"}}}}}"#;
    let mut parser = ReplyParser::new(&[ok(ToolDefinition::from_json(tool))]);
    assert_eq!(
        parser.push(
            "<tool_call>\n<function=f>\n<parameter=n>\n5\n</parameter>\n</function>\n</tool_call"
        ),
        []
    );
    assert_eq!(
        parser.push(">"),
        [ReplyPiece::Call {
            name: "f".to_owned(),
            arguments: r#"{"n": 5}"#.to_owned()
        }]
    );
    assert!(parser.finish().is_empty());
}
