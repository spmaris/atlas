//! The string cases need no model files; the id cases need
//! `ATLAS_DEEPSEEK_V4_ROOT`.

use std::path::PathBuf;

use atlas_tokenizer::{
    ChatFeature, ChatMessage, ChatRenderOptions, ChatRole, ChatTemplateError,
    END_OF_SENTENCE_TOKEN, ReasoningEffort, ThinkingMode, Tokenizer, render_chat,
};
use serde::Deserialize;

use super::support::ok;

#[derive(Deserialize)]
struct CaseMessage {
    role: String,
    content: String,
    reasoning: Option<String>,
}

#[derive(Deserialize)]
struct Case {
    name: String,
    messages: Vec<CaseMessage>,
    thinking_mode: String,
    drop_thinking: bool,
    add_bos: bool,
    expected: Option<String>,
    error: Option<String>,
    ids: Option<Vec<u32>>,
}

#[derive(Deserialize)]
struct Fixture {
    cases: Vec<Case>,
}

fn load_fixture() -> Fixture {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/tokenizer/chat_golden.json");
    let bytes = ok(std::fs::read(path));
    ok(serde_json::from_slice(&bytes))
}

fn message(source: &CaseMessage) -> ChatMessage {
    match source.role.as_str() {
        "system" => ChatMessage::system(source.content.clone()),
        "user" => ChatMessage::user(source.content.clone()),
        "assistant" => ChatMessage::assistant(source.content.clone(), source.reasoning.clone()),
        other => panic!("fixture role {other} is not supported"),
    }
}

fn render_case(case: &Case) -> Result<String, ChatTemplateError> {
    let messages: Vec<ChatMessage> = case.messages.iter().map(message).collect();
    let thinking_mode = match case.thinking_mode.as_str() {
        "chat" => ThinkingMode::Chat,
        "thinking" => ThinkingMode::Thinking,
        other => panic!("fixture thinking mode {other} is not supported"),
    };
    let options = ChatRenderOptions {
        thinking_mode,
        drop_thinking: case.drop_thinking,
        add_bos: case.add_bos,
        ..ChatRenderOptions::default()
    };
    render_chat(&messages, &options)
}

#[test]
fn rendering_matches_upstream_exactly() {
    let fixture = load_fixture();
    assert!(fixture.cases.len() >= 150, "fixture has too few cases");
    let mut failures = Vec::new();
    for case in &fixture.cases {
        match (&case.expected, &case.error) {
            (Some(expected), None) => match render_case(case) {
                Ok(rendered) if &rendered == expected => {}
                _ => failures.push(case.name.clone()),
            },
            (None, Some(_)) => {
                if render_case(case).is_ok() {
                    failures.push(case.name.clone());
                }
            }
            _ => failures.push(case.name.clone()),
        }
    }
    assert!(
        failures.is_empty(),
        "{} failures: {failures:?}",
        failures.len()
    );
}

#[test]
fn defaults_render_one_user_turn() {
    let rendered = ok(render_chat(
        &[ChatMessage::user("What is 2+2?")],
        &ChatRenderOptions::default(),
    ));
    assert_eq!(
        rendered,
        "<｜begin▁of▁sentence｜><｜User｜>What is 2+2?<｜Assistant｜></think>"
    );
    assert_eq!(END_OF_SENTENCE_TOKEN, "<｜end▁of▁sentence｜>");
}

#[test]
fn assistant_turns_close_with_end_of_sentence() {
    let rendered = ok(render_chat(
        &[
            ChatMessage::user("a"),
            ChatMessage::assistant("b", None),
            ChatMessage::user("c"),
        ],
        &ChatRenderOptions::default(),
    ));
    assert_eq!(
        rendered,
        "<｜begin▁of▁sentence｜><｜User｜>a<｜Assistant｜></think>b<｜end▁of▁sentence｜><｜User｜>c<｜Assistant｜></think>"
    );
}

fn refused_with(messages: &[ChatMessage], options: &ChatRenderOptions) -> ChatTemplateError {
    match render_chat(messages, options) {
        Ok(rendered) => panic!("should have been refused, rendered {rendered:?}"),
        Err(error) => error,
    }
}

#[test]
fn unsupported_roles_are_refused() {
    let options = ChatRenderOptions::default();
    for role in [ChatRole::Developer, ChatRole::LatestReminder] {
        let error = refused_with(&[ChatMessage::new(role, "x")], &options);
        assert_eq!(error, ChatTemplateError::UnsupportedRole { role });
    }
    let error = refused_with(&[ChatMessage::new(ChatRole::Tool, "x")], &options);
    assert_eq!(
        error,
        ChatTemplateError::UnsupportedFeature {
            feature: ChatFeature::ToolResults
        }
    );
}

#[test]
fn unsupported_message_features_are_refused() {
    let options = ChatRenderOptions::default();
    for feature in [
        ChatFeature::Tools,
        ChatFeature::ToolCalls,
        ChatFeature::ToolResults,
        ChatFeature::ResponseFormat,
        ChatFeature::Task,
        ChatFeature::WithoutEndOfSentence,
    ] {
        let message = ChatMessage::user("x").requesting(feature);
        let error = refused_with(&[message], &options);
        assert_eq!(error, ChatTemplateError::UnsupportedFeature { feature });
        assert!(error.to_string().contains(feature.name()));
    }
}

#[test]
fn context_and_reasoning_effort_are_refused() {
    let messages = [ChatMessage::user("x")];
    let with_context = ChatRenderOptions {
        context: vec![ChatMessage::user("before")],
        ..ChatRenderOptions::default()
    };
    assert_eq!(
        refused_with(&messages, &with_context),
        ChatTemplateError::UnsupportedFeature {
            feature: ChatFeature::Context
        }
    );
    for effort in [ReasoningEffort::High, ReasoningEffort::Max] {
        let with_effort = ChatRenderOptions {
            reasoning_effort: Some(effort),
            ..ChatRenderOptions::default()
        };
        assert_eq!(
            refused_with(&messages, &with_effort),
            ChatTemplateError::UnsupportedFeature {
                feature: ChatFeature::ReasoningEffort
            }
        );
    }
}

#[test]
fn a_refused_message_anywhere_refuses_the_conversation() {
    let messages = [
        ChatMessage::system("s"),
        ChatMessage::user("u"),
        ChatMessage::new(ChatRole::Developer, "d"),
    ];
    assert_eq!(
        refused_with(&messages, &ChatRenderOptions::default()),
        ChatTemplateError::UnsupportedRole {
            role: ChatRole::Developer
        }
    );
}

#[test]
#[ignore = "requires ATLAS_DEEPSEEK_V4_ROOT (local DeepSeek-V4-Flash tokenizer.json)"]
fn rendered_prompts_encode_to_hugging_face_ids() {
    let path = match std::env::var_os("ATLAS_DEEPSEEK_V4_ROOT") {
        Some(root) => PathBuf::from(root).join("tokenizer.json"),
        None => panic!("ATLAS_DEEPSEEK_V4_ROOT is not set"),
    };
    let tokenizer = ok(Tokenizer::from_file(&path));
    let mut compared = 0usize;
    let mut failures = Vec::new();
    for case in &load_fixture().cases {
        let expected_ids = match &case.ids {
            Some(ids) => ids,
            None => continue,
        };
        let rendered = ok(render_case(case));
        let ids = ok(tokenizer.encode(&rendered));
        compared += 1;
        if &ids != expected_ids {
            failures.push(case.name.clone());
        }
    }
    assert!(compared > 0, "no fixture case carries ids");
    assert!(failures.is_empty(), "id mismatches: {failures:?}");
}
