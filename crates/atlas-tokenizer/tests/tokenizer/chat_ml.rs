//! ChatML rendering on hand-written conversations; the expected strings follow
//! `Qwen4ChatEncoder.render_string`.

use atlas_tokenizer::{
    ChatFeature, ChatFormat, ChatMessage, ChatRenderOptions, ChatRole, ChatTemplateError,
    END_OF_SENTENCE_TOKEN, END_OF_TEXT_TOKEN, IM_END_TOKEN, ReasoningEffort, ThinkingMode,
    render_chat,
};

use super::support::ok;

const OFF: &str = "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n";
const HIGH: &str = "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n";

fn options(thinking_mode: ThinkingMode) -> ChatRenderOptions {
    ChatRenderOptions {
        format: ChatFormat::ChatMl,
        thinking_mode,
        ..ChatRenderOptions::default()
    }
}

#[test]
fn chat_mode_closes_the_think_block_in_the_generation_prompt() {
    let rendered = ok(render_chat(
        &[ChatMessage::user("hi")],
        &options(ThinkingMode::Chat),
    ));
    assert_eq!(
        rendered,
        format!("{OFF}<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think></think>")
    );
}

#[test]
fn thinking_mode_leaves_the_think_block_open() {
    let rendered = ok(render_chat(
        &[ChatMessage::system("S"), ChatMessage::user("hi")],
        &options(ThinkingMode::Thinking),
    ));
    assert_eq!(
        rendered,
        format!(
            "{HIGH}<|im_start|>system\nS<|im_end|>\n<|im_start|>user\nhi<|im_end|>\n\
             <|im_start|>assistant\n<think>"
        )
    );
}

#[test]
fn history_keeps_reasoning_only_when_asked_or_after_the_last_user_turn() {
    let messages = [
        ChatMessage::user("q1"),
        ChatMessage::assistant("  a1 \n", Some(String::from(" r1 "))),
        ChatMessage::user("q2"),
        ChatMessage::assistant("a2", Some(String::from("r2"))),
    ];
    let mut with_drop = options(ThinkingMode::Thinking);
    with_drop.drop_thinking = true;
    let dropped = ok(render_chat(&messages, &with_drop));
    assert_eq!(
        dropped,
        format!(
            "{HIGH}<|im_start|>user\nq1<|im_end|>\n<|im_start|>assistant\n<think></think>a1<|im_end|>\n\
             <|im_start|>user\nq2<|im_end|>\n<|im_start|>assistant\n<think>r2</think>a2<|im_end|>\n"
        )
    );
    let mut keep = options(ThinkingMode::Thinking);
    keep.drop_thinking = false;
    let kept = ok(render_chat(&messages, &keep));
    assert!(kept.contains("<think>r1</think>a1<|im_end|>\n"));
    // A conversation ending in an assistant turn gets no generation prompt.
    assert!(kept.ends_with("<think>r2</think>a2<|im_end|>\n"));
}

#[test]
fn developer_is_a_system_turn_and_not_merged_with_the_effort_turn() {
    let rendered = ok(render_chat(
        &[
            ChatMessage::new(ChatRole::Developer, "D"),
            ChatMessage::user("u1"),
            ChatMessage::user("u2"),
        ],
        &options(ThinkingMode::Chat),
    ));
    assert_eq!(
        rendered,
        format!(
            "{OFF}<|im_start|>system\nD<|im_end|>\n<|im_start|>user\nu1<|im_end|>\n\
             <|im_start|>user\nu2<|im_end|>\n<|im_start|>assistant\n<think></think>"
        )
    );
}

#[test]
fn unsupported_requests_are_refused() {
    let chat = options(ThinkingMode::Chat);
    assert_eq!(
        render_chat(&[ChatMessage::new(ChatRole::Tool, "x")], &chat),
        Err(ChatTemplateError::UnsupportedFeature {
            feature: ChatFeature::ToolResults
        })
    );
    assert_eq!(
        render_chat(&[ChatMessage::new(ChatRole::LatestReminder, "x")], &chat),
        Err(ChatTemplateError::UnsupportedRole {
            role: ChatRole::LatestReminder
        })
    );
    assert_eq!(
        render_chat(
            &[ChatMessage::user("x").requesting(ChatFeature::Tools)],
            &chat
        ),
        Err(ChatTemplateError::UnsupportedFeature {
            feature: ChatFeature::Tools
        })
    );
    let with_effort = ChatRenderOptions {
        reasoning_effort: Some(ReasoningEffort::High),
        ..chat
    };
    assert_eq!(
        render_chat(&[ChatMessage::user("x")], &with_effort),
        Err(ChatTemplateError::UnsupportedFeature {
            feature: ChatFeature::ReasoningEffort
        })
    );
}

#[test]
fn stop_tokens_per_format() {
    assert_eq!(
        ChatFormat::DeepSeekV4.stop_tokens(),
        &[END_OF_SENTENCE_TOKEN]
    );
    assert_eq!(
        ChatFormat::ChatMl.stop_tokens(),
        &[IM_END_TOKEN, END_OF_TEXT_TOKEN]
    );
    assert_eq!(ChatFormat::default(), ChatFormat::DeepSeekV4);
}
