//! Qwen4 chat prompt rendering for text-only conversations, matching
//! `Qwen4ChatEncoder.render_string` in the checkpoint's `encoding_qwen4.py`.
//! Tools, tool results, tool calls and media are refused with a typed error.

use crate::{
    chat::{
        ChatFeature, ChatMessage, ChatRenderOptions, ChatRole, ChatTemplateError, ThinkingMode,
    },
    prompt::{PromptBuilder, PromptSegment},
};

/// Closes every turn and is the primary stop text for generation.
pub const IM_END_TOKEN: &str = "<|im_end|>";
/// Secondary stop text.
pub const END_OF_TEXT_TOKEN: &str = "<|endoftext|>";

const IM_START_TOKEN: &str = "<|im_start|>";
const THINK_START_TOKEN: &str = "<think>";
const THINK_END_TOKEN: &str = "</think>";

/// Python's `str.strip` also trims the separators U+001C to U+001F.
fn strip(text: &str) -> &str {
    text.trim_matches(|character: char| {
        character.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&character)
    })
}

fn push_turn(prompt: &mut PromptBuilder, role: &str, content: &str) {
    prompt.template(IM_START_TOKEN);
    prompt.template(role);
    prompt.template("\n");
    prompt.content(content);
    prompt.template(IM_END_TOKEN);
    prompt.template("\n");
}

fn validate(
    messages: &[ChatMessage],
    options: &ChatRenderOptions,
) -> Result<(), ChatTemplateError> {
    if !options.context.is_empty() {
        return Err(ChatTemplateError::UnsupportedFeature {
            feature: ChatFeature::Context,
        });
    }
    if options.reasoning_effort.is_some() {
        return Err(ChatTemplateError::UnsupportedFeature {
            feature: ChatFeature::ReasoningEffort,
        });
    }
    for message in messages {
        if let Some(feature) = message.requested_features.first() {
            return Err(ChatTemplateError::UnsupportedFeature { feature: *feature });
        }
        match message.role {
            ChatRole::System | ChatRole::Developer | ChatRole::User | ChatRole::Assistant => {}
            ChatRole::Tool => {
                return Err(ChatTemplateError::UnsupportedFeature {
                    feature: ChatFeature::ToolResults,
                });
            }
            ChatRole::LatestReminder => {
                return Err(ChatTemplateError::UnsupportedRole { role: message.role });
            }
        }
    }
    Ok(())
}

/// A system turn stating the reasoning effort always comes first, even before a
/// caller's own system message. Thinking mode means effort "high" and an open
/// `<think>`; chat mode means effort "off" and an already closed one. Assistant
/// turns carry a tight `<think>reasoning</think>` block; with `drop_thinking`
/// the reasoning of turns before the last user message is emptied. A
/// generation prompt follows unless the conversation ends in an assistant turn.
pub(crate) fn render(
    messages: &[ChatMessage],
    options: &ChatRenderOptions,
) -> Result<Vec<PromptSegment>, ChatTemplateError> {
    match validate(messages, options) {
        Ok(()) => {}
        Err(error) => return Err(error),
    }
    let thinking = options.thinking_mode == ThinkingMode::Thinking;
    let last_user = messages
        .iter()
        .rposition(|message| message.role == ChatRole::User);
    let mut prompt = PromptBuilder::default();
    let effort = if thinking { "high" } else { "off" };
    prompt.template(IM_START_TOKEN);
    prompt.template("system\n");
    prompt.template(&format!("Reasoning effort is set to {effort}."));
    prompt.template(IM_END_TOKEN);
    prompt.template("\n");
    for (index, message) in messages.iter().enumerate() {
        match message.role {
            ChatRole::System | ChatRole::Developer => {
                push_turn(&mut prompt, "system", &message.content);
            }
            ChatRole::User => push_turn(&mut prompt, "user", &message.content),
            _ => {
                let keep_reasoning = match last_user {
                    Some(user_index) => !options.drop_thinking || index > user_index,
                    None => true,
                };
                prompt.template(IM_START_TOKEN);
                prompt.template("assistant\n");
                prompt.template(THINK_START_TOKEN);
                if let Some(reasoning) = &message.reasoning
                    && keep_reasoning
                {
                    prompt.content(strip(reasoning));
                }
                prompt.template(THINK_END_TOKEN);
                prompt.content(strip(&message.content));
                prompt.template(IM_END_TOKEN);
                prompt.template("\n");
            }
        }
    }
    let ends_in_assistant = messages
        .last()
        .is_some_and(|message| message.role == ChatRole::Assistant);
    if !ends_in_assistant {
        prompt.template(IM_START_TOKEN);
        prompt.template("assistant\n");
        prompt.template(THINK_START_TOKEN);
        if !thinking {
            prompt.template(THINK_END_TOKEN);
        }
    }
    Ok(prompt.finish())
}
