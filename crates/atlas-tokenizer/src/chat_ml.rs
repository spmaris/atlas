//! Qwen4 chat prompt rendering for text conversations with tools, matching
//! `Qwen4ChatEncoder` in the checkpoint's `encoding_qwen4.py`. Media, response
//! formats and the other features are refused with a typed error.
//!
//! A conversation that declares, calls or answers tools is also tokenised
//! piece by piece, as the encoder does; a [`PromptSegment::Boundary`] ends
//! each piece.

use std::collections::HashMap;

use crate::{
    chat::{
        ChatFeature, ChatMessage, ChatRenderOptions, ChatRole, ChatTemplateError, ReasoningEffort,
        ThinkingMode,
    },
    ordered_json::OrderedJson,
    prompt::{PromptBuilder, PromptSegment},
    tools::{ToolCall, ToolDefinition},
};

/// Closes every turn and is the primary stop text for generation.
pub const IM_END_TOKEN: &str = "<|im_end|>";
/// Secondary stop text.
pub const END_OF_TEXT_TOKEN: &str = "<|endoftext|>";

const IM_START_TOKEN: &str = "<|im_start|>";
const THINK_START_TOKEN: &str = "<think>";
const THINK_END_TOKEN: &str = "</think>";
/// Opens a call in a reply, and [`TOOL_CALL_END_TOKEN`] closes it.
pub const TOOL_CALL_START_TOKEN: &str = "<tool_call>";
pub const TOOL_CALL_END_TOKEN: &str = "</tool_call>";

const TOOLS_BEFORE_SCHEMAS: &str = "# Tools\n\n\
You may call one or more functions to assist with the user query.\n\n\
You are provided with function signatures within <tools></tools> XML tags:\n\
<tools>\n";
const TOOLS_AFTER_SCHEMAS: &str =
    "</tools>\n\nIf you choose to call a function, use exactly this format:\n";
const TOOL_CALL_EXAMPLE: &str = "<function={function-name}>\n\
<parameter={parameter-name}>\n\
{parameter-value}\n\
</parameter>\n\
</function>\n";

/// Python's `str.strip` also trims the separators U+001C to U+001F.
fn strip(text: &str) -> &str {
    text.trim_matches(|character: char| {
        character.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&character)
    })
}

/// The prompt under construction. `pieces` says whether each piece of the
/// encoder ends in a boundary.
struct Turns {
    prompt: PromptBuilder,
    pieces: bool,
}

impl Turns {
    fn template(&mut self, text: &str) {
        self.prompt.template(text);
        self.end_piece(text);
    }

    fn content(&mut self, text: &str) {
        self.prompt.content(text);
        self.end_piece(text);
    }

    fn end_piece(&mut self, text: &str) {
        if self.pieces && !text.is_empty() {
            self.prompt.boundary();
        }
    }

    fn open(&mut self, role: &str) {
        self.template(&format!("{IM_START_TOKEN}{role}\n"));
    }

    fn close(&mut self) {
        self.template(&format!("{IM_END_TOKEN}\n"));
    }

    fn push_turn(&mut self, role: &str, content: &str) {
        self.open(role);
        self.content(content);
        self.close();
    }

    fn push_tools(&mut self, tools: &[&ToolDefinition]) {
        self.template(TOOLS_BEFORE_SCHEMAS);
        for tool in tools {
            self.content(tool.declaration());
            self.template("\n");
        }
        self.template(TOOLS_AFTER_SCHEMAS);
        self.template(&format!("{TOOL_CALL_START_TOKEN}\n"));
        self.content(TOOL_CALL_EXAMPLE);
        self.template(TOOL_CALL_END_TOKEN);
    }

    fn push_tool_call(&mut self, call: &ToolCall) -> Result<(), ChatTemplateError> {
        let arguments = match arguments(call) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        let mut body = format!("<function={}>\n", call.name);
        for (name, value) in arguments {
            body.push_str(&format!("<parameter={name}>\n{value}\n</parameter>\n"));
        }
        body.push_str("</function>\n");
        self.template(&format!("{TOOL_CALL_START_TOKEN}\n"));
        self.content(&body);
        self.template(TOOL_CALL_END_TOKEN);
        Ok(())
    }
}

/// The parameters of a call in order, each value as the prompt holds it: text
/// as it is, anything else as JSON.
fn arguments(call: &ToolCall) -> Result<Vec<(String, String)>, ChatTemplateError> {
    let refused = || ChatTemplateError::ToolArguments {
        name: call.name.clone(),
    };
    let text = strip(&call.arguments);
    if text.is_empty() {
        return Ok(Vec::new());
    }
    let objects = match OrderedJson::parse(text) {
        Ok(OrderedJson::Object(entries)) => vec![entries],
        Ok(OrderedJson::Array(items)) => {
            let mut objects = Vec::with_capacity(items.len());
            for item in items {
                match item {
                    OrderedJson::Object(entries) => objects.push(entries),
                    _ => return Err(refused()),
                }
            }
            objects
        }
        Ok(_) | Err(_) => return Err(refused()),
    };
    let parameter = |(name, value)| match value {
        OrderedJson::Text(text) => (name, text),
        other => (name, other.to_string()),
    };
    Ok(objects.into_iter().flatten().map(parameter).collect())
}

/// Puts each run of tool results into the order of the calls it answers, by
/// call id. A run with a result that answers none of them stays as it is.
fn order_tool_results(messages: &[ChatMessage]) -> Vec<&ChatMessage> {
    let mut ordered: Vec<&ChatMessage> = Vec::with_capacity(messages.len());
    let mut places: HashMap<&str, usize> = HashMap::new();
    let mut rest = messages;
    while let Some((first, after)) = rest.split_first() {
        if first.role != ChatRole::Tool {
            if first.role == ChatRole::Assistant {
                places.clear();
                for (place, call) in first.tool_calls.iter().enumerate() {
                    if let Some(id) = &call.id {
                        places.entry(id.as_str()).or_insert(place);
                    }
                }
            }
            ordered.push(first);
            rest = after;
            continue;
        }
        let length = rest
            .iter()
            .take_while(|message| message.role == ChatRole::Tool)
            .count();
        let (run, after) = rest.split_at(length);
        let place = |message: &ChatMessage| {
            let id = message.tool_call_id.as_deref();
            id.and_then(|id| places.get(id).copied())
        };
        let mut run: Vec<&ChatMessage> = run.iter().collect();
        if run.iter().all(|message| place(message).is_some()) {
            run.sort_by_key(|message| place(message));
        }
        ordered.append(&mut run);
        rest = after;
    }
    ordered
}

/// The level the system turn names: "off" in chat mode, which takes none.
fn effort(options: &ChatRenderOptions) -> Result<&'static str, ChatTemplateError> {
    match (options.thinking_mode, options.reasoning_effort) {
        (ThinkingMode::Chat, None) => Ok("off"),
        (ThinkingMode::Thinking, Some(ReasoningEffort::Low)) => Ok("low"),
        (ThinkingMode::Thinking, None | Some(ReasoningEffort::High)) => Ok("high"),
        (ThinkingMode::Thinking, Some(ReasoningEffort::XHigh)) => Ok("xhigh"),
        _ => Err(ChatTemplateError::UnsupportedFeature {
            feature: ChatFeature::ReasoningEffort,
        }),
    }
}

/// Refuses what the encoder would; returns the reasoning effort.
fn validate(
    messages: &[ChatMessage],
    options: &ChatRenderOptions,
) -> Result<&'static str, ChatTemplateError> {
    if !options.context.is_empty() {
        return Err(ChatTemplateError::UnsupportedFeature {
            feature: ChatFeature::Context,
        });
    }
    let effort = match effort(options) {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    for message in messages {
        if let Some(feature) = message.requested_features.first() {
            return Err(ChatTemplateError::UnsupportedFeature { feature: *feature });
        }
        if !message.tool_calls.is_empty() && message.role != ChatRole::Assistant {
            return Err(ChatTemplateError::UnsupportedFeature {
                feature: ChatFeature::ToolCalls,
            });
        }
        if message.role == ChatRole::LatestReminder {
            return Err(ChatTemplateError::UnsupportedRole { role: message.role });
        }
    }
    Ok(effort)
}

/// A system turn stating the reasoning effort always comes first, even before a
/// caller's own system message, and holds the tools. Thinking mode means effort
/// "low", "high" or "xhigh" and an open `<think>`; chat mode means effort "off"
/// and an already closed one. Assistant turns carry a tight
/// `<think>reasoning</think>` block, then their text and calls; with
/// `drop_thinking` the reasoning of turns before the last user message is
/// emptied. A generation prompt follows unless the conversation ends in an
/// assistant turn.
pub(crate) fn render(
    messages: &[ChatMessage],
    options: &ChatRenderOptions,
) -> Result<Vec<PromptSegment>, ChatTemplateError> {
    let effort = match validate(messages, options) {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    let thinking = options.thinking_mode == ThinkingMode::Thinking;
    let messages = order_tool_results(messages);
    let last_user = messages
        .iter()
        .rposition(|message| message.role == ChatRole::User);
    let tools: Vec<&ToolDefinition> = messages.iter().flat_map(|message| &message.tools).collect();
    let mut turns = Turns {
        prompt: PromptBuilder::default(),
        pieces: !tools.is_empty()
            || messages
                .iter()
                .any(|message| message.role == ChatRole::Tool || !message.tool_calls.is_empty()),
    };
    turns.open("system");
    turns.content(&format!("Reasoning effort is set to {effort}."));
    if !tools.is_empty() {
        turns.template("\n\n");
        turns.push_tools(&tools);
    }
    turns.close();
    for (index, message) in messages.iter().enumerate() {
        match message.role {
            ChatRole::System | ChatRole::Developer => {
                turns.push_turn("system", &message.content);
            }
            ChatRole::User => turns.push_turn("user", &message.content),
            ChatRole::Tool => {
                turns.open("tool");
                turns.content(&message.content);
                turns.template(&format!("\n{IM_END_TOKEN}\n"));
            }
            _ => {
                let keep_reasoning = match last_user {
                    Some(user_index) => !options.drop_thinking || index > user_index,
                    None => true,
                };
                turns.open("assistant");
                turns.template(THINK_START_TOKEN);
                if let Some(reasoning) = &message.reasoning
                    && keep_reasoning
                {
                    turns.content(strip(reasoning));
                }
                turns.template(THINK_END_TOKEN);
                turns.content(strip(&message.content));
                for call in &message.tool_calls {
                    match turns.push_tool_call(call) {
                        Ok(()) => {}
                        Err(error) => return Err(error),
                    }
                }
                turns.template(IM_END_TOKEN);
                turns.template("\n");
            }
        }
    }
    let ends_in_assistant = messages
        .last()
        .is_some_and(|message| message.role == ChatRole::Assistant);
    if !ends_in_assistant {
        turns.open("assistant");
        turns.template(THINK_START_TOKEN);
        if !thinking {
            turns.template(THINK_END_TOKEN);
        }
    }
    Ok(turns.prompt.finish())
}
