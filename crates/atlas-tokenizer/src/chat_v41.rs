//! [`ChatFormat::DeepSeekV41`](crate::ChatFormat::DeepSeekV41), after
//! `encode_messages` of the upstream `encoding.py`: text conversations with a
//! reasoning budget, system messages anywhere, reminders and tools. Images,
//! response formats, tasks, preceding context and open assistant turns are
//! refused with a typed error.
//!
//! Only control tokens are template text. Everything else, the fixed wording
//! included, is content, as upstream tokenises it.

use std::collections::HashMap;

use crate::{
    chat::{
        ASSISTANT_TOKEN, BEGIN_OF_SENTENCE_TOKEN, ChatFeature, ChatMessage, ChatRenderOptions,
        ChatRole, ChatTemplateError, END_OF_SENTENCE_TOKEN, MERGED_USER_SEPARATOR, ReasoningEffort,
        THINK_END_TOKEN, THINK_START_TOKEN, ThinkingMode, USER_TOKEN,
    },
    prompt::{PromptBuilder, PromptSegment},
    tools::{ToolCall, ToolDefinition},
};

const SYSTEM_TOKEN: &str = "<｜System｜>";
const REMINDER_TOKEN: &str = "<｜latest_reminder｜>";
const IMAGE_TOKEN: &str = "<｜deepseek_image｜>";
const TOOL_MARKUP_TOKEN: &str = "｜DSML｜";
/// Markers an assistant can generate; they stay control tokens in its text.
const GROUNDING_TOKENS: [&str; 8] = [
    "<｜/polygon｜>",
    "<｜polygon｜>",
    "<｜/point｜>",
    "<｜point｜>",
    "<｜/box｜>",
    "<｜box｜>",
    "<｜/ref｜>",
    "<｜ref｜>",
];

/// Stands for [`TOOL_MARKUP_TOKEN`] and the two thinking tokens in
/// [`TOOLS_BEFORE_SCHEMAS`], which is fixed text without these characters.
const MARKUP: char = '\u{1}';
const THINK_START: char = '\u{2}';
const THINK_END: char = '\u{3}';

const TOOLS_BEFORE_SCHEMAS: &str = "## Tools

You have access to a set of tools to help answer the user's question. You can invoke tools by writing a \"<\u{1} calls>\" block like the following:

<\u{1} calls>
<\u{1} invoke name=\"$TOOL_NAME\">
<\u{1} parameter name=\"$PARAMETER_NAME\" string=\"true|false\">$PARAMETER_VALUE</\u{1} parameter>
...
</\u{1} invoke>
<\u{1} invoke name=\"$TOOL_NAME2\">
...
</\u{1} invoke>
</\u{1} calls>

String parameters should be specified as is and set `string=\"true\"`. For all other types (numbers, booleans, arrays, objects), pass the value in JSON format and set `string=\"false\"`.

If thinking_mode is enabled (triggered by \u{2}), you MUST output your complete reasoning inside \u{2}...\u{3} BEFORE any tool calls or final response.

Otherwise, output directly after \u{3} with tool calls or final response.

### Available Tool Schemas

";
const TOOLS_AFTER_SCHEMAS: &str = "

You MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.
";

/// A part of a user turn.
enum Block<'a> {
    Text(&'a str),
    ToolResult {
        call_id: Option<&'a str>,
        content: &'a str,
    },
}

enum Turn<'a> {
    System(&'a ChatMessage),
    Reminder(&'a str),
    User(Vec<Block<'a>>),
    Assistant(&'a ChatMessage),
}

fn budget(effort: Option<ReasoningEffort>) -> Result<u8, ChatTemplateError> {
    match effort {
        Some(ReasoningEffort::Low) => Ok(50),
        None | Some(ReasoningEffort::High) => Ok(75),
        Some(ReasoningEffort::Max) => Ok(100),
        Some(ReasoningEffort::Budget(budget @ 1..=100)) => Ok(budget),
        Some(ReasoningEffort::Budget(budget)) => Err(ChatTemplateError::ReasoningBudget { budget }),
        Some(ReasoningEffort::XHigh) => Err(ChatTemplateError::UnsupportedFeature {
            feature: ChatFeature::ReasoningEffort,
        }),
    }
}

/// Refuses what this format does not render.
fn check(message: &ChatMessage) -> Result<(), ChatTemplateError> {
    let refused = |feature| Err(ChatTemplateError::UnsupportedFeature { feature });
    if let Some(feature) = message.requested_features.first() {
        return refused(*feature);
    }
    if !message.tools.is_empty() && message.role != ChatRole::System {
        return refused(ChatFeature::Tools);
    }
    if !message.tool_calls.is_empty() && message.role != ChatRole::Assistant {
        return refused(ChatFeature::ToolCalls);
    }
    let reasoning = message.reasoning.as_deref().unwrap_or_default();
    if message.content.contains(IMAGE_TOKEN) || reasoning.contains(IMAGE_TOKEN) {
        return Err(ChatTemplateError::ImagePlaceholder);
    }
    Ok(())
}

/// Joins adjacent user messages and tool results into one user turn.
fn lower(messages: &[ChatMessage]) -> Result<Vec<Turn<'_>>, ChatTemplateError> {
    let mut turns: Vec<Turn<'_>> = Vec::with_capacity(messages.len());
    for message in messages {
        match check(message) {
            Ok(()) => {}
            Err(error) => return Err(error),
        }
        let content = message.content.as_str();
        let block = match message.role {
            ChatRole::System => {
                turns.push(Turn::System(message));
                continue;
            }
            ChatRole::LatestReminder => {
                turns.push(Turn::Reminder(content));
                continue;
            }
            ChatRole::Assistant => {
                turns.push(Turn::Assistant(message));
                continue;
            }
            ChatRole::Developer => {
                return Err(ChatTemplateError::UnsupportedRole { role: message.role });
            }
            ChatRole::User => Block::Text(content),
            ChatRole::Tool => Block::ToolResult {
                call_id: message.tool_call_id.as_deref(),
                content,
            },
        };
        match turns.last_mut() {
            Some(Turn::User(blocks)) => blocks.push(block),
            _ => turns.push(Turn::User(vec![block])),
        }
    }
    Ok(turns)
}

/// Puts the tool results of each user turn into the order of the calls they
/// answer. Results of unknown calls count as answers to the first call.
fn sort_tool_results(turns: &mut [Turn<'_>]) {
    let mut order: HashMap<&str, usize> = HashMap::new();
    for turn in turns {
        match turn {
            Turn::Assistant(message) if !message.tool_calls.is_empty() => {
                let ids = message.tool_calls.iter().enumerate();
                order = ids
                    .filter_map(|(index, call)| Some((call.id.as_deref()?, index)))
                    .filter(|(id, _)| !id.is_empty())
                    .collect();
            }
            Turn::User(blocks) => {
                let is_result = |block: &Block<'_>| matches!(block, Block::ToolResult { .. });
                let places: Vec<usize> = (0..blocks.len())
                    .filter(|at| is_result(&blocks[*at]))
                    .collect();
                let (mut results, texts): (Vec<_>, Vec<_>) = blocks.drain(..).partition(is_result);
                results.sort_by_key(|block| match block {
                    Block::ToolResult {
                        call_id: Some(id), ..
                    } => order.get(id).copied().unwrap_or(0),
                    _ => 0,
                });
                let (mut results, mut texts) = (results.into_iter(), texts.into_iter());
                for at in 0..results.len() + texts.len() {
                    let from_results = places.binary_search(&at).is_ok();
                    let next = if from_results {
                        results.next()
                    } else {
                        texts.next()
                    };
                    blocks.extend(next);
                }
            }
            _ => {}
        }
    }
}

/// Whether the turn at `index` starts a new request. Tool results alone do not.
fn starts_request(index: usize, turn: &Turn<'_>) -> bool {
    match turn {
        Turn::System(_) => index > 0,
        Turn::User(blocks) => blocks.iter().any(|block| matches!(block, Block::Text(_))),
        Turn::Reminder(_) | Turn::Assistant(_) => false,
    }
}

fn push_tools(prompt: &mut PromptBuilder, tools: &[ToolDefinition]) {
    for piece in TOOLS_BEFORE_SCHEMAS.split_inclusive([MARKUP, THINK_START, THINK_END]) {
        prompt.content(piece.trim_end_matches([MARKUP, THINK_START, THINK_END]));
        match piece.chars().next_back() {
            Some(MARKUP) => prompt.template(TOOL_MARKUP_TOKEN),
            Some(THINK_START) => prompt.template(THINK_START_TOKEN),
            Some(THINK_END) => prompt.template(THINK_END_TOKEN),
            _ => {}
        }
    }
    for (index, tool) in tools.iter().enumerate() {
        prompt.content(if index == 0 { "" } else { "\n" });
        prompt.content(tool.schema());
    }
    prompt.content(TOOLS_AFTER_SCHEMAS);
}

/// Assistant text, in which grounding markers are control tokens.
fn push_generated(prompt: &mut PromptBuilder, text: &str) {
    let mut rest = text;
    loop {
        let found = GROUNDING_TOKENS
            .iter()
            .filter_map(|token| Some((rest.find(token)?, *token)))
            .min_by_key(|(at, _)| *at);
        let Some((at, token)) = found else {
            prompt.content(rest);
            return;
        };
        prompt.content(&rest[..at]);
        prompt.template(token);
        rest = &rest[at + token.len()..];
    }
}

fn push_tag(prompt: &mut PromptBuilder, open: &str, tag: &str) {
    prompt.content(open);
    prompt.template(TOOL_MARKUP_TOKEN);
    prompt.content(tag);
}

fn push_tool_calls(
    prompt: &mut PromptBuilder,
    calls: &[ToolCall],
) -> Result<(), ChatTemplateError> {
    push_tag(prompt, "\n\n<", " calls>\n");
    for call in calls {
        let name = match call.qualified_name() {
            Ok(name) => name,
            Err(error) => return Err(error),
        };
        push_tag(prompt, "<", &format!(" invoke name=\"{name}\">\n"));
        for (index, argument) in call.arguments().iter().enumerate() {
            let open = if index == 0 { "<" } else { "\n<" };
            push_tag(prompt, open, " parameter name=\"");
            push_generated(prompt, &argument.name);
            prompt.content(&format!("\" string=\"{}\">", argument.is_text));
            push_generated(prompt, &argument.value);
            push_tag(prompt, "</", " parameter>");
        }
        push_tag(prompt, "\n</", " invoke>\n");
    }
    push_tag(prompt, "</", " calls>");
    Ok(())
}

/// The system token opens the conversation if a reasoning budget or a system
/// message comes first; a later system message acts like a user message. With
/// tools declared, all reasoning is kept.
pub(crate) fn render(
    messages: &[ChatMessage],
    options: &ChatRenderOptions,
) -> Result<Vec<PromptSegment>, ChatTemplateError> {
    if !options.context.is_empty() {
        return Err(ChatTemplateError::UnsupportedFeature {
            feature: ChatFeature::Context,
        });
    }
    let budget = match budget(options.reasoning_effort) {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    let mut turns = match lower(messages) {
        Ok(turns) => turns,
        Err(error) => return Err(error),
    };
    sort_tool_results(&mut turns);
    let thinking = options.thinking_mode == ThinkingMode::Thinking;
    let declares_tools = messages.iter().any(|message| !message.tools.is_empty());
    let drop_thinking = options.drop_thinking && !declares_tools;
    let request = (0..turns.len()).rfind(|index| starts_request(*index, &turns[*index]));

    let mut prompt = PromptBuilder::default();
    if options.add_bos {
        prompt.template(BEGIN_OF_SENTENCE_TOKEN);
    }
    for (index, turn) in turns.iter().enumerate() {
        if matches!(turn, Turn::System(_)) || (index == 0 && thinking) {
            prompt.template(SYSTEM_TOKEN);
        }
        if index == 0 && thinking {
            prompt.content(&format!(
                "Reasoning Effort: {budget} (range 1-100, the higher the value, the more thorough the reasoning)\n\n"
            ));
        }
        match turn {
            Turn::System(message) => {
                prompt.content(&message.content);
                if !message.tools.is_empty() {
                    prompt.content("\n\n");
                    push_tools(&mut prompt, &message.tools);
                }
            }
            Turn::Reminder(content) => {
                prompt.template(REMINDER_TOKEN);
                prompt.content(content);
            }
            Turn::User(blocks) => {
                prompt.template(USER_TOKEN);
                for (at, block) in blocks.iter().enumerate() {
                    prompt.content(if at == 0 { "" } else { MERGED_USER_SEPARATOR });
                    match block {
                        Block::Text(text) => prompt.content(text),
                        Block::ToolResult { content, .. } => {
                            prompt.content("<tool_result>");
                            prompt.content(content);
                            prompt.content("</tool_result>");
                        }
                    }
                }
            }
            Turn::Assistant(message) => {
                let current = request.is_none_or(|request| index > request);
                if thinking && (!drop_thinking || current) {
                    push_generated(
                        &mut prompt,
                        message.reasoning.as_deref().unwrap_or_default(),
                    );
                    prompt.template(THINK_END_TOKEN);
                }
                push_generated(&mut prompt, &message.content);
                if !message.tool_calls.is_empty() {
                    match push_tool_calls(&mut prompt, &message.tool_calls) {
                        Ok(()) => {}
                        Err(error) => return Err(error),
                    }
                }
                prompt.template(END_OF_SENTENCE_TOKEN);
            }
        }
        let awaits_reply = match turn {
            Turn::User(_) => true,
            Turn::System(_) => index > 0,
            Turn::Reminder(_) | Turn::Assistant(_) => false,
        };
        let reply_follows = matches!(
            turns.get(index + 1),
            None | Some(Turn::Assistant(_) | Turn::Reminder(_))
        );
        if awaits_reply && reply_follows {
            prompt.template(ASSISTANT_TOKEN);
            let current = request.is_none_or(|request| index >= request);
            prompt.template(if thinking && (!drop_thinking || current) {
                THINK_START_TOKEN
            } else {
                THINK_END_TOKEN
            });
        }
    }
    Ok(prompt.finish())
}
