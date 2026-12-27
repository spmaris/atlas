//! Chat prompt rendering. [`ChatFormat::DeepSeekV4`] is a port of
//! `encode_messages` from the upstream `encoding_dsv4.py`; [`ChatFormat::ChatMl`]
//! lives in `chat_ml`. The first is restricted to system, user and assistant
//! messages; `ChatMl` and [`ChatFormat::DeepSeekV41`] in `chat_v41` also take
//! tools.
//! Anything else upstream handles is refused with a typed error.

use thiserror::Error;

use crate::{
    chat_ml::{self, END_OF_TEXT_TOKEN, IM_END_TOKEN},
    chat_v41,
    prompt::{PromptBuilder, PromptSegment},
    tools::{ToolCall, ToolDefinition},
};

/// Text of the end-of-sentence token. It closes every assistant turn and is the
/// stop text for generation.
pub const END_OF_SENTENCE_TOKEN: &str = "<｜end▁of▁sentence｜>";

pub(crate) const BEGIN_OF_SENTENCE_TOKEN: &str = "<｜begin▁of▁sentence｜>";
pub(crate) const USER_TOKEN: &str = "<｜User｜>";
pub(crate) const ASSISTANT_TOKEN: &str = "<｜Assistant｜>";
pub(crate) const THINK_START_TOKEN: &str = "<think>";
pub(crate) const THINK_END_TOKEN: &str = "</think>";
pub(crate) const MERGED_USER_SEPARATOR: &str = "\n\n";

/// Prompt layout of the model family being driven.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ChatFormat {
    #[default]
    DeepSeekV4,
    DeepSeekV41,
    /// Qwen4: `<|im_start|>role\n...<|im_end|>\n` turns.
    ChatMl,
}

impl ChatFormat {
    /// Texts that end generation; the first is the one that closes a turn.
    pub fn stop_tokens(self) -> &'static [&'static str] {
        match self {
            ChatFormat::DeepSeekV4 | ChatFormat::DeepSeekV41 => &[END_OF_SENTENCE_TOKEN],
            ChatFormat::ChatMl => &[IM_END_TOKEN, END_OF_TEXT_TOKEN],
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChatRole {
    System,
    User,
    Assistant,
    Developer,
    Tool,
    LatestReminder,
}

impl ChatRole {
    pub fn name(self) -> &'static str {
        match self {
            ChatRole::System => "system",
            ChatRole::User => "user",
            ChatRole::Assistant => "assistant",
            ChatRole::Developer => "developer",
            ChatRole::Tool => "tool",
            ChatRole::LatestReminder => "latest_reminder",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChatFeature {
    Tools,
    ToolCalls,
    ToolResults,
    ResponseFormat,
    Task,
    WithoutEndOfSentence,
    Context,
    ReasoningEffort,
}

impl ChatFeature {
    pub fn name(self) -> &'static str {
        match self {
            ChatFeature::Tools => "tools",
            ChatFeature::ToolCalls => "tool_calls",
            ChatFeature::ToolResults => "tool_results",
            ChatFeature::ResponseFormat => "response_format",
            ChatFeature::Task => "task",
            ChatFeature::WithoutEndOfSentence => "wo_eos",
            ChatFeature::Context => "context",
            ChatFeature::ReasoningEffort => "reasoning_effort",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReasoningEffort {
    Low,
    High,
    /// For [`ChatFormat::ChatMl`] only.
    XHigh,
    Max,
    /// A budget from 1 to 100.
    Budget(u8),
}

#[derive(Debug, Error, PartialEq, Eq)]
pub enum ChatTemplateError {
    #[error("unsupported chat role: {}", role.name())]
    UnsupportedRole { role: ChatRole },
    #[error("unsupported chat feature: {}", feature.name())]
    UnsupportedFeature { feature: ChatFeature },
    #[error("reasoning budget {budget} is outside 1 to 100")]
    ReasoningBudget { budget: u8 },
    #[error("message text contains the image placeholder token")]
    ImagePlaceholder,
    #[error("tool name {name:?} has more than one namespace, or one that contradicts it")]
    ToolNamespace { name: String },
    #[error("the arguments of the call of {name:?} are not a JSON object")]
    ToolArguments { name: String },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChatMessage {
    pub(crate) role: ChatRole,
    pub(crate) content: String,
    pub(crate) reasoning: Option<String>,
    pub(crate) requested_features: Vec<ChatFeature>,
    pub(crate) tools: Vec<ToolDefinition>,
    pub(crate) tool_calls: Vec<ToolCall>,
    pub(crate) tool_call_id: Option<String>,
}

impl ChatMessage {
    /// A message with any role. Roles other than system, user and assistant are
    /// refused when rendering.
    pub fn new(role: ChatRole, content: impl Into<String>) -> ChatMessage {
        ChatMessage {
            role,
            content: content.into(),
            reasoning: None,
            requested_features: Vec::new(),
            tools: Vec::new(),
            tool_calls: Vec::new(),
            tool_call_id: None,
        }
    }

    pub fn system(content: impl Into<String>) -> ChatMessage {
        ChatMessage::new(ChatRole::System, content)
    }

    pub fn user(content: impl Into<String>) -> ChatMessage {
        ChatMessage::new(ChatRole::User, content)
    }

    /// An assistant turn with optional reasoning text. Reasoning is rendered
    /// only in thinking mode.
    pub fn assistant(content: impl Into<String>, reasoning: Option<String>) -> ChatMessage {
        let mut message = ChatMessage::new(ChatRole::Assistant, content);
        message.reasoning = reasoning;
        message
    }

    /// The result of the tool call `call_id` of an earlier assistant turn.
    pub fn tool_result(content: impl Into<String>, call_id: Option<String>) -> ChatMessage {
        let mut message = ChatMessage::new(ChatRole::Tool, content);
        message.tool_call_id = call_id;
        message
    }

    /// Declares the tools the model may call, on a system message.
    /// [`ChatFormat::ChatMl`] takes them from any message and writes them in
    /// its first turn.
    pub fn with_tools(mut self, tools: Vec<ToolDefinition>) -> ChatMessage {
        self.tools = tools;
        self
    }

    /// The calls an assistant turn ends with.
    pub fn with_tool_calls(mut self, calls: Vec<ToolCall>) -> ChatMessage {
        self.tool_calls = calls;
        self
    }

    /// The first thing a format without tools cannot render.
    pub(crate) fn feature_beyond_text(&self) -> Option<ChatFeature> {
        match self.requested_features.first() {
            Some(feature) => Some(*feature),
            None if !self.tools.is_empty() => Some(ChatFeature::Tools),
            None if !self.tool_calls.is_empty() => Some(ChatFeature::ToolCalls),
            None => None,
        }
    }

    pub fn requesting(mut self, feature: ChatFeature) -> ChatMessage {
        self.requested_features.push(feature);
        self
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ThinkingMode {
    Chat,
    Thinking,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChatRenderOptions {
    pub format: ChatFormat,
    pub thinking_mode: ThinkingMode,
    pub drop_thinking: bool,
    pub add_bos: bool,
    /// Preceding context messages. Any entry is refused.
    pub context: Vec<ChatMessage>,
    /// Reasoning effort: `None` means high. [`ChatFormat::DeepSeekV41`] takes
    /// every value but `XHigh`; [`ChatFormat::ChatMl`] takes low, high and
    /// xhigh, in thinking mode only; [`ChatFormat::DeepSeekV4`] takes none.
    pub reasoning_effort: Option<ReasoningEffort>,
}

impl Default for ChatRenderOptions {
    fn default() -> ChatRenderOptions {
        ChatRenderOptions {
            format: ChatFormat::DeepSeekV4,
            thinking_mode: ThinkingMode::Chat,
            drop_thinking: true,
            add_bos: true,
            context: Vec::new(),
            reasoning_effort: None,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum TurnKind {
    System,
    User,
    Assistant,
}

struct Turn<'a> {
    kind: TurnKind,
    content: String,
    reasoning: &'a str,
}

/// Validates the conversation and applies upstream's `merge_tool_messages`
/// behaviour for supported roles: adjacent user messages become one turn whose
/// texts are joined by a blank line.
fn lower_turns<'a>(
    messages: &'a [ChatMessage],
    options: &ChatRenderOptions,
) -> Result<Vec<Turn<'a>>, ChatTemplateError> {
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
    let mut turns: Vec<Turn<'a>> = Vec::with_capacity(messages.len());
    for message in messages {
        if let Some(feature) = message.feature_beyond_text() {
            return Err(ChatTemplateError::UnsupportedFeature { feature });
        }
        let kind = match message.role {
            ChatRole::System => TurnKind::System,
            ChatRole::User => TurnKind::User,
            ChatRole::Assistant => TurnKind::Assistant,
            ChatRole::Tool => {
                return Err(ChatTemplateError::UnsupportedFeature {
                    feature: ChatFeature::ToolResults,
                });
            }
            ChatRole::Developer | ChatRole::LatestReminder => {
                return Err(ChatTemplateError::UnsupportedRole { role: message.role });
            }
        };
        if kind == TurnKind::User
            && let Some(last) = turns.last_mut()
            && last.kind == TurnKind::User
        {
            last.content.push_str(MERGED_USER_SEPARATOR);
            last.content.push_str(&message.content);
            continue;
        }
        let reasoning = match &message.reasoning {
            Some(text) => text.as_str(),
            None => "",
        };
        turns.push(Turn {
            kind,
            content: message.content.clone(),
            reasoning,
        });
    }
    Ok(turns)
}

/// DeepSeek-V4: every assistant turn is closed by [`END_OF_SENTENCE_TOKEN`]. A user turn
/// followed by an assistant turn, or ending the conversation, is followed by
/// the assistant marker and `</think>` (chat mode) or `<think>` (thinking
/// mode). A conversation ending in an assistant turn gets no generation prompt.
pub fn render_chat_segments(
    messages: &[ChatMessage],
    options: &ChatRenderOptions,
) -> Result<Vec<PromptSegment>, ChatTemplateError> {
    match options.format {
        ChatFormat::DeepSeekV4 => {}
        ChatFormat::DeepSeekV41 => return chat_v41::render(messages, options),
        ChatFormat::ChatMl => return chat_ml::render(messages, options),
    }
    let turns = match lower_turns(messages, options) {
        Ok(turns) => turns,
        Err(error) => return Err(error),
    };
    let thinking = options.thinking_mode == ThinkingMode::Thinking;
    let last_user = turns.iter().rposition(|turn| turn.kind == TurnKind::User);
    let mut prompt = PromptBuilder::default();
    if options.add_bos {
        prompt.template(BEGIN_OF_SENTENCE_TOKEN);
    }
    for (index, turn) in turns.iter().enumerate() {
        match turn.kind {
            TurnKind::System => prompt.content(&turn.content),
            TurnKind::User => {
                prompt.template(USER_TOKEN);
                prompt.content(&turn.content);
            }
            TurnKind::Assistant => {
                let after_last_user = match last_user {
                    Some(user_index) => index > user_index,
                    None => true,
                };
                if thinking && (!options.drop_thinking || after_last_user) {
                    prompt.content(turn.reasoning);
                    prompt.template(THINK_END_TOKEN);
                }
                prompt.content(&turn.content);
                prompt.template(END_OF_SENTENCE_TOKEN);
            }
        }
        let followed_by_assistant_or_end = match turns.get(index.saturating_add(1)) {
            Some(next) => next.kind == TurnKind::Assistant,
            None => true,
        };
        if turn.kind == TurnKind::User && followed_by_assistant_or_end {
            prompt.template(ASSISTANT_TOKEN);
            let at_or_after_last_user = match last_user {
                Some(user_index) => index >= user_index,
                None => true,
            };
            if thinking && (!options.drop_thinking || at_or_after_last_user) {
                prompt.template(THINK_START_TOKEN);
            } else {
                prompt.template(THINK_END_TOKEN);
            }
        }
    }
    Ok(prompt.finish())
}

/// The prompt as one string, with content and template text joined.
pub fn render_chat(
    messages: &[ChatMessage],
    options: &ChatRenderOptions,
) -> Result<String, ChatTemplateError> {
    match render_chat_segments(messages, options) {
        Ok(segments) => Ok(segments.iter().map(PromptSegment::text).collect()),
        Err(error) => Err(error),
    }
}
