#![allow(
    clippy::question_mark,
    reason = "Atlas requires explicit match-based Result propagation at subsystem boundaries"
)]

mod added_tokens;
mod bpe;
mod byte_level;
mod chat;
mod chat_ml;
mod chat_v41;
mod compressed_vocabulary;
mod config;
mod decode;
mod error;
mod ordered_json;
mod pre_tokenizer;
mod prompt;
mod qwen_reply;
mod tokenizer;
mod tools;

pub use chat::{
    ChatFeature, ChatFormat, ChatMessage, ChatRenderOptions, ChatRole, ChatTemplateError,
    END_OF_SENTENCE_TOKEN, ReasoningEffort, ThinkingMode, render_chat, render_chat_segments,
};
pub use chat_ml::{END_OF_TEXT_TOKEN, IM_END_TOKEN, TOOL_CALL_END_TOKEN, TOOL_CALL_START_TOKEN};
pub use compressed_vocabulary::CompressedVocabulary;
pub use decode::DecodeStream;
pub use error::TokenizerError;
pub use prompt::PromptSegment;
pub use qwen_reply::{ReplyParser, ReplyPiece};
pub use tokenizer::Tokenizer;
pub use tools::{ToolCall, ToolDefinition, ToolDefinitionError};
