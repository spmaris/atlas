#![allow(
    clippy::question_mark,
    reason = "Atlas requires explicit match-based Result propagation at subsystem boundaries"
)]

mod added_tokens;
mod bpe;
mod byte_level;
mod chat;
mod config;
mod decode;
mod error;
mod pre_tokenizer;
mod tokenizer;

pub use chat::{
    ChatFeature, ChatMessage, ChatRenderOptions, ChatRole, ChatTemplateError,
    END_OF_SENTENCE_TOKEN, ReasoningEffort, ThinkingMode, render_chat,
};
pub use decode::DecodeStream;
pub use error::TokenizerError;
pub use tokenizer::Tokenizer;
