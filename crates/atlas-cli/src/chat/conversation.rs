use atlas_core::TokenId;
#[cfg(test)]
use atlas_tokenizer::render_chat;
use atlas_tokenizer::{ChatMessage, ChatRenderOptions, Tokenizer, render_chat_segments};

use crate::error::CliError;

/// Messages in order. Rendering always covers the whole history, so the model
/// sees every earlier turn exactly as the chat template lays it out.
#[derive(Debug, Default)]
pub struct Conversation {
    messages: Vec<ChatMessage>,
    options: ChatRenderOptions,
}

impl Conversation {
    #[cfg(test)]
    #[must_use]
    pub fn new(system: Option<&str>) -> Self {
        Self::with_options(system, ChatRenderOptions::default())
    }

    #[must_use]
    pub fn with_options(system: Option<&str>, options: ChatRenderOptions) -> Self {
        let mut messages = Vec::new();
        if let Some(text) = system {
            messages.push(ChatMessage::system(text));
        }
        Self { messages, options }
    }

    pub fn push(&mut self, message: ChatMessage) {
        self.messages.push(message);
    }

    pub fn push_user(&mut self, text: &str) {
        self.messages.push(ChatMessage::user(text));
    }

    /// Appends a reply. The end-of-sentence token is not part of `text`: the
    /// chat template writes it after every assistant message itself.
    pub fn push_assistant(&mut self, text: &str) {
        self.messages.push(ChatMessage::assistant(text, None));
    }

    pub fn discard_last(&mut self) {
        self.messages.pop();
    }

    #[cfg(test)]
    pub fn render(&self) -> Result<String, CliError> {
        match render_chat(&self.messages, &self.options) {
            Ok(text) => Ok(text),
            Err(source) => Err(CliError::ChatTemplate(source)),
        }
    }

    pub fn prompt_tokens(&self, tokenizer: &Tokenizer) -> Result<Vec<TokenId>, CliError> {
        let segments = match render_chat_segments(&self.messages, &self.options) {
            Ok(value) => value,
            Err(source) => return Err(CliError::ChatTemplate(source)),
        };
        match tokenizer.encode_segments(&segments) {
            Ok(ids) => Ok(ids
                .into_iter()
                .map(|id| TokenId::new(u64::from(id)))
                .collect()),
            Err(source) => Err(CliError::Tokenizer(source)),
        }
    }
}
