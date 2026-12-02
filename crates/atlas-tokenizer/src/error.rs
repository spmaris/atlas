use std::path::PathBuf;

use thiserror::Error;

#[derive(Debug, Error)]
pub enum TokenizerError {
    #[error("cannot read tokenizer file {path}")]
    ReadFile {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("tokenizer JSON is malformed")]
    Json(#[source] serde_json::Error),
    #[error("unsupported {section} component: {component}")]
    UnsupportedComponent {
        section: &'static str,
        component: String,
    },
    #[error("unsupported setting in {section}: {setting}")]
    UnsupportedSetting {
        section: &'static str,
        setting: &'static str,
    },
    #[error("required component {section} is absent")]
    MissingComponent { section: &'static str },
    #[error("invalid split pattern {pattern:?}")]
    InvalidPattern {
        pattern: String,
        #[source]
        source: Box<fancy_regex::Error>,
    },
    #[error("split pattern failed while matching")]
    PatternMatch(#[source] Box<fancy_regex::Error>),
    #[error("vocabulary has no token for byte {byte:#04x}")]
    MissingByteToken { byte: u8 },
    #[error("merge rule {index} is malformed")]
    MalformedMerge { index: usize },
    #[error("merge rule {index} refers to token {token:?} absent from the vocabulary")]
    MergeTokenMissing { index: usize, token: String },
    #[error("token ids are not dense and unique at id {id}")]
    InvalidTokenIds { id: u32 },
    #[error("added token content {content:?} appears twice")]
    DuplicateAddedToken { content: String },
    #[error("unknown token id {id}")]
    UnknownTokenId { id: u32 },
}
