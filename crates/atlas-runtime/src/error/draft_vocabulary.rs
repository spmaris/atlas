use super::*;

/// A draft vocabulary the runtime cannot use.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum DraftVocabularyError {
    #[error("the draft vocabulary holds no token")]
    Empty,
    #[error("draft vocabulary token {token} is outside the model's {vocabulary} tokens")]
    TokenOutOfRange { token: u64, vocabulary: u64 },
    #[error("a draft vocabulary needs drafting enabled first")]
    DraftingNotEnabled,
    #[error("the draft vocabulary is already set")]
    AlreadySet,
    #[error("the language-model head is stored as {dtype:?}, which has no per-row subset")]
    HeadUnsupported { dtype: atlas_core::StoredDType },
}
