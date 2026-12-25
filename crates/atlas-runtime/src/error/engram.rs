use super::*;

/// The Engram tables of a plan cannot be looked up for a token.
#[derive(Clone, Copy, Debug, Error, PartialEq, Eq)]
pub enum EngramError {
    #[error("the plan has Engram layers but the runtime was given no token classes")]
    MissingTokenClasses,
    #[error("token class {class} is outside the {classes} classes of the plan")]
    ClassOutOfRange { class: u32, classes: u32 },
    #[error("token {token} has no Engram class")]
    UnknownToken { token: u64 },
    #[error("position {position} follows only {known} known tokens")]
    MissingHistory { position: u64, known: u64 },
    #[error("operation {operation} has no table rows in flight for position {position}")]
    RowsNotStarted { operation: usize, position: u64 },
}
