use super::*;

/// of any further cleanup failures, so nothing is hidden behind a summary.
#[derive(Debug, Error)]
pub enum GenerationError {
    #[error("generation must produce at least one token")]
    ZeroTokens,
    #[error("generation needs a prompt of at least one token")]
    EmptyPrompt,
    #[error("prompt token {token} stands for input the model plan excludes")]
    ExcludedToken { token: u64 },
    #[error("generation starts at token position 0 and cannot resume at {start_position}")]
    NonZeroStartPosition { start_position: u64 },
    #[error("start position {start_position} plus {tokens} tokens overflows the position range")]
    PositionOverflow { start_position: u64, tokens: u64 },
    #[error("{tokens} generated tokens do not fit the host address space")]
    CountNotAddressable { tokens: u64 },
    #[error("cannot reserve host output storage for {tokens} generated tokens")]
    OutputReservation {
        tokens: u64,
        #[source]
        source: std::collections::TryReserveError,
    },
    #[error("KV-cache geometry of layer {layer} is invalid")]
    KvGeometry {
        layer: u32,
        #[source]
        source: KvCacheStoreError,
    },
    #[error("a KV cache of layer {layer} holds {rows} rows where the sequence has {expected}")]
    UnevenCaches {
        layer: u32,
        rows: u64,
        expected: u64,
    },
    #[error("KV caches need {requested} bytes but only {available} bytes are available")]
    KvCapacity { requested: u64, available: u64 },
    #[error(
        "{streams} sequences of {rows} rows need {requested} bytes but only {available} bytes \
         are available; {fit} sequences of that context fit"
    )]
    StreamCapacity {
        streams: u64,
        rows: u64,
        requested: u64,
        available: u64,
        fit: u64,
    },
    #[error("the sequence needs {rows} rows but the model attends over at most {limit}")]
    ContextLimit { rows: u64, limit: u64 },
    #[error("generation accounting overflowed while summing {quantity}")]
    AccountingOverflow { quantity: &'static str },
    #[error(transparent)]
    HostAttention(#[from] HostAttentionError),
    #[error("creating the KV cache of layer {layer} failed")]
    CacheCreation {
        layer: u32,
        #[source]
        primary: Box<RuntimeError>,
        cleanup: Option<Box<RuntimeError>>,
        additional_cleanup_failures: u64,
    },
    #[error("creating the Qwen4 sequence state failed")]
    StateCreation {
        #[source]
        primary: Box<RuntimeError>,
        cleanup: Option<Box<RuntimeError>>,
    },
    #[error("generation failed at position {position} after {completed_steps} completed steps")]
    StepFailed {
        completed_steps: u64,
        position: u64,
        #[source]
        primary: Box<RuntimeError>,
        cleanup: Option<Box<RuntimeError>>,
        additional_cleanup_failures: u64,
    },
    #[error("evicting the generation KV caches failed after {completed_steps} completed steps")]
    CacheEviction {
        completed_steps: u64,
        #[source]
        first: Box<RuntimeError>,
        additional_failures: u64,
    },
}
