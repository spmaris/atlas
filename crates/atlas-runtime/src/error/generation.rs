use super::*;

#[derive(Debug, Error)]
pub enum GenerationError {
    #[error("generation must produce at least one token")]
    ZeroTokens,
    #[error("generation needs a prompt of at least one token")]
    EmptyPrompt,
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
    #[error(
        "operation {operation} uses latent-sink attention, which cannot run more than one forward position"
    )]
    LatentSinkSequence { operation: usize },
    #[error("KV-cache geometry of layer {layer} is invalid")]
    KvGeometry {
        layer: u32,
        #[source]
        source: KvCacheStoreError,
    },
    #[error("KV caches need {requested} bytes but only {available} bytes are available")]
    KvCapacity { requested: u64, available: u64 },
    #[error("generation accounting overflowed while summing {quantity}")]
    AccountingOverflow { quantity: &'static str },
    #[error("creating the KV cache of layer {layer} failed")]
    CacheCreation {
        layer: u32,
        #[source]
        primary: Box<RuntimeError>,
        cleanup: Option<Box<RuntimeError>>,
        additional_cleanup_failures: u64,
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
