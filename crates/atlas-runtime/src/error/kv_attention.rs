use super::*;
use crate::KvCacheRole;

#[derive(Debug, Error)]
pub enum KvAttentionError {
    #[error("operation {operation} was given unknown or stale KV cache {cache:?}")]
    UnknownCache { operation: usize, cache: KvCacheId },
    #[error(
        "operation {operation} is layer {operation_layer} but KV cache {cache:?} is layer {cache_layer}"
    )]
    LayerMismatch {
        operation: usize,
        cache: KvCacheId,
        operation_layer: u32,
        cache_layer: u32,
    },
    #[error(
        "operation {operation} needs a shared key-value KV cache but {cache:?} has role {role:?}"
    )]
    KeyValueRoleMismatch {
        operation: usize,
        cache: KvCacheId,
        role: KvCacheRole,
    },
    #[error("operation {operation} needs a two-plane KV cache but {cache:?} has role {role:?}")]
    RoleMismatch {
        operation: usize,
        cache: KvCacheId,
        role: KvCacheRole,
    },
    #[error(
        "operation {operation} has {plan_heads} heads of {plan_head_dim} but KV cache {cache:?} has {cache_heads} of {cache_head_dim}"
    )]
    ShapeMismatch {
        operation: usize,
        cache: KvCacheId,
        plan_heads: u64,
        plan_head_dim: u64,
        cache_heads: u64,
        cache_head_dim: u64,
    },
    #[error("operation {operation} needs an F32 KV cache but {cache:?} stores {actual:?}")]
    DTypeMismatch {
        operation: usize,
        cache: KvCacheId,
        actual: StoredDType,
    },
    #[error(
        "operation {operation} runs on {expected:?} but KV cache {cache:?} lives on {actual:?}"
    )]
    DeviceMismatch {
        operation: usize,
        cache: KvCacheId,
        expected: DeviceId,
        actual: DeviceId,
    },
    #[error(
        "operation {operation} is at token position {token_position} but KV cache {cache:?} holds {committed_rows} rows"
    )]
    PositionMismatch {
        operation: usize,
        cache: KvCacheId,
        token_position: u64,
        committed_rows: u64,
    },
    #[error("KV cache {cache:?} holds all {capacity} rows; operation {operation} cannot append")]
    CapacityExhausted {
        operation: usize,
        cache: KvCacheId,
        capacity: u64,
    },
    #[error("operation {operation} uses latent-sink attention, which has no KV-cache path")]
    LatentUnsupported { operation: usize },
    #[error(
        "operation {operation} attends over a sequence and needs a KV cache at token position {position}"
    )]
    CacheRequired { operation: usize, position: u64 },
    #[error("operation {operation} needs a compressor-only latent layer for a set of KV caches")]
    CacheSetUnsupported { operation: usize },
    #[error(
        "operation {operation} has a compressor of coefficient {coefficient}; only coefficient 1 is supported"
    )]
    CompressorGeometryUnsupported { operation: usize, coefficient: u32 },
    #[error("operation {operation} has an indexer and needs the caches of its indexer compressor")]
    IndexerCachesRequired { operation: usize },
    #[error("operation {operation} has no indexer but was given indexer caches")]
    IndexerCachesUnexpected { operation: usize },
    #[error(
        "operation {operation} at token position {position} has indexer scores with no order (NaN) or too many rows to index"
    )]
    IndexerScoreUnordered { operation: usize, position: u64 },
    #[error("operation {operation} was given KV cache {cache:?} for more than one role")]
    CachesAliased { operation: usize, cache: KvCacheId },
    #[error(
        "operation {operation} at token position {position} attends compressed rows and needs a compressed KV cache"
    )]
    CompressedCacheRequired { operation: usize, position: u64 },
    #[error(
        "operation {operation} expects {expected_rows} compressed rows but KV cache {cache:?} holds {committed_rows}"
    )]
    CompressedRowsMismatch {
        operation: usize,
        cache: KvCacheId,
        expected_rows: u64,
        committed_rows: u64,
    },
    #[error(
        "operation {operation} must be given shared row caches exactly if its plan shares compressed rows"
    )]
    SharedRowsInput { operation: usize },
    #[error(
        "operation {operation} must be given a member cache exactly if it pools its own compressed rows"
    )]
    MemberCache { operation: usize },
    #[error(
        "operation {operation} at token position {position} needs the row selection of layer {source_layer}, which has made none at this position"
    )]
    SelectionMissing {
        operation: usize,
        position: u64,
        source_layer: u32,
    },
    #[error("KV cache {cache:?} refused the extension for operation {operation}")]
    Extension {
        operation: usize,
        cache: KvCacheId,
        #[source]
        source: KvCacheStoreError,
    },
    #[error("KV cache {cache:?} refused a view for operation {operation}")]
    View {
        operation: usize,
        cache: KvCacheId,
        #[source]
        source: KvCacheViewError,
    },
    #[error("committing the KV-cache row of operation {operation} to {cache:?} failed")]
    Commit {
        operation: usize,
        cache: KvCacheId,
        #[source]
        source: KvCacheStoreError,
    },
    #[error("cancelling the KV-cache extension of operation {operation} on {cache:?} failed")]
    Cancel {
        operation: usize,
        cache: KvCacheId,
        #[source]
        source: KvCacheStoreError,
    },
}
