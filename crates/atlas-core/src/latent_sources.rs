use crate::{AttentionCompression, AttentionPlanError, CompressorGeometry};

/// Where the compressed key/value rows of a latent-sink layer come from.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CompressedSource {
    /// The layer compresses its own input.
    Own(CompressorGeometry),
    /// The layer reads the rows an earlier layer compressed.
    Layer(u32),
}

/// Where a layer's choice of compressed rows comes from. An indexer scores the
/// keys of the layer that owns the compressed rows.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SelectionSource {
    Own {
        indexer: LatentIndexer,
        candidates: CandidateRole,
    },
    /// The layer reuses the rows an earlier layer selected at this position.
    Layer(u32),
}

/// The part an indexer plays in block candidate pre-filtering.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CandidateRole {
    None,
    /// Keeps the best `blocks` blocks of `block` rows for later layers.
    Produce {
        blocks: u32,
        block: u32,
    },
    /// Selects only inside the candidates layer `from` kept.
    Restrict {
        from: u32,
    },
}

/// An indexer whose keys are projected from the unrotated compressed latent.
/// Unlike [`crate::IndexerGeometry`] it has no compressor of its own, and
/// queries and keys are not Hadamard-rotated.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct LatentIndexer {
    heads: u64,
    head_dim: u64,
    top_k: u32,
}

impl LatentIndexer {
    pub fn new(heads: u64, head_dim: u64, top_k: u32) -> Result<Self, AttentionPlanError> {
        if heads == 0 || head_dim == 0 || top_k == 0 || heads.checked_mul(head_dim).is_none() {
            return Err(AttentionPlanError::CompressionGeometry);
        }
        Ok(Self {
            heads,
            head_dim,
            top_k,
        })
    }
    #[must_use]
    pub const fn heads(self) -> u64 {
        self.heads
    }
    #[must_use]
    pub const fn head_dim(self) -> u64 {
        self.head_dim
    }
    #[must_use]
    pub const fn top_k(self) -> u32 {
        self.top_k
    }
}

/// How a compressor turns the rows of one group into a latent.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CompressorPooling {
    /// A learned softmax gate plus a learned bias per position in the group.
    BiasedGate,
    /// A learned softmax gate.
    Gate,
    /// One row per group: a plain projection.
    Single,
}

impl AttentionCompression {
    /// Ratio 1 pools nothing; every higher ratio needs a gate. That the named
    /// source layers exist and agree is checked by the plan.
    pub fn shared(
        ratio: u32,
        compressed: CompressedSource,
        selection: SelectionSource,
    ) -> Result<Self, AttentionPlanError> {
        let compressor_ok = match compressed {
            CompressedSource::Own(compressor) => {
                compressor.coefficient() == 1
                    && match compressor.pooling() {
                        CompressorPooling::Single => ratio == 1,
                        CompressorPooling::Gate => ratio >= 2,
                        CompressorPooling::BiasedGate => false,
                    }
            }
            CompressedSource::Layer(_) => ratio >= 1,
        };
        let candidates_ok = !matches!(
            selection,
            SelectionSource::Own {
                candidates: CandidateRole::Produce { blocks: 0, .. }
                    | CandidateRole::Produce { block: 0, .. },
                ..
            }
        );
        if !compressor_ok || !candidates_ok {
            return Err(AttentionPlanError::CompressionGeometry);
        }
        Ok(Self::Shared {
            ratio,
            compressed,
            selection,
        })
    }
}
