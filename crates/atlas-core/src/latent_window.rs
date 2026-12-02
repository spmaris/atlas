use crate::{AttentionCompression, CompressorGeometry, IndexerGeometry, LatentSinkAttentionPlan};

impl LatentSinkAttentionPlan {
    #[must_use]
    pub const fn is_window_only(self) -> bool {
        matches!(self.compression(), AttentionCompression::None)
    }

    #[must_use]
    pub const fn compressor_only(self) -> Option<(u32, CompressorGeometry)> {
        match self.compression() {
            AttentionCompression::Compressed {
                ratio,
                compressor,
                indexer: None,
            } => Some((ratio, compressor)),
            _ => None,
        }
    }

    #[must_use]
    pub const fn indexed_compressor(self) -> Option<(u32, CompressorGeometry, IndexerGeometry)> {
        match self.compression() {
            AttentionCompression::Compressed {
                ratio,
                compressor,
                indexer: Some(indexer),
            } => Some((ratio, compressor, indexer)),
            _ => None,
        }
    }
}
