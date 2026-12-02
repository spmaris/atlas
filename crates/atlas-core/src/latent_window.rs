use crate::{AttentionCompression, CompressorGeometry, LatentSinkAttentionPlan};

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
}
