use crate::{AttentionPlanError, CompressorGeometry};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct IndexerGeometry {
    heads: u64,
    head_dim: u64,
    compressor: CompressorGeometry,
    top_k: u32,
}

impl IndexerGeometry {
    pub fn new(
        heads: u64,
        head_dim: u64,
        compressor: CompressorGeometry,
        top_k: u32,
    ) -> Result<Self, AttentionPlanError> {
        if heads == 0
            || head_dim == 0
            || top_k == 0
            || compressor.head_dim() != head_dim
            || heads.checked_mul(head_dim).is_none()
        {
            return Err(AttentionPlanError::CompressionGeometry);
        }
        Ok(Self {
            heads,
            head_dim,
            compressor,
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
    pub const fn compressor(self) -> CompressorGeometry {
        self.compressor
    }
    #[must_use]
    pub const fn top_k(self) -> u32 {
        self.top_k
    }
}
