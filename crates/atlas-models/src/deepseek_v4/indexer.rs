use atlas_core::{AttentionPlanError, CompressorGeometry, IndexerGeometry};

use super::DeepSeekV4FlashConfig;

pub(super) fn indexer_geometry(
    config: &DeepSeekV4FlashConfig,
) -> Result<IndexerGeometry, AttentionPlanError> {
    let head_dim = u64::from(config.index_head_dim());
    let compressor = match CompressorGeometry::new(head_dim, 2) {
        Ok(value) => value,
        Err(source) => return Err(source),
    };
    IndexerGeometry::new(
        u64::from(config.index_heads()),
        head_dim,
        compressor,
        config.index_topk(),
    )
}
