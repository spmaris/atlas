//! What a compressor layer needs before it runs: the tensors and geometries of
//! its compressor, and caches that hold exactly the rows of earlier positions.

use super::compressor::first_aliased_cache;
use super::indexer_query::{FloatMaker, RotaryMaker};
use super::*;
use crate::{CompressorCaches, KvCacheRole};

pub(super) fn checked_compressor(
    (operation, hidden, rows): (usize, u64, u64),
    (ratio, geometry, roles, keys): (u64, CompressorGeometry, [TensorRole; 4], u64),
    (float_width, matrix, rotary_wide): (FloatMaker<'_>, FloatMaker<'_>, RotaryMaker<'_>),
) -> Result<CheckedCompressor, RuntimeError> {
    let row = geometry.head_dim();
    let width = match row.checked_mul(u64::from(geometry.coefficient())) {
        Some(v) => v,
        None => return Err(contract(operation)),
    };
    if ratio == 0 {
        return Err(contract(operation));
    }
    let (elements, projection) = match (ratio.checked_mul(width), width.checked_mul(hidden)) {
        (Some(e), Some(p)) => (e, p),
        _ => return Err(contract(operation)),
    };
    let bias = match float_width(roles[0], elements) {
        Ok(v) => v,
        Err(e) => return Err(e),
    };
    let key_value = match matrix(roles[1], projection) {
        Ok(v) => v,
        Err(e) => return Err(e),
    };
    let gate = match matrix(roles[2], projection) {
        Ok(v) => v,
        Err(e) => return Err(e),
    };
    let norm = match float_width(roles[3], row) {
        Ok(v) => v,
        Err(e) => return Err(e),
    };
    let pool = if geometry.coefficient() == 1 {
        match CompressorPoolGeometry::new(ratio, width, bias.dtype) {
            Ok(v) => Pool::Plain(v),
            Err(e) => return Err(backend(operation, NumericalExecutionOperation::Execute, e)),
        }
    } else {
        match OverlappedCompressorPoolGeometry::new(ratio, row, bias.dtype) {
            Ok(v) => Pool::Overlapped(v),
            Err(e) => return Err(backend(operation, NumericalExecutionOperation::Execute, e)),
        }
    };
    // A completed group's row is rotated at the position of its first token.
    let rotary = match rotary_wide(row, 1, false, rows.saturating_sub(ratio)) {
        Ok(v) => v,
        Err(e) => return Err(e),
    };
    Ok(CheckedCompressor {
        width,
        row,
        bias,
        key_value,
        gate,
        norm,
        pool,
        rotary,
        keys,
    })
}

impl<B> Runtime<B>
where
    B: ModelBackend,
{
    pub(super) fn validate_compressor_caches(
        &self,
        operation: usize,
        c: &CheckedLatentAttention,
        window: KvCacheId,
        main: CompressorCaches,
        indexer: Option<CompressorCaches>,
        execution: ExecutionContext,
    ) -> Result<CompressorRun, RuntimeError> {
        let (ratio, row, width) = match &c.compressor {
            Some(compressor) => (compressor.pool.ratio(), compressor.row, compressor.width),
            None => return Err(contract(operation)),
        };
        let position = execution.token_position().value();
        let rows = match position.checked_add(1) {
            Some(v) => v,
            None => return Err(contract(operation)),
        };
        let pre_pool = main.pre_pool;
        if let Some(cache) = first_aliased_cache(window, main, indexer) {
            return Err(kv_error(KvAttentionError::CachesAliased {
                operation,
                cache,
            }));
        }
        // An indexed layer needs both caches of its indexer compressor and any other
        // layer must not be given them.
        match (&c.indexer, indexer) {
            (Some(_), None) => {
                return Err(kv_error(KvAttentionError::IndexerCachesRequired {
                    operation,
                }));
            }
            (None, Some(_)) => {
                return Err(kv_error(KvAttentionError::IndexerCachesUnexpected {
                    operation,
                }));
            }
            _ => {}
        }
        let first_row = match self.validate_latent_kv_cache(operation, c, window, execution) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let completes = rows % ratio == 0;
        let compressed =
            match self.check_compressor_caches(operation, (main, row, width), (position, ratio)) {
                Ok(v) => v,
                Err(e) => return Err(e),
            };
        let indexer_run = match (&c.indexer, indexer) {
            (Some(checked), Some(caches)) => {
                let checked = &checked.compressor;
                match self.check_compressor_caches(
                    operation,
                    (caches, checked.row, checked.width),
                    (position, ratio),
                ) {
                    Ok(compressed) => Some(IndexerRun {
                        pre_pool: caches.pre_pool,
                        compressed,
                    }),
                    Err(e) => return Err(e),
                }
            }
            _ => None,
        };
        Ok(CompressorRun {
            window,
            first_row,
            pre_pool,
            compressed,
            group_first: if completes { Some(rows - ratio) } else { None },
            indexer: indexer_run,
            committed_compressed: position / ratio,
        })
    }

    /// Checks one compressor's caches against the position and returns its
    /// compressed cache when it holds, or this step completes, a row. The
    /// pre-pool cache holds exactly the earlier rows; the compressed cache holds
    /// one row per earlier group.
    fn check_compressor_caches(
        &self,
        operation: usize,
        (caches, row, width): (CompressorCaches, u64, u64),
        (position, ratio): (u64, u64),
    ) -> Result<Option<KvCacheId>, RuntimeError> {
        let CompressorCaches {
            pre_pool,
            compressed,
        } = caches;
        let (committed, capacity) =
            match self.check_cache(operation, pre_pool, KvCacheRole::KeyAndValuePlanes, width) {
                Ok(v) => v,
                Err(e) => return Err(e),
            };
        if committed != position {
            return Err(kv_error(KvAttentionError::PositionMismatch {
                operation,
                cache: pre_pool,
                token_position: position,
                committed_rows: committed,
            }));
        }
        if committed >= capacity {
            return Err(kv_error(KvAttentionError::CapacityExhausted {
                operation,
                cache: pre_pool,
                capacity,
            }));
        }
        let completes = (position + 1) % ratio == 0;
        let committed_compressed = position / ratio;
        match compressed {
            Some(cache) => {
                let (committed, capacity) =
                    match self.check_cache(operation, cache, KvCacheRole::KeyValue, row) {
                        Ok(v) => v,
                        Err(e) => return Err(e),
                    };
                if committed != committed_compressed {
                    return Err(kv_error(KvAttentionError::CompressedRowsMismatch {
                        operation,
                        cache,
                        expected_rows: committed_compressed,
                        committed_rows: committed,
                    }));
                }
                if completes && committed >= capacity {
                    return Err(kv_error(KvAttentionError::CapacityExhausted {
                        operation,
                        cache,
                        capacity,
                    }));
                }
                Ok(Some(cache))
            }
            None if position + 1 >= ratio => {
                Err(kv_error(KvAttentionError::CompressedCacheRequired {
                    operation,
                    position,
                }))
            }
            None => Ok(None),
        }
    }

    /// Checks that `kv` is a cache of the operation's own layer.
    pub(super) fn check_cache(
        &self,
        operation: usize,
        kv: KvCacheId,
        role: KvCacheRole,
        width: u64,
    ) -> Result<(u64, u64), RuntimeError> {
        match self.plan.operations().get(operation).map(|o| o.kind()) {
            Some(OperationKind::Attention { layer }) => {
                self.check_layer_cache((operation, *layer), kv, role, width)
            }
            _ => Err(contract(operation)),
        }
    }

    /// Checks `kv` against the layer that fills it and returns its committed
    /// rows and its capacity.
    pub(super) fn check_layer_cache(
        &self,
        (operation, layer): (usize, u32),
        kv: KvCacheId,
        role: KvCacheRole,
        width: u64,
    ) -> Result<(u64, u64), RuntimeError> {
        let cache = match self.kv_cache_store.cache(kv) {
            Some(v) => v,
            None => {
                return Err(kv_error(KvAttentionError::UnknownCache {
                    operation,
                    cache: kv,
                }));
            }
        };
        let geometry = cache.geometry();
        let device = self.device_memory.device().id();
        let refusal = if geometry.layer() != layer {
            KvAttentionError::LayerMismatch {
                operation,
                cache: kv,
                operation_layer: layer,
                cache_layer: geometry.layer(),
            }
        } else if geometry.role() != role {
            match role {
                KvCacheRole::KeyValue => KvAttentionError::KeyValueRoleMismatch {
                    operation,
                    cache: kv,
                    role: geometry.role(),
                },
                _ => KvAttentionError::RoleMismatch {
                    operation,
                    cache: kv,
                    role: geometry.role(),
                },
            }
        } else if geometry.heads() != 1 || geometry.head_dim() != width {
            KvAttentionError::ShapeMismatch {
                operation,
                cache: kv,
                plan_heads: 1,
                plan_head_dim: width,
                cache_heads: geometry.heads(),
                cache_head_dim: geometry.head_dim(),
            }
        } else if geometry.logical_dtype() != StoredDType::F32 {
            KvAttentionError::DTypeMismatch {
                operation,
                cache: kv,
                actual: geometry.logical_dtype(),
            }
        } else if cache.device_id() != device {
            KvAttentionError::DeviceMismatch {
                operation,
                cache: kv,
                expected: device,
                actual: cache.device_id(),
            }
        } else {
            return Ok((cache.committed_rows(), geometry.sequence_capacity_rows()));
        };
        Err(kv_error(refusal))
    }
}
