//! Compressor-only latent attention over a window, pre-pool and compressed
//! cache set.
//!
//! Order: validate every cache, open one extension per extended cache, build
//! the output (the window row, the pre-pool row, the compressed row when this
//! token completes a group, then the sink attention over the window rows and
//! every compressed row), publish the output activation, commit the extensions
//! last, all or none. Any failure before the commits cancels every pending extension; no
//! cache holds a row of a failed token.

use super::*;
use crate::{CompressorCaches, KvCacheRole};

pub(super) fn first_aliased_cache(
    window: KvCacheId,
    main: CompressorCaches,
    indexer: Option<CompressorCaches>,
) -> Option<KvCacheId> {
    let mut present = vec![window, main.pre_pool];
    present.extend(main.compressed);
    if let Some(indexer) = indexer {
        present.push(indexer.pre_pool);
        present.extend(indexer.compressed);
    }
    for (index, cache) in present.iter().enumerate() {
        if present[index + 1..].contains(cache) {
            return Some(*cache);
        }
    }
    None
}

impl CompressorRun {
    /// The caches this step extends, in extension order: window, main pre-pool,
    /// main compressed, indexer pre-pool, indexer compressed.
    fn extended(self) -> [Option<KvCacheId>; 5] {
        let completes = self.group_first.is_some();
        let completed = |cache: Option<KvCacheId>| if completes { cache } else { None };
        [
            Some(self.window),
            Some(self.pre_pool),
            completed(self.compressed),
            self.indexer.map(|indexer| indexer.pre_pool),
            self.indexer
                .and_then(|indexer| completed(indexer.compressed)),
        ]
    }
}

impl<B> Runtime<B>
where
    B: BlockScaledFp8LinearBackend
        + RmsNormalizationExecutionBackend
        + UnweightedRmsNormalizationExecutionBackend
        + TailRotaryExecutionBackend
        + SinkAttentionExecutionBackend
        + ActivationQuantizationExecutionBackend
        + KvFakeQuantizationExecutionBackend
        + Bf16RoundingExecutionBackend
        + LinearExecutionBackend
        + CompressorPoolExecutionBackend
        + DeviceCopyExecutionBackend
        + atlas_backend::OverlappedCompressorPoolExecutionBackend
        + atlas_backend::HadamardFp4ExecutionBackend
        + atlas_backend::IndexerScoreExecutionBackend
        + atlas_backend::RowGatherExecutionBackend
        + atlas_backend::ScaleExecutionBackend
        + atlas_backend::BoundedF32ReadbackBackend,
{
    pub(in crate::runtime) fn execute_compressor_latent_attention(
        &mut self,
        operation: usize,
        input: OperationInput,
        measurements: &mut crate::observability::ExecutionMeasurements,
    ) -> Result<SchedulerActionOutcome, RuntimeError> {
        let checked = match self.validate_latent_attention(operation, input) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let (window, main, indexer) = match input {
            OperationInput::ActivationWithKvCaches {
                window,
                main,
                indexer,
                ..
            } => (window, main, indexer),
            _ => return Err(contract(operation)),
        };
        let execution = input.execution();
        let run = match self
            .validate_compressor_caches(operation, &checked, window, main, indexer, execution)
        {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let hidden = checked.plan.hidden_size();
        let byte_len = match hidden.checked_mul(4) {
            Some(v) => v,
            None => return Err(contract(operation)),
        };
        let extended = run.extended();
        for (index, cache) in extended.iter().enumerate() {
            let cache = match cache {
                Some(v) => *v,
                None => continue,
            };
            if let Err(source) = self.kv_cache_store.begin_extension(cache, 1) {
                let primary = kv_error(KvAttentionError::Extension {
                    operation,
                    cache,
                    source,
                });
                return Err(self.cancel_extensions(operation, &extended[..index], primary));
            }
        }
        let mut slots = [None; SLOTS];
        let result = self.build_latent_attention(
            operation,
            execution,
            &checked,
            LatentKeys::Compressor(run),
            &mut slots,
            measurements,
        );
        let pending = match result {
            Ok(v) => v,
            Err(primary) => {
                let primary = match self.drain_attention(&mut slots, Some(primary)) {
                    Some(e) => e,
                    None => contract(operation),
                };
                return Err(self.cancel_extensions(operation, &extended, primary));
            }
        };
        if let Some(primary) = self.drain_attention(&mut slots, None) {
            let primary = self.discard_attention(operation, execution, pending, primary);
            return Err(self.cancel_extensions(operation, &extended, primary));
        }
        let id = match self.publish_attention(operation, execution, pending) {
            Ok(v) => v,
            Err(primary) => return Err(self.cancel_extensions(operation, &extended, primary)),
        };
        let ids: Vec<KvCacheId> = extended.iter().flatten().copied().collect();
        if let Err(source) = self.kv_cache_store.commit_extensions(&ids) {
            let mut primary = kv_error(KvAttentionError::Commit {
                operation,
                cache: window,
                source,
            });
            if let Err(secondary) = self.evict_activation(id) {
                primary = RuntimeError::AttentionCleanup {
                    primary: Box::new(primary),
                    secondary: Box::new(secondary),
                };
            }
            return Err(self.cancel_extensions(operation, &extended, primary));
        }
        Ok(SchedulerActionOutcome::Executed {
            operation_index: operation,
            activation: id,
            logical_dtype: StoredDType::F32,
            shape: [1, hidden],
            byte_len,
        })
    }

    fn cancel_extensions(
        &mut self,
        operation: usize,
        caches: &[Option<KvCacheId>],
        mut primary: RuntimeError,
    ) -> RuntimeError {
        for cache in caches.iter().flatten() {
            primary = self.cancel_kv_extension(operation, *cache, primary);
        }
        primary
    }

    pub(super) fn build_compressor_keys(
        &mut self,
        operation: usize,
        execution: ExecutionContext,
        c: &CheckedLatentAttention,
        run: CompressorRun,
        slots: &mut [Option<ActivationId>; SLOTS],
        measurements: &mut crate::observability::ExecutionMeasurements,
    ) -> Result<ActivationId, RuntimeError> {
        let kv0 = match slots[6] {
            Some(v) => v,
            None => return Err(contract(operation)),
        };
        match self.write_key_value_row(
            operation,
            c,
            (run.window, c.key_value_rotary, Side::Main),
            kv0,
            measurements,
        ) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        match self.retire_attention(slots, 6) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        match self.write_pre_pool_rows(operation, c, (Side::Main, run.pre_pool), measurements) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        if let (Some(indexer), true) = (run.indexer, c.indexer.is_some()) {
            match self.write_pre_pool_rows(
                operation,
                c,
                (Side::Indexer, indexer.pre_pool),
                measurements,
            ) {
                Ok(()) => {}
                Err(e) => return Err(e),
            }
        }
        if let Some(first) = run.group_first {
            match self.build_group_rows(operation, execution, c, (run, first), slots, measurements)
            {
                Ok(()) => {}
                Err(e) => return Err(e),
            }
        }
        // An indexed layer attends the window rows and the main compressed rows its
        // indexer selects; while no compressed row is visible it is window-only.
        let run = if c.indexer.is_some() {
            if run.visible_rows() > 0 {
                return self.build_indexed_keys(operation, execution, c, run, slots, measurements);
            }
            CompressorRun {
                compressed: None,
                ..run
            }
        } else {
            run
        };
        self.latent_intermediate(
            operation,
            execution,
            c,
            LatentWork::Compressed(CompressorWork::Gather(run)),
            slots,
            GATHERED_SLOT,
            measurements,
        )
    }

    fn validate_compressor_caches(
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

    fn check_cache(
        &self,
        operation: usize,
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
        let layer = match self.plan.operations().get(operation).map(|o| o.kind()) {
            Some(OperationKind::Attention { layer }) => *layer,
            _ => return Err(contract(operation)),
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
