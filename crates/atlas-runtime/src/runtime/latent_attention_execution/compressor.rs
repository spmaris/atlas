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
use crate::CompressorCaches;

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
    first_repeated(&present)
}

pub(super) fn first_repeated(present: &[KvCacheId]) -> Option<KvCacheId> {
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
    B: ModelBackend,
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
        self.execute_extending_attention(
            (operation, execution),
            &checked,
            (window, &run.extended()),
            LatentKeys::Compressor(run),
            measurements,
        )
    }

    /// Opens one pending row in every cache of `extended`, runs the attention
    /// over `keys`, publishes its output and commits the rows, all or none.
    pub(super) fn execute_extending_attention(
        &mut self,
        (operation, execution): (usize, ExecutionContext),
        checked: &CheckedLatentAttention,
        (window, extended): (KvCacheId, &[Option<KvCacheId>]),
        keys: LatentKeys<'_>,
        measurements: &mut crate::observability::ExecutionMeasurements,
    ) -> Result<SchedulerActionOutcome, RuntimeError> {
        let hidden = checked.plan.hidden_size();
        let byte_len = match hidden.checked_mul(4) {
            Some(v) => v,
            None => return Err(contract(operation)),
        };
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
            checked,
            keys,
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
                return Err(self.cancel_extensions(operation, extended, primary));
            }
        };
        if let Some(primary) = self.drain_attention(&mut slots, None) {
            let primary = self.discard_attention(operation, execution, pending, primary);
            return Err(self.cancel_extensions(operation, extended, primary));
        }
        let id = match self.publish_attention(operation, execution, pending) {
            Ok(v) => v,
            Err(primary) => return Err(self.cancel_extensions(operation, extended, primary)),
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
            return Err(self.cancel_extensions(operation, extended, primary));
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
}
