use super::caches::CachePlan;
use super::*;

/// KV caches kept between DeepSeek generations so a prompt sharing a prefix
/// with the forwarded tokens forwards only the rest.
pub(crate) struct HeldCaches {
    caches: Vec<LayerCaches>,
    /// Pool ratio of each layer's main and indexer compressor, 0 when absent.
    ratios: Vec<(u64, u64)>,
    /// Every token forwarded into the caches, in order.
    ids: Vec<TokenId>,
    capacity: u64,
    bytes: u64,
}

impl HeldCaches {
    pub(crate) fn tokens(&self) -> u64 {
        self.ids.len() as u64
    }
}

/// Caches ready for a prompt, the prompt tokens they already hold and their
/// bytes.
pub(super) struct Acquired {
    pub(super) caches: Vec<LayerCaches>,
    pub(super) ratios: Vec<(u64, u64)>,
    pub(super) reused: u64,
    pub(super) bytes: u64,
}

fn shared_prefix(held: &[TokenId], prompt: &[TokenId]) -> u64 {
    let limit = prompt.len().saturating_sub(1);
    held.iter()
        .zip(prompt)
        .take(limit)
        .take_while(|(kept, new)| kept == new)
        .count() as u64
}

fn ratio(compressor: Option<&super::kv_sizing::CompressorGeometries>) -> u64 {
    compressor.map_or(0, |geometries| geometries.ratio)
}

impl<B: ModelBackend> Runtime<B> {
    /// The kept caches truncated to the prompt's shared prefix when they hold
    /// one and fit `rows`, else new caches sized for the reuse capacity.
    pub(super) fn acquire_caches(
        &mut self,
        prompt: &[TokenId],
        rows: u64,
    ) -> Result<Acquired, RuntimeError> {
        if let Some(held) = self.retained.caches.take() {
            let shared = shared_prefix(&held.ids, prompt);
            if shared > 0 && held.capacity >= rows {
                match self.truncate_caches(&held.caches, &held.ratios, shared) {
                    Ok(()) => {
                        return Ok(Acquired {
                            caches: held.caches,
                            ratios: held.ratios,
                            reused: shared,
                            bytes: held.bytes,
                        });
                    }
                    Err(error) => {
                        self.release_held_caches(held)?;
                        tracing::warn!(%error, "DeepSeek cache truncation failed; starting fresh caches");
                    }
                }
            } else {
                self.release_held_caches(held)?;
            }
        }
        let capacity = self.retained.capacity.map_or(rows, |reuse| reuse.max(rows));
        let plan: CachePlan = self.plan_generation_caches(capacity).map_err(failure)?;
        let ratios = plan
            .layers
            .iter()
            .map(|layer| (ratio(layer.main.as_ref()), ratio(layer.indexer.as_ref())))
            .collect();
        let caches = self
            .create_generation_caches(&plan.layers)
            .map_err(failure)?;
        Ok(Acquired {
            caches,
            ratios,
            reused: 0,
            bytes: plan.bytes,
        })
    }

    /// Keeps the caches and the tokens they hold for the next generation
    /// when reuse is on and the run succeeded; releases them otherwise.
    pub(super) fn keep_or_evict_caches(
        &mut self,
        acquired: Acquired,
        forwarded: impl Iterator<Item = TokenId>,
        keep: bool,
    ) -> (Option<Box<RuntimeError>>, u64) {
        let committed = self.generation_kv_rows(&acquired.caches);
        let capacity = match committed {
            Ok((_, capacity)) => capacity,
            Err(_) => 0,
        };
        match committed {
            Ok((committed, _)) if keep && self.retained.capacity.is_some() => {
                let length = usize::try_from(committed).unwrap_or(usize::MAX);
                self.retained.caches = Some(HeldCaches {
                    caches: acquired.caches,
                    ratios: acquired.ratios,
                    ids: forwarded.take(length).collect(),
                    capacity,
                    bytes: acquired.bytes,
                });
                (None, 0)
            }
            _ => self.evict_generation_caches(&acquired.caches),
        }
    }

    /// Lowers every cache to the rows of the first `rows` tokens: primary and
    /// pre-pool caches hold one row per token, pooled caches one per group.
    fn truncate_caches(
        &mut self,
        caches: &[LayerCaches],
        ratios: &[(u64, u64)],
        rows: u64,
    ) -> Result<(), RuntimeError> {
        for (layer, (main, indexer)) in caches.iter().zip(ratios) {
            let mut targets = vec![(layer.primary, rows)];
            for (compressor, ratio) in [(layer.main, *main), (layer.indexer, *indexer)] {
                let Some(compressor) = compressor else {
                    continue;
                };
                targets.push((compressor.pre_pool, rows));
                if let Some(pooled) = compressor.compressed {
                    targets.push((pooled, rows.checked_div(ratio).unwrap_or(0)));
                }
            }
            for (id, tokens) in layer.owned_shared_caches() {
                targets.push((id, rows.checked_div(tokens).unwrap_or(0)));
            }
            for (id, kept) in targets {
                self.kv_cache_store
                    .truncate_committed_rows(id, kept)
                    .map_err(|source| {
                        failure(GenerationError::KvGeometry {
                            layer: layer.layer,
                            source,
                        })
                    })?;
            }
        }
        Ok(())
    }

    pub(crate) fn release_held_caches(&mut self, held: HeldCaches) -> Result<(), RuntimeError> {
        match self.evict_generation_caches(&held.caches) {
            (None, _) => Ok(()),
            (Some(error), _) => Err(*error),
        }
    }

    /// Test hook: truncates the kept caches to their first `rows` tokens and
    /// fills every row past the committed ones with NaN bytes, so a read of
    /// a row the truncation dropped shows.
    #[doc(hidden)]
    pub fn poison_retained_caches(&mut self, rows: u64) -> Result<(), RuntimeError> {
        let Some(mut held) = self.retained.caches.take() else {
            return Ok(());
        };
        let rows = rows.min(held.tokens());
        let poisoned = self
            .truncate_caches(&held.caches, &held.ratios, rows)
            .and_then(|()| self.poison_uncommitted(&held.caches));
        held.ids
            .truncate(usize::try_from(rows).unwrap_or(usize::MAX));
        self.retained.caches = Some(held);
        poisoned
    }

    fn poison_uncommitted(&mut self, caches: &[LayerCaches]) -> Result<(), RuntimeError> {
        for layer in caches {
            let mut ids = vec![layer.primary];
            for compressor in [layer.main, layer.indexer].into_iter().flatten() {
                ids.push(compressor.pre_pool);
                ids.extend(compressor.compressed);
            }
            ids.extend(layer.owned_shared_caches().into_iter().map(|(id, _)| id));
            for id in ids {
                let error = |source| {
                    failure(GenerationError::KvGeometry {
                        layer: layer.layer,
                        source,
                    })
                };
                let (allocation, spans) =
                    self.kv_cache_store.uncommitted_spans(id).map_err(error)?;
                for (offset, length) in spans {
                    let bytes = vec![0xFF_u8; usize::try_from(length).unwrap_or(usize::MAX)];
                    self.device_memory
                        .populate_device_allocation_from_host(allocation, offset, &bytes)
                        .map_err(|source| RuntimeError::StreamBackend {
                            operation: 0,
                            phase: atlas_backend::NumericalExecutionOperation::Execute,
                            source,
                        })?;
                }
            }
        }
        Ok(())
    }
}
