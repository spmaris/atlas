use super::kv_sizing::{
    CompressorGeometries, LayerPlan, SharedGeometries, layers_bytes, plan_layers,
};
use super::*;
use crate::{CompressorCaches, SharedRowCaches};

#[derive(Clone, Copy)]
pub(in crate::runtime::forward) struct LayerCaches {
    pub(in crate::runtime::forward) layer: u32,
    pub(in crate::runtime::forward) primary: KvCacheId,
    pub(in crate::runtime::forward) main: Option<CompressorCaches>,
    pub(in crate::runtime::forward) indexer: Option<CompressorCaches>,
    pub(in crate::runtime::forward) shared: Option<SharedLayer>,
}

/// The caches of the compressed rows a layer attends to. Every layer over the
/// same rows names the same caches; only `owner` extends and releases them.
#[derive(Clone, Copy)]
pub(in crate::runtime::forward) struct SharedLayer {
    owner: u32,
    ratio: u64,
    caches: SharedRowCaches,
}

impl LayerCaches {
    pub(in crate::runtime::forward) fn attention_input(
        self,
        execution: ExecutionContext,
        activation: ActivationId,
    ) -> OperationInput {
        if let Some(shared) = self.shared {
            let members = if shared.owner == self.layer {
                shared.caches.members
            } else {
                None
            };
            return OperationInput::ActivationWithSharedRows {
                execution,
                activation,
                window: self.primary,
                rows: SharedRowCaches {
                    members,
                    ..shared.caches
                },
            };
        }
        match self.main {
            Some(main) => OperationInput::ActivationWithKvCaches {
                execution,
                activation,
                window: self.primary,
                main,
                indexer: self.indexer,
            },
            None => OperationInput::ActivationWithKvCache {
                execution,
                activation,
                kv_cache: self.primary,
            },
        }
    }

    /// The caches this layer owns for shared rows, each with the tokens one of
    /// its rows stands for.
    pub(super) fn owned_shared_caches(&self) -> Vec<(KvCacheId, u64)> {
        let shared = match self.shared {
            Some(shared) if shared.owner == self.layer => shared,
            _ => return Vec::new(),
        };
        let SharedRowCaches {
            members,
            rows,
            index_keys,
        } = shared.caches;
        [
            (members, 1),
            (rows, shared.ratio),
            (index_keys, shared.ratio),
        ]
        .into_iter()
        .filter_map(|(cache, tokens)| cache.map(|cache| (cache, tokens)))
        .collect()
    }
}

pub(super) struct CachePlan {
    pub(super) layers: Vec<LayerPlan>,
    pub(super) bytes: u64,
}

impl<B: DeviceMemoryBackend> Runtime<B> {
    pub(super) fn plan_generation_caches(&self, tokens: u64) -> Result<CachePlan, GenerationError> {
        let layers = match plan_layers(&self.plan, tokens) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        let bytes = match layers_bytes(&layers) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        let available = self.kv_cache_store.available_bytes();
        if bytes > available {
            return Err(GenerationError::KvCapacity {
                requested: bytes,
                available,
            });
        }
        Ok(CachePlan { layers, bytes })
    }

    pub(super) fn create_generation_caches(
        &mut self,
        layers: &[LayerPlan],
    ) -> Result<Vec<LayerCaches>, GenerationError> {
        let mut caches: Vec<LayerCaches> = Vec::new();
        for planned in layers {
            let created = self.create_layer_caches(planned, &caches);
            match created {
                Ok(layer) => caches.push(layer),
                Err(failure) => {
                    let (geometry_layer, primary, partial) = *failure;
                    caches.extend(partial);
                    let (cleanup, additional_cleanup_failures) =
                        self.evict_generation_caches(&caches);
                    return Err(GenerationError::CacheCreation {
                        layer: geometry_layer,
                        primary: Box::new(primary),
                        cleanup,
                        additional_cleanup_failures,
                    });
                }
            }
        }
        Ok(caches)
    }

    fn create_layer_caches(
        &mut self,
        planned: &LayerPlan,
        earlier: &[LayerCaches],
    ) -> Result<LayerCaches, Box<(u32, RuntimeError, Option<LayerCaches>)>> {
        let primary = match self.create_kv_cache(planned.primary) {
            Ok(cache) => cache,
            Err(error) => return Err(Box::new((planned.layer, error, None))),
        };
        let mut layer = LayerCaches {
            layer: planned.layer,
            primary,
            main: None,
            indexer: None,
            shared: None,
        };
        if let Some(geometries) = planned.main {
            match self.create_compressor_caches(geometries) {
                Ok(created) => layer.main = Some(created),
                Err(failure) => {
                    let (error, partial) = *failure;
                    layer.main = partial;
                    return Err(Box::new((planned.layer, error, Some(layer))));
                }
            }
        }
        if let Some(geometries) = planned.indexer {
            match self.create_compressor_caches(geometries) {
                Ok(created) => layer.indexer = Some(created),
                Err(failure) => {
                    let (error, partial) = *failure;
                    layer.indexer = partial;
                    return Err(Box::new((planned.layer, error, Some(layer))));
                }
            }
        }
        if let Some(shared) = planned.shared {
            match self.create_shared_caches(shared, earlier) {
                Ok(created) => layer.shared = Some(created),
                Err(failure) => {
                    let (error, partial) = *failure;
                    layer.shared = partial;
                    return Err(Box::new((planned.layer, error, Some(layer))));
                }
            }
        }
        Ok(layer)
    }

    /// Creates the owner's caches, or finds them among the `earlier` layers.
    fn create_shared_caches(
        &mut self,
        planned: SharedGeometries,
        earlier: &[LayerCaches],
    ) -> Result<SharedLayer, Box<(RuntimeError, Option<SharedLayer>)>> {
        let owned = match planned.owned {
            Some(owned) => owned,
            None => {
                return match earlier
                    .iter()
                    .find(|layer| layer.layer == planned.owner)
                    .and_then(|layer| layer.shared)
                {
                    Some(shared) => Ok(shared),
                    None => Err(Box::new((RuntimeError::ForwardContract, None))),
                };
            }
        };
        let layer = |[members, rows, index_keys]: [Option<KvCacheId>; 3]| SharedLayer {
            owner: planned.owner,
            ratio: planned.ratio,
            caches: SharedRowCaches {
                members,
                rows,
                index_keys,
            },
        };
        let mut caches = [None; 3];
        let geometries = [owned.members, owned.rows, owned.index_keys];
        for (index, geometry) in geometries.into_iter().enumerate() {
            let geometry = match geometry {
                Some(geometry) => geometry,
                None => continue,
            };
            match self.create_kv_cache(geometry) {
                Ok(cache) => caches[index] = Some(cache),
                Err(error) => return Err(Box::new((error, Some(layer(caches))))),
            }
        }
        Ok(layer(caches))
    }

    fn create_compressor_caches(
        &mut self,
        geometries: CompressorGeometries,
    ) -> Result<CompressorCaches, Box<(RuntimeError, Option<CompressorCaches>)>> {
        let pre_pool = match self.create_kv_cache(geometries.pre_pool) {
            Ok(cache) => cache,
            Err(error) => return Err(Box::new((error, None))),
        };
        let compressed = match geometries.compressed {
            Some(geometry) => match self.create_kv_cache(geometry) {
                Ok(cache) => Some(cache),
                Err(error) => {
                    return Err(Box::new((
                        error,
                        Some(CompressorCaches {
                            pre_pool,
                            compressed: None,
                        }),
                    )));
                }
            },
            None => None,
        };
        Ok(CompressorCaches {
            pre_pool,
            compressed,
        })
    }

    pub(super) fn evict_generation_caches(
        &mut self,
        caches: &[LayerCaches],
    ) -> (Option<Box<RuntimeError>>, u64) {
        let mut first = None;
        let mut additional = 0_u64;
        for layer in caches {
            let mut ids = vec![layer.primary];
            for compressor in [layer.main, layer.indexer].into_iter().flatten() {
                ids.push(compressor.pre_pool);
                ids.extend(compressor.compressed);
            }
            ids.extend(layer.owned_shared_caches().into_iter().map(|(id, _)| id));
            for cache in ids {
                match self.evict_kv_cache(cache) {
                    Ok(_) => {}
                    Err(error) => {
                        if first.is_none() {
                            first = Some(Box::new(error));
                        } else {
                            additional += 1;
                        }
                    }
                }
            }
        }
        (first, additional)
    }

    pub(super) fn generation_kv_rows(
        &self,
        caches: &[LayerCaches],
    ) -> Result<(u64, u64), RuntimeError> {
        match caches.first() {
            None => Ok((0, 0)),
            Some(layer) => match self.kv_cache_store.cache(layer.primary) {
                Some(cache) => Ok((
                    cache.committed_rows(),
                    cache.geometry().sequence_capacity_rows(),
                )),
                None => Err(RuntimeError::ForwardContract),
            },
        }
    }
}

#[cfg(test)]
mod tests;
