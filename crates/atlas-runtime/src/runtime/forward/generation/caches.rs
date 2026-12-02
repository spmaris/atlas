use super::*;
use crate::{CompressorCaches, GenerationError, KvCacheGeometry, KvCacheRole};

#[derive(Clone, Copy)]
pub(in crate::runtime::forward) struct LayerCaches {
    pub(in crate::runtime::forward) layer: u32,
    pub(in crate::runtime::forward) primary: KvCacheId,
    pub(in crate::runtime::forward) main: Option<CompressorCaches>,
    pub(in crate::runtime::forward) indexer: Option<CompressorCaches>,
}

impl LayerCaches {
    pub(in crate::runtime::forward) fn attention_input(
        self,
        execution: ExecutionContext,
        activation: ActivationId,
    ) -> OperationInput {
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
}

#[derive(Clone, Copy)]
pub(super) struct CompressorGeometries {
    pre_pool: KvCacheGeometry,
    compressed: Option<KvCacheGeometry>,
}

pub(super) struct LayerPlan {
    layer: u32,
    primary: KvCacheGeometry,
    main: Option<CompressorGeometries>,
    indexer: Option<CompressorGeometries>,
}

pub(super) struct CachePlan {
    pub(super) layers: Vec<LayerPlan>,
    pub(super) bytes: u64,
}

impl LayerPlan {
    fn geometries(&self) -> Vec<KvCacheGeometry> {
        let mut all = vec![self.primary];
        for compressor in [self.main, self.indexer].into_iter().flatten() {
            all.push(compressor.pre_pool);
            all.extend(compressor.compressed);
        }
        all
    }
}

impl<B: DeviceMemoryBackend> Runtime<B> {
    pub(super) fn plan_generation_caches(&self, tokens: u64) -> Result<CachePlan, GenerationError> {
        let mut layers = Vec::new();
        let mut bytes = 0_u64;
        for (operation, planned) in self.plan.operations().iter().enumerate() {
            let layer = match planned.kind() {
                OperationKind::Attention { layer } => *layer,
                _ => continue,
            };
            let (role, heads, head_dimension) = match planned.attention() {
                Some(AttentionPlan::DensePrefix(dense)) => (
                    KvCacheRole::KeyAndValuePlanes,
                    dense.heads(),
                    dense.head_dimension(),
                ),
                Some(AttentionPlan::LatentSink(latent))
                    if latent.is_window_only() || latent.compressor_only().is_some() =>
                {
                    (KvCacheRole::KeyValue, 1, latent.head_dimension())
                }
                Some(AttentionPlan::LatentSink(_)) if tokens > 1 => {
                    return Err(GenerationError::LatentSinkSequence { operation });
                }
                _ => continue,
            };
            let make = |role, rows, heads, head_dimension| {
                KvCacheGeometry::new(layer, role, rows, heads, head_dimension, StoredDType::F32)
            };
            let primary = make(role, tokens, heads, head_dimension);
            let main = match planned.attention() {
                Some(AttentionPlan::LatentSink(latent)) => match latent.compressor_only() {
                    Some((ratio, compressor)) => {
                        let width = match compressor
                            .head_dim()
                            .checked_mul(u64::from(compressor.coefficient()))
                        {
                            Some(value) => value,
                            None => {
                                return Err(GenerationError::AccountingOverflow {
                                    quantity: "KV cache bytes",
                                });
                            }
                        };
                        let groups = match u64::from(ratio) {
                            0 => 0,
                            ratio => tokens / ratio,
                        };
                        let compressed = if groups == 0 {
                            None
                        } else {
                            Some(make(KvCacheRole::KeyValue, groups, 1, width))
                        };
                        Some(CompressorGeometries {
                            pre_pool: make(KvCacheRole::KeyAndValuePlanes, tokens, 1, width),
                            compressed,
                        })
                    }
                    None => None,
                },
                _ => None,
            };
            let entry = LayerPlan {
                layer,
                primary,
                main,
                indexer: None,
            };
            for geometry in entry.geometries() {
                let geometry_bytes = match geometry.total_bytes() {
                    Ok(value) => value,
                    Err(source) => return Err(GenerationError::KvGeometry { layer, source }),
                };
                bytes = match bytes.checked_add(geometry_bytes) {
                    Some(value) => value,
                    None => {
                        return Err(GenerationError::AccountingOverflow {
                            quantity: "KV cache bytes",
                        });
                    }
                };
            }
            layers.push(entry);
        }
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
            let created = self.create_layer_caches(planned);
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
        Ok(layer)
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
