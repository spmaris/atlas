use super::*;
use crate::{GenerationError, KvCacheGeometry, KvCacheRole};

#[derive(Clone, Copy)]
pub(in crate::runtime::forward) struct LayerCaches {
    pub(in crate::runtime::forward) layer: u32,
    pub(in crate::runtime::forward) primary: KvCacheId,
    pub(in crate::runtime::forward) pooling: Option<(KvCacheId, Option<KvCacheId>)>,
}

pub(super) struct LayerPlan {
    layer: u32,
    primary: KvCacheGeometry,
    pooling: Option<(KvCacheGeometry, Option<KvCacheGeometry>)>,
}

pub(super) struct CachePlan {
    pub(super) layers: Vec<LayerPlan>,
    pub(super) bytes: u64,
}

impl LayerPlan {
    fn geometries(&self) -> Vec<KvCacheGeometry> {
        let mut all = vec![self.primary];
        if let Some((pre_pool, compressed)) = self.pooling {
            all.push(pre_pool);
            all.extend(compressed);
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
            let pooling = match planned.attention() {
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
                        Some((
                            make(KvCacheRole::KeyAndValuePlanes, tokens, 1, width),
                            compressed,
                        ))
                    }
                    None => None,
                },
                _ => None,
            };
            let entry = LayerPlan {
                layer,
                primary,
                pooling,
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
            pooling: None,
        };
        let (pre_pool_geometry, compressed_geometry) = match planned.pooling {
            Some(value) => value,
            None => return Ok(layer),
        };
        let pre_pool = match self.create_kv_cache(pre_pool_geometry) {
            Ok(cache) => cache,
            Err(error) => return Err(Box::new((planned.layer, error, Some(layer)))),
        };
        layer.pooling = Some((pre_pool, None));
        let compressed = match compressed_geometry {
            Some(geometry) => match self.create_kv_cache(geometry) {
                Ok(cache) => Some(cache),
                Err(error) => return Err(Box::new((planned.layer, error, Some(layer)))),
            },
            None => None,
        };
        layer.pooling = Some((pre_pool, compressed));
        Ok(layer)
    }

    pub(super) fn evict_generation_caches(
        &mut self,
        caches: &[LayerCaches],
    ) -> (Option<Box<RuntimeError>>, u64) {
        let mut first = None;
        let mut additional = 0_u64;
        for layer in caches {
            let mut ids = vec![layer.primary];
            if let Some((pre_pool, compressed)) = layer.pooling {
                ids.push(pre_pool);
                ids.extend(compressed);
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
