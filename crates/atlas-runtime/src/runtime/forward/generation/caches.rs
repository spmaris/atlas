use super::*;
use crate::{GenerationError, KvCacheGeometry, KvCacheRole};

pub(super) struct CachePlan {
    pub(super) geometries: Vec<KvCacheGeometry>,
    pub(super) bytes: u64,
}

impl<B: DeviceMemoryBackend> Runtime<B> {
    pub(super) fn plan_generation_caches(&self, tokens: u64) -> Result<CachePlan, GenerationError> {
        let mut geometries = Vec::new();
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
                Some(AttentionPlan::LatentSink(latent)) if latent.is_window_only() => {
                    (KvCacheRole::KeyValue, 1, latent.head_dimension())
                }
                Some(AttentionPlan::LatentSink(_)) if tokens > 1 => {
                    return Err(GenerationError::LatentSinkSequence { operation });
                }
                _ => continue,
            };
            let geometry =
                KvCacheGeometry::new(layer, role, tokens, heads, head_dimension, StoredDType::F32);
            let layer_bytes = match geometry.total_bytes() {
                Ok(value) => value,
                Err(source) => return Err(GenerationError::KvGeometry { layer, source }),
            };
            bytes = match bytes.checked_add(layer_bytes) {
                Some(value) => value,
                None => {
                    return Err(GenerationError::AccountingOverflow {
                        quantity: "KV cache bytes",
                    });
                }
            };
            geometries.push(geometry);
        }
        let available = self.kv_cache_store.available_bytes();
        if bytes > available {
            return Err(GenerationError::KvCapacity {
                requested: bytes,
                available,
            });
        }
        Ok(CachePlan { geometries, bytes })
    }

    pub(super) fn create_generation_caches(
        &mut self,
        geometries: &[KvCacheGeometry],
    ) -> Result<Vec<(u32, KvCacheId)>, GenerationError> {
        let mut caches = Vec::new();
        for geometry in geometries {
            match self.create_kv_cache(*geometry) {
                Ok(cache) => caches.push((geometry.layer(), cache)),
                Err(primary) => {
                    let (cleanup, additional_cleanup_failures) =
                        self.evict_generation_caches(&caches);
                    return Err(GenerationError::CacheCreation {
                        layer: geometry.layer(),
                        primary: Box::new(primary),
                        cleanup,
                        additional_cleanup_failures,
                    });
                }
            }
        }
        Ok(caches)
    }

    pub(super) fn evict_generation_caches(
        &mut self,
        caches: &[(u32, KvCacheId)],
    ) -> (Option<Box<RuntimeError>>, u64) {
        let mut first = None;
        let mut additional = 0_u64;
        for (_, cache) in caches {
            match self.evict_kv_cache(*cache) {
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
        (first, additional)
    }

    pub(super) fn generation_kv_rows(
        &self,
        caches: &[(u32, KvCacheId)],
    ) -> Result<(u64, u64), RuntimeError> {
        match caches.first() {
            None => Ok((0, 0)),
            Some((_, id)) => match self.kv_cache_store.cache(*id) {
                Some(cache) => Ok((
                    cache.committed_rows(),
                    cache.geometry().sequence_capacity_rows(),
                )),
                None => Err(RuntimeError::ForwardContract),
            },
        }
    }
}
