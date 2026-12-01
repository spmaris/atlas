use super::*;
use crate::{DeviceKvCacheSpan, KvCacheGeometry};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct KvCacheEvictionOutcome {
    cache: KvCacheId,
    bytes: u64,
}

impl KvCacheEvictionOutcome {
    #[must_use]
    pub const fn cache(self) -> KvCacheId {
        self.cache
    }

    #[must_use]
    pub const fn bytes(self) -> u64 {
        self.bytes
    }
}

fn store_failure(cache: Option<KvCacheId>, source: crate::KvCacheStoreError) -> RuntimeError {
    RuntimeError::KvCache(Box::new(KvCacheFailure::Store { cache, source }))
}

impl<B: DeviceMemoryBackend> Runtime<B> {
    pub fn create_kv_cache(
        &mut self,
        geometry: KvCacheGeometry,
    ) -> Result<KvCacheId, RuntimeError> {
        let cache = match self.kv_cache_store.reserve(geometry) {
            Ok(value) => value,
            Err(source) => return Err(store_failure(None, source)),
        };
        let bytes = match geometry.total_bytes() {
            Ok(value) => value,
            Err(source) => {
                let primary = KvCacheFailure::Store {
                    cache: Some(cache),
                    source,
                };
                return Err(self.cancel_kv_reservation(cache, primary));
            }
        };
        let allocation = match self.device_memory.allocate_device_bytes(bytes) {
            Ok(value) => value,
            Err(source) => {
                let primary = KvCacheFailure::Allocation { cache, source };
                return Err(self.cancel_kv_reservation(cache, primary));
            }
        };
        let device = self.device_memory.device().id();
        let mut staged =
            StagedKvCache::new(cache, geometry, device, DeviceKvCacheSpan::new(0, 0, bytes));
        staged.push_allocation(allocation, bytes);
        match self.kv_cache_store.commit(cache, staged) {
            Ok(()) => Ok(cache),
            Err(failure) => {
                let (source, staged) = failure.into_parts();
                let primary = KvCacheFailure::Store {
                    cache: Some(cache),
                    source,
                };
                Err(self.cleanup_staged_kv_cache(cache, staged, primary))
            }
        }
    }

    fn cancel_kv_reservation(&mut self, cache: KvCacheId, primary: KvCacheFailure) -> RuntimeError {
        match self.kv_cache_store.cancel_reservation(cache) {
            Ok(()) => RuntimeError::KvCache(Box::new(primary)),
            Err(cleanup) => RuntimeError::KvCache(Box::new(KvCacheFailure::Cleanup {
                cache,
                primary: Box::new(primary),
                release: None,
                additional_release_failures: 0,
                store: Some(Box::new(cleanup)),
                additional_store_failures: 0,
            })),
        }
    }

    /// Releases a staged allocation the store refused. The reservation is only
    /// cancelled once the capacity of a failed release has been quarantined:
    /// otherwise it keeps withholding the bytes, and that error is reported.
    /// A cancellation error is reported alongside the primary, never dropped.
    fn cleanup_staged_kv_cache(
        &mut self,
        cache: KvCacheId,
        staged: StagedKvCache<B::Allocation>,
        primary: KvCacheFailure,
    ) -> RuntimeError {
        let mut allocations = staged.into_allocations();
        let mut failures = ReleaseFailures::none();
        release_kv_cache_allocations(&mut self.device_memory, &mut allocations, &mut failures);
        let uncertain_bytes = failures.uncertain_bytes();
        let release = failures.into_primary();
        drop(allocations);
        let mut store = None;
        if uncertain_bytes != 0 {
            match self.kv_cache_store.quarantine_bytes(uncertain_bytes) {
                Ok(()) => tracing::warn!(
                    kv_cache_id = cache.value(),
                    quarantined_bytes = uncertain_bytes,
                    total_quarantined_bytes = self.kv_cache_store.quarantined_bytes(),
                    release = "uncertain",
                    phase = "cleanup",
                    result = "quarantined",
                    "withheld KV-cache capacity after release failure"
                ),
                Err(source) => store = Some(Box::new(source)),
            }
        }
        if store.is_none() {
            match self.kv_cache_store.cancel_reservation(cache) {
                Ok(()) => {}
                Err(error) => store = Some(Box::new(error)),
            }
        }
        let (release, additional_release_failures) = match release {
            Some((error, additional)) => (Some(Box::new(error)), additional),
            None => (None, 0),
        };
        if release.is_none() && store.is_none() {
            return RuntimeError::KvCache(Box::new(primary));
        }
        RuntimeError::KvCache(Box::new(KvCacheFailure::Cleanup {
            cache,
            primary: Box::new(primary),
            release,
            additional_release_failures,
            store,
            additional_store_failures: 0,
        }))
    }

    pub fn evict_kv_cache(
        &mut self,
        cache: KvCacheId,
    ) -> Result<KvCacheEvictionOutcome, RuntimeError> {
        let removed = match self.kv_cache_store.evict(cache) {
            Ok(value) => value,
            Err(source) => return Err(store_failure(Some(cache), source)),
        };
        let bytes = removed.allocation_bytes();
        let mut allocations = removed.into_allocations();
        let mut failures = ReleaseFailures::none();
        release_kv_cache_allocations(&mut self.device_memory, &mut allocations, &mut failures);
        let uncertain_bytes = failures.uncertain_bytes();
        drop(allocations);
        let store_error = if uncertain_bytes != 0 {
            match self.kv_cache_store.quarantine_bytes(uncertain_bytes) {
                Ok(()) => {
                    tracing::warn!(
                        kv_cache_id = cache.value(),
                        quarantined_bytes = uncertain_bytes,
                        total_quarantined_bytes = self.kv_cache_store.quarantined_bytes(),
                        backend_kind = self.device_memory.device().backend().name(),
                        device_ordinal = self.device_memory.device().ordinal(),
                        release = "uncertain",
                        phase = "eviction",
                        result = "failed",
                        "withheld KV-cache capacity after eviction release failure"
                    );
                    None
                }
                Err(source) => Some(source),
            }
        } else {
            None
        };
        match (failures.into_primary(), store_error) {
            (Some((source, additional_failures)), Some(store)) => {
                Err(RuntimeError::KvCache(Box::new(KvCacheFailure::Cleanup {
                    cache,
                    primary: Box::new(KvCacheFailure::Release {
                        cache,
                        additional_failures,
                        source,
                    }),
                    release: None,
                    additional_release_failures: 0,
                    store: Some(Box::new(store)),
                    additional_store_failures: 0,
                })))
            }
            (Some((source, additional_failures)), None) => {
                Err(RuntimeError::KvCache(Box::new(KvCacheFailure::Release {
                    cache,
                    additional_failures,
                    source,
                })))
            }
            (None, Some(source)) => Err(store_failure(Some(cache), source)),
            (None, None) => Ok(KvCacheEvictionOutcome { cache, bytes }),
        }
    }
}

#[cfg(test)]
mod tests;
