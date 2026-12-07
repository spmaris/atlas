//! Spare device allocations handed from an evicted group to the next upload.
//!
//! Every routed expert group has the same tensor sizes, so under capacity
//! pressure the allocations of the evicted group fit the incoming group
//! exactly. Spares stay owned: one allocation each, never cloned.
//!
//! The device store holds the spares and counts their bytes, so
//! `resident + reserved + quarantined + spare <= capacity` (see
//! `device_store/spares.rs`). Eviction moves bytes from resident to spare,
//! reuse moves them into the loading group's reservation, and a real
//! `allocate_device_bytes` call happens only after every spare is released.

use super::*;

impl<B: DeviceMemoryBackend> Runtime<B> {
    /// Hands an evicted group's allocations to the store as spares. Returns
    /// the oldest ones beyond the store's byte bound; the caller releases them.
    pub(super) fn keep_spares(
        &mut self,
        evicted: Vec<OwnedDeviceAllocation<B::Allocation>>,
    ) -> Vec<OwnedDeviceAllocation<B::Allocation>> {
        self.weights.device_store.keep_spares(evicted)
    }

    pub(super) fn release_spares_at_shutdown(&mut self) {
        let mut allocations = self.weights.device_store.take_all_spares();
        let mut failures = ReleaseFailures::none();
        release_all(&mut self.device_memory, &mut allocations, &mut failures);
        let uncertain_bytes = failures.uncertain_bytes();
        if let Some((error, additional)) = failures.into_primary() {
            tracing::error!(
                additional_failures = additional,
                unconfirmed_bytes = uncertain_bytes,
                error = %error,
                "runtime shutdown could not confirm release of every spare device allocation"
            );
        }
    }
}

/// Supplies the allocation for one tensor of `group`: a spare of exactly
/// `byte_len` bytes when `reusable`, otherwise a new backend allocation made
/// only after every spare has been released.
///
/// `reusable` must hold only when the upload will overwrite all `byte_len`
/// bytes, because a spare still holds its previous group's contents.
pub(super) fn obtain_device_allocation<B: DeviceMemoryBackend>(
    device_memory: &mut B,
    device_store: &mut DeviceStore<B::Allocation>,
    group: WeightGroupId,
    tensor: TensorId,
    byte_len: u64,
    reusable: bool,
) -> Result<B::Allocation, RuntimeError> {
    if reusable && let Some(allocation) = device_store.take_spare(group, byte_len) {
        return Ok(allocation);
    }
    let mut allocations = device_store.take_all_spares();
    if !allocations.is_empty() {
        let mut failures = ReleaseFailures::none();
        release_all(device_memory, &mut allocations, &mut failures);
        let uncertain_bytes = failures.uncertain_bytes();
        // Allocations whose explicit release failed receive their one Drop
        // fallback here; their bytes stay withheld.
        drop(allocations);
        let quarantine_failure = quarantine_uncertain_bytes(device_store, group, uncertain_bytes);
        if let Some((source, additional_failures)) = failures.into_primary() {
            let primary = RuntimeError::DeviceRelease {
                group,
                additional_failures,
                source,
            };
            return Err(match quarantine_failure {
                Some(store) => RuntimeError::DeviceCleanup {
                    group,
                    detail: Box::new(DeviceCleanupFailure::new(
                        Box::new(primary),
                        None,
                        0,
                        Some(store),
                        None,
                    )),
                },
                None => primary,
            });
        }
    }
    match device_memory.allocate_device_bytes(byte_len) {
        Ok(value) => Ok(value),
        Err(source) => Err(RuntimeError::DeviceAllocation {
            group,
            tensor,
            source,
        }),
    }
}
