//! Spare device allocations handed from an evicted group to the next upload.

use super::*;

const SPARE_GROUPS: usize = 2;

impl<B: DeviceMemoryBackend> Runtime<B> {
    pub(super) fn keep_spares(
        &mut self,
        evicted: Vec<OwnedDeviceAllocation<B::Allocation>>,
    ) -> Vec<OwnedDeviceAllocation<B::Allocation>> {
        let limit = evicted.len().saturating_mul(SPARE_GROUPS);
        self.device_spares.extend(evicted);
        let excess = self.device_spares.len().saturating_sub(limit);
        self.device_spares.drain(..excess).collect()
    }

    pub(super) fn release_spares_at_shutdown(&mut self) {
        let mut allocations = std::mem::take(&mut self.device_spares);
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
    spares: &mut Vec<OwnedDeviceAllocation<B::Allocation>>,
    device_memory: &mut B,
    device_store: &mut DeviceStore<B::Allocation>,
    group: WeightGroupId,
    tensor: TensorId,
    byte_len: u64,
    reusable: bool,
) -> Result<B::Allocation, RuntimeError> {
    if reusable && let Some(index) = spares.iter().position(|spare| spare.byte_len() == byte_len) {
        return Ok(spares.remove(index).allocation);
    }
    let mut allocations = std::mem::take(spares);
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
