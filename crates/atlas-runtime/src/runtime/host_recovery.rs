//! One new attempt for host loads that failed. A request that meets a failed
//! read ends with its error; the next one reads the group again. Failed host
//! evictions and failed device tiers are not retried: memory may still be
//! owned there, or the device's state is uncertain.

use super::*;

impl<B: DeviceMemoryBackend> Runtime<B> {
    /// Returns every group whose host load failed to `Absent`, through
    /// [`Runtime::recover_host_group`], and returns how many there were.
    /// Generation calls this once per request and never within one.
    pub fn recover_failed_host_loads(&mut self) -> Result<usize, RuntimeError> {
        let failed: Vec<WeightGroupId> = self
            .weights
            .residency
            .failed_host_loads()
            .iter()
            .copied()
            .collect();
        // A failed preload leaves what was read ahead of the other groups,
        // errors included; a new attempt reads the files again.
        if !failed.is_empty() {
            self.payloads.clear_prefetch();
        }
        for &group in &failed {
            match self.recover_host_group(group) {
                Ok(()) => tracing::warn!(
                    group_id = group.value(),
                    "a failed host weight-group load gets one new attempt"
                ),
                Err(error) => return Err(error),
            }
        }
        Ok(failed.len())
    }
}

#[cfg(test)]
mod tests;
