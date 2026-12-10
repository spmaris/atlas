//! Resident mode for packed expert checkpoints: every routed group is
//! loaded to the device once and never evicted, so the per-token residency
//! bookkeeping of routed experts is skipped.

use super::required_preload::PreloadItem;
use super::*;

impl<B: DeviceMemoryBackend> Runtime<B> {
    /// Loads every routed group that is not yet device resident, reading
    /// payloads through the reader pool in batches that fit the host store and
    /// releasing each group's host copy once its device copy is complete. Then
    /// marks the runtime routed-resident: routed groups are never evicted and
    /// routed use is no longer recorded.
    ///
    /// Refuses with `ResidentWeightsDoNotFit` before loading anything when the
    /// device store's free bytes cannot hold them all. An error during the
    /// load is returned as is; the runtime is then not routed-resident.
    pub fn preload_routed_weights(&mut self) -> Result<RequiredPreloadSummary, RuntimeError> {
        let started = Instant::now();
        let execution = atlas_core::ExecutionContext::new(
            atlas_core::ExecutionTraceId::new(0),
            atlas_core::TokenId::new(0),
            atlas_core::TokenPosition::new(0),
        );
        let (items, required) = match self.routed_preload_items() {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        let available = self.weights.device_store.available_bytes();
        if required > available {
            return Err(RuntimeError::ResidentWeightsDoNotFit {
                required,
                available,
            });
        }
        // Set first so no load can evict a routed group of this very preload.
        self.weights.set_routed_resident(true);
        let summary = match self.load_preload_items(&items, execution, true, started) {
            Ok(value) => value,
            Err(error) => {
                self.weights.set_routed_resident(false);
                return Err(error);
            }
        };
        tracing::info!(
            groups = summary.groups,
            checkpoint_bytes = summary.checkpoint_bytes,
            h2d_bytes = summary.h2d_bytes,
            elapsed_nanoseconds = summary.elapsed_nanoseconds,
            "resident routed weight preload summary"
        );
        Ok(summary)
    }

    /// The routed groups not yet device resident in plan order, each prepared
    /// as for the first operation that references it, and their total bytes.
    fn routed_preload_items(&self) -> Result<(Vec<PreloadItem>, u64), RuntimeError> {
        let mut items: Vec<PreloadItem> = Vec::new();
        let mut seen = BTreeSet::new();
        let mut required = 0_u64;
        for (operation_index, operation) in self.plan.operations().iter().enumerate() {
            let Some(routed) = operation.routed_weight_groups() else {
                continue;
            };
            for group in routed.candidates() {
                if !seen.insert(group) {
                    continue;
                }
                let Some(state) = self.weights.residency.state(group) else {
                    return Err(RuntimeError::UnknownWeightGroup { group });
                };
                if state.device() == TierState::Resident {
                    continue;
                }
                let bytes = match self.weights.expected_groups.get(&group) {
                    Some(expected) => expected.byte_len,
                    None => return Err(RuntimeError::UnknownWeightGroup { group }),
                };
                required = match required.checked_add(bytes) {
                    Some(value) => value,
                    None => return Err(RuntimeError::GroupByteLengthOverflow { group }),
                };
                items.push(PreloadItem {
                    group,
                    operation_index,
                    host: state.host() != TierState::Resident,
                    device: true,
                });
            }
        }
        Ok((items, required))
    }
}
