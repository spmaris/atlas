//! Required groups otherwise load lazily during the first token, one tensor at
//! a time on the calling thread; preloading reads whole batches concurrently.

use super::*;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RequiredPreloadSummary {
    pub groups: u64,
    pub checkpoint_bytes: u64,
    pub h2d_bytes: u64,
    pub elapsed_nanoseconds: u128,
}

pub(super) struct PreloadItem {
    pub(super) group: WeightGroupId,
    pub(super) operation_index: usize,
    pub(super) host: bool,
    pub(super) device: bool,
}

impl<B: DeviceMemoryBackend> Runtime<B> {
    /// Brings every required group to the residency a first token would leave
    /// it in, reading host payloads through the reader pool in batches that
    /// fit the host store, and uploading to the device in plan order.
    ///
    /// The tiers each group needs come from the scheduler's own decision for
    /// the operations that require it. Each group is prepared as for the first
    /// operation that references it, under a synthesized execution context
    /// (trace id 0, token id 0, position 0). A second call loads nothing. An
    /// error is returned as is and leaves whatever the ensure path left.
    pub fn preload_required_weights(&mut self) -> Result<RequiredPreloadSummary, RuntimeError> {
        let started = Instant::now();
        let execution = atlas_core::ExecutionContext::new(
            atlas_core::ExecutionTraceId::new(0),
            atlas_core::TokenId::new(0),
            atlas_core::TokenPosition::new(0),
        );
        let items = match self.required_preload_items(execution) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        let summary = match self.load_preload_items(&items, execution, false, started) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        tracing::info!(
            groups = summary.groups,
            checkpoint_bytes = summary.checkpoint_bytes,
            h2d_bytes = summary.h2d_bytes,
            elapsed_nanoseconds = summary.elapsed_nanoseconds,
            "required weight preload summary"
        );
        Ok(summary)
    }

    /// Loads `items` in batches that fit the host store: each batch's host
    /// payloads are read through the reader pool, then every item is brought
    /// to the tiers it needs. With `release_host` an item's host copy is freed
    /// once its device copy is resident, so the next batch has the room.
    pub(super) fn load_preload_items(
        &mut self,
        items: &[PreloadItem],
        execution: atlas_core::ExecutionContext,
        release_host: bool,
        started: Instant,
    ) -> Result<RequiredPreloadSummary, RuntimeError> {
        let mut measurements = crate::PreparationMeasurements::default();
        let mut next = 0;
        while next < items.len() {
            let end = self.preload_batch_end(items, next);
            let batch = &items[next..end];
            let host_groups: Vec<WeightGroupId> = batch
                .iter()
                .filter(|item| item.host)
                .map(|item| item.group)
                .collect();
            if !host_groups.is_empty() {
                self.prefetch_group_payloads(&host_groups);
            }
            for item in batch {
                for tier in [Tier::Host, Tier::Device] {
                    if (tier == Tier::Host && !item.host) || (tier == Tier::Device && !item.device)
                    {
                        continue;
                    }
                    match self.ensure_weight_group(
                        tier,
                        item.group,
                        item.operation_index,
                        execution,
                        &mut measurements,
                    ) {
                        Ok(_) => {}
                        Err(error) => return Err(error),
                    }
                }
                if release_host {
                    match self.release_host_group_if_resident(item.group) {
                        Ok(()) => {}
                        Err(error) => return Err(error),
                    }
                }
            }
            next = end;
        }
        Ok(RequiredPreloadSummary {
            groups: items.len() as u64,
            checkpoint_bytes: measurements.checkpoint_bytes,
            h2d_bytes: measurements.h2d_bytes,
            elapsed_nanoseconds: started.elapsed().as_nanos(),
        })
    }

    fn release_host_group_if_resident(&mut self, group: WeightGroupId) -> Result<(), RuntimeError> {
        let host_resident = self
            .weights
            .residency
            .state(group)
            .is_some_and(|state| state.host() == TierState::Resident);
        if host_resident {
            match self.release_host_group(group) {
                Ok(_) => {}
                Err(error) => return Err(error),
            }
        }
        Ok(())
    }

    fn required_preload_items(
        &self,
        execution: atlas_core::ExecutionContext,
    ) -> Result<Vec<PreloadItem>, RuntimeError> {
        let mut items: Vec<PreloadItem> = Vec::new();
        let mut position: BTreeMap<WeightGroupId, usize> = BTreeMap::new();
        for (operation_index, operation) in self.plan.operations().iter().enumerate() {
            let actions = match crate::scheduler::required_group_actions(
                operation,
                operation_index,
                execution,
                &self.weights.residency,
            ) {
                Ok(value) => value,
                Err(source) => return Err(RuntimeError::Scheduler(source)),
            };
            for action in self.embedding.retain_loaded(actions) {
                let (group, host) = match action {
                    SchedulerAction::EnsureHost { group, .. } => (group, true),
                    SchedulerAction::EnsureDevice { group, .. } => (group, false),
                    _ => return Err(RuntimeError::ForwardContract),
                };
                let index = *position.entry(group).or_insert_with(|| {
                    items.push(PreloadItem {
                        group,
                        operation_index,
                        host: false,
                        device: false,
                    });
                    items.len() - 1
                });
                if host {
                    items[index].host = true;
                } else {
                    items[index].device = true;
                }
            }
        }
        Ok(items)
    }

    /// End of the batch starting at `start`: the longest run whose host loads
    /// fit the host store's available bytes, and at least one group.
    fn preload_batch_end(&self, items: &[PreloadItem], start: usize) -> usize {
        let mut remaining = self.weights.host_store.available_bytes();
        let mut end = start;
        while end < items.len() {
            let item = &items[end];
            if item.host {
                let bytes = self
                    .weights
                    .expected_groups
                    .get(&item.group)
                    .map_or(0, |expected| expected.byte_len);
                remaining = match remaining.checked_sub(bytes) {
                    Some(value) => value,
                    None if end > start => break,
                    None => 0,
                };
            }
            end += 1;
        }
        end
    }
}
