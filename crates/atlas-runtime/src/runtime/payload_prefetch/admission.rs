//! Moves finished reads into the host store before their expert's turn.
//!
//! Prompt rows decide the experts of a layer long before the first of them
//! runs. Without this, finished reads would fill the read-ahead and the drive
//! would stand still until the experts run.

use super::*;

impl InFlight {
    /// Stores the replies that are there, without waiting.
    fn store_arrived(&mut self) {
        while let Ok((index, read)) = self.results.try_recv() {
            self.store(index, read);
        }
    }

    /// Whether every read of `range` has replied with a payload.
    fn complete(&self, range: &Range<usize>) -> bool {
        self.slots
            .get(range.clone())
            .is_some_and(|slots| slots.iter().all(|slot| matches!(slot, Some(Ok(_)))))
    }
}

impl PayloadPrefetch {
    /// The groups whose reads have all succeeded so far, in the order they were
    /// queued. A failed read stays for the load that needs it, which reports it.
    pub(super) fn arrived_groups(&mut self) -> Vec<WeightGroupId> {
        let mut arrived = Vec::new();
        for batch in self.earlier.iter_mut().chain(&mut self.in_flight) {
            batch.store_arrived();
            let complete = batch
                .groups
                .iter()
                .filter(|(_, range)| batch.complete(range));
            arrived.extend(complete.map(|(group, _)| *group));
        }
        arrived
    }
}

impl<B: DeviceMemoryBackend> Runtime<B> {
    /// Loads the groups whose reads have finished into the host store, which
    /// leaves room for reads that wait. Only groups that rows still need are
    /// loaded, and only while no protected or kept group has to leave for them.
    /// Never waits for a read.
    pub(in crate::runtime) fn admit_arrived_reads(
        &mut self,
        operation_index: usize,
        execution: atlas_core::ExecutionContext,
        measurements: &mut crate::PreparationMeasurements,
    ) -> Result<(), RuntimeError> {
        for group in self.payloads.prefetch.arrived_groups() {
            let bytes = match self.weights.expected_groups.get(&group) {
                Some(expected) if self.weights.keeps(Tier::Host, group) => expected.byte_len,
                Some(_) | None => continue,
            };
            if !self.weights.host_room_beside_kept(bytes) {
                return Ok(());
            }
            match self.ensure_weight_group(
                Tier::Host,
                group,
                operation_index,
                execution,
                measurements,
            ) {
                Ok(_) => {}
                Err(error) => return Err(error),
            }
        }
        Ok(())
    }
}
