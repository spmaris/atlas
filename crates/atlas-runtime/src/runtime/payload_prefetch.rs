//! Read-ahead of the checkpoint payloads of one routed operation.
//!
//! The selected groups of a routed operation are known before any is loaded,
//! and a storage miss is dominated by checkpoint reads
//! that were strictly serial. Starting the read-ahead only queues the reads on
//! the persistent reader threads (`payload_readers`); it does not wait. A host
//! load that claims a group of the batch blocks only until the reads of that
//! group have replied, keeping the replies of later groups, so the device
//! upload of one group overlaps the reads of the groups after it. The ordinary
//! per-group host load then consumes the payloads in the order it would have
//! read them. Threads perform positioned file reads into private buffers and
//! nothing else: reservation, admission, eviction, commit, logging and
//! measurement all stay on the calling thread, so every observable decision is
//! unchanged.

use std::{
    collections::{BTreeMap, VecDeque},
    ops::Range,
    sync::mpsc::Receiver,
    time::Instant,
};

use atlas_core::WeightGroupId;

use super::payload_readers::{PayloadRead, ReadJob};
use super::payload_source::PayloadSource;
use super::*;

struct InFlight {
    results: Receiver<(usize, PayloadRead)>,
    groups: Vec<(WeightGroupId, Range<usize>)>,
    slots: Vec<Option<PayloadRead>>,
    arrived: Vec<bool>,
}

impl InFlight {
    fn new(
        results: Receiver<(usize, PayloadRead)>,
        selected: Vec<(WeightGroupId, usize)>,
        reads: usize,
    ) -> Self {
        let mut start = 0_usize;
        let mut groups = Vec::with_capacity(selected.len());
        for (group, count) in selected {
            let end = start.saturating_add(count);
            groups.push((group, start..end));
            start = end;
        }
        Self {
            results,
            groups,
            slots: (0..reads).map(|_| None).collect(),
            arrived: vec![false; reads],
        }
    }

    fn store(&mut self, index: usize, read: PayloadRead) {
        if let (Some(slot), Some(seen)) = (self.slots.get_mut(index), self.arrived.get_mut(index)) {
            *slot = Some(read);
            *seen = true;
        }
    }

    fn take_range(&mut self, range: Range<usize>) -> VecDeque<Option<PayloadRead>> {
        while !range
            .clone()
            .all(|index| self.arrived.get(index).copied().unwrap_or(true))
        {
            match self.results.recv() {
                Ok((index, read)) => self.store(index, read),
                Err(_) => break,
            }
        }
        range
            .map(|index| self.slots.get_mut(index).and_then(Option::take))
            .collect()
    }
}

/// Read-ahead results keyed by group, one slot per tensor in group order. A
/// `None` slot was not read ahead and is read serially by its consumer.
#[derive(Default)]
pub(super) struct PayloadPrefetch {
    groups: BTreeMap<WeightGroupId, VecDeque<Option<PayloadRead>>>,
    in_flight: Option<InFlight>,
    nanoseconds: u128,
}

impl PayloadPrefetch {
    pub(super) fn collect(&mut self) {
        let Some(mut batch) = self.in_flight.take() else {
            return;
        };
        let started = Instant::now();
        while let Ok((index, read)) = batch.results.recv() {
            batch.store(index, read);
        }
        for (group, range) in std::mem::take(&mut batch.groups) {
            let slots = batch.take_range(range);
            self.groups.insert(group, slots);
        }
        self.add_nanoseconds(started);
    }

    pub(super) fn take_group(&mut self, group: WeightGroupId) -> VecDeque<Option<PayloadRead>> {
        let Some(batch) = self.in_flight.as_mut() else {
            return self.groups.remove(&group).unwrap_or_default();
        };
        let Some(position) = batch.groups.iter().position(|(id, _)| *id == group) else {
            return self.groups.remove(&group).unwrap_or_default();
        };
        let (_, range) = batch.groups.remove(position);
        let started = Instant::now();
        let slots = batch.take_range(range);
        if batch.groups.is_empty() {
            // Every read of the batch belongs to a taken group, so every reply
            // has arrived unless the readers are gone.
            self.in_flight = None;
        }
        self.add_nanoseconds(started);
        slots
    }

    fn add_nanoseconds(&mut self, started: Instant) {
        self.nanoseconds = self
            .nanoseconds
            .saturating_add(started.elapsed().as_nanos());
    }

    /// Read-ahead wall time since it was last taken: submission plus the time
    /// blocked waiting for reads in `take_group`. Each group loaded from
    /// storage takes what accumulated since the previous one, so
    /// `payload_wait_nanoseconds` covers the wait of the group that blocked.
    pub(super) fn take_nanoseconds(&mut self) -> u128 {
        std::mem::take(&mut self.nanoseconds)
    }
}

impl<B: DeviceMemoryBackend> Runtime<B> {
    /// Starts reading ahead the payloads of the longest prefix of `groups`
    /// (storage misses, in action order) that the host store could admit, and
    /// returns without waiting. Bytes beyond `host_admission_bound` are left
    /// to the serial path, so no read-ahead holds bytes the store would
    /// refuse.
    pub(super) fn prefetch_group_payloads(&mut self, groups: &[WeightGroupId]) {
        self.payloads.clear_prefetch();
        // The selection below never spends more than this, so the bound only
        // needs to be exact up to it.
        let mut wanted: u64 = 0;
        for group in groups {
            let Some(expected) = self.weights.expected_groups.get(group) else {
                break;
            };
            if self.weights.host_store.group(*group).is_none() {
                wanted = wanted.saturating_add(expected.byte_len);
            }
        }
        let mut budget = self.weights.host_admission_bound(wanted);
        let mut selected: Vec<(WeightGroupId, usize)> = Vec::new();
        let mut tasks: Vec<ReadJob> = Vec::new();
        for group in groups {
            let Some(expected) = self.weights.expected_groups.get(group) else {
                break;
            };
            if self.weights.host_store.group(*group).is_some()
                || selected.iter().any(|(id, _)| id == group)
            {
                continue;
            }
            budget = match budget.checked_sub(expected.byte_len) {
                Some(value) => value,
                None => break,
            };
            selected.push((*group, expected.tensors.len()));
            for tensor in &expected.tensors {
                tasks.push(ReadJob {
                    name: tensor.logical_name.clone(),
                    tensor_byte_len: tensor.tensor_byte_len,
                    byte_offset: tensor.byte_offset,
                    byte_len: tensor.byte_len,
                    shape: tensor.shape.clone(),
                    buffer: None,
                });
            }
        }
        if tasks.len() < 2 {
            return;
        }
        let started = Instant::now();
        // Buffers are taken here, on the calling thread, and moved into the
        // jobs; a read that fails returns none, which only costs a later fresh
        // allocation.
        let reads = tasks.len();
        let jobs: Vec<ReadJob> = tasks
            .into_iter()
            .map(|job| ReadJob {
                buffer: self.payloads.pool.take(job.byte_len),
                ..job
            })
            .collect();
        match self.payloads.readers.submit(jobs) {
            Ok(results) => {
                self.payloads.prefetch.in_flight = Some(InFlight::new(results, selected, reads));
            }
            Err(returned) => {
                for job in returned {
                    if let Some(buffer) = job.buffer {
                        self.payloads.pool.give(buffer);
                    }
                }
            }
        }
        self.payloads.prefetch.nanoseconds = started.elapsed().as_nanos();
    }

    #[must_use]
    pub fn payload_reader_threads(&self) -> usize {
        self.payloads.reader_threads()
    }
}

impl PayloadSource {
    /// Waits for any in-flight batch, so no reader is writing into a buffer
    /// that is about to be dropped or reused, then discards unclaimed results;
    /// buffers of successful unclaimed reads go back to the pool.
    pub(super) fn clear_prefetch(&mut self) {
        self.prefetch.collect();
        for (_, slots) in std::mem::take(&mut self.prefetch.groups) {
            for (payload, _) in slots.into_iter().flatten().flatten() {
                self.pool.give(payload.into_buffer());
            }
        }
        self.prefetch.nanoseconds = 0;
    }
}

#[cfg(test)]
mod tests;
