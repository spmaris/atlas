//! Read-ahead of the checkpoint payloads of one routed operation.

use std::{
    collections::{BTreeMap, VecDeque},
    sync::mpsc::Receiver,
    time::Instant,
};

use atlas_core::WeightGroupId;

use super::payload_readers::{PayloadRead, ReadJob};
use super::payload_source::PayloadSource;
use super::*;

struct InFlight {
    results: Receiver<(usize, PayloadRead)>,
    groups: Vec<(WeightGroupId, usize)>,
    reads: usize,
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
        let Some(batch) = self.in_flight.take() else {
            return;
        };
        let started = Instant::now();
        let mut slots: Vec<Option<PayloadRead>> = (0..batch.reads).map(|_| None).collect();
        while let Ok((index, read)) = batch.results.recv() {
            if let Some(slot) = slots.get_mut(index) {
                *slot = Some(read);
            }
        }
        let mut slots = slots.into_iter();
        for (group, count) in batch.groups {
            self.groups
                .insert(group, slots.by_ref().take(count).collect());
        }
        self.nanoseconds = self
            .nanoseconds
            .saturating_add(started.elapsed().as_nanos());
    }

    pub(super) fn take_group(&mut self, group: WeightGroupId) -> VecDeque<Option<PayloadRead>> {
        if self
            .in_flight
            .as_ref()
            .is_some_and(|batch| batch.groups.iter().any(|(id, _)| *id == group))
        {
            self.collect();
        }
        self.groups.remove(&group).unwrap_or_default()
    }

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
        let mut tasks: Vec<(String, u64)> = Vec::new();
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
                tasks.push((tensor.logical_name.clone(), tensor.byte_len));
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
            .map(|(name, byte_len)| ReadJob {
                buffer: self.payloads.pool.take(byte_len),
                name,
                byte_len,
            })
            .collect();
        match self.payloads.readers.submit(jobs) {
            Ok(results) => {
                self.payloads.prefetch.in_flight = Some(InFlight {
                    results,
                    groups: selected,
                    reads,
                });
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
