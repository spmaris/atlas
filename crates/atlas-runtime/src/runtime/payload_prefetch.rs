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
//!
//! What is read ahead is bounded: the groups queued on the readers, being read
//! or read and not yet claimed take at most `READ_AHEAD_BYTES`, or one group if
//! that is larger. The other groups wait here, in the order the walk asked for
//! them, and are queued as earlier ones are claimed. A group claimed while it
//! still waits is read by the claiming thread itself, so no load ever depends
//! on room in the queue.

use std::{
    collections::{BTreeMap, BTreeSet, VecDeque},
    ops::Range,
    sync::mpsc::Receiver,
    time::Instant,
};

use atlas_core::WeightGroupId;

use super::payload_readers::{Companion, PayloadRead, PayloadReply, ReadJob};
use super::payload_source::PayloadSource;
use super::weight_residency::WeightResidency;
use super::*;

/// Bytes of weight groups that may be read ahead of their use at once. They lie
/// beside the host store, so a memory budget has to count them.
const READ_AHEAD_BYTES: u64 = 1 << 30;

/// Host bytes a memory budget leaves for payload buffers beside the host store
/// of a plan that pages its experts, 1 GiB + 224 MiB. Other plans get no such
/// reserve, and their pool a smaller cap.
///
/// The reads ahead and the buffers kept for the next reads
/// (`payload_buffer_pool`) then each have a bound of 1 GiB, but they trade
/// places: a read takes a kept buffer and an evicted expert gives one back. The
/// measured peak of everything beside the store was 1.52 GB, so about 4 GB of
/// the 5.6 GB reserve (this and the 4 GiB margin) stay free. If both were full
/// they would take 2 GiB, 0.78 GiB of it out of the 4 GiB margin.
pub const PAYLOAD_BUFFER_BYTES: u64 = (1 << 30) + (224 << 20);

struct InFlight {
    results: Receiver<PayloadReply>,
    groups: Vec<(WeightGroupId, Range<usize>)>,
    slots: Vec<Option<PayloadRead>>,
    arrived: Vec<bool>,
}

impl InFlight {
    fn new(
        results: Receiver<PayloadReply>,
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

    fn store(&mut self, index: usize, read: Option<PayloadRead>) {
        if let (Some(slot), Some(seen)) = (self.slots.get_mut(index), self.arrived.get_mut(index)) {
            *slot = read;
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
pub(super) struct PayloadPrefetch {
    groups: BTreeMap<WeightGroupId, VecDeque<Option<PayloadRead>>>,
    in_flight: Option<InFlight>,
    /// Earlier batches still in flight while read-ahead is retained across
    /// routed operations.
    earlier: Vec<InFlight>,
    /// Groups to queue once there is room, in the order of the walk. Each group
    /// is here at most once, so the plan's group count bounds the length.
    waiting: VecDeque<WeightGroupId>,
    /// See `READ_AHEAD_BYTES`.
    limit: u64,
    /// Most bytes ever read ahead at once.
    peak: u64,
    /// Keeps unclaimed read-ahead across routed operations until released.
    retain: bool,
    nanoseconds: u128,
}

impl Default for PayloadPrefetch {
    fn default() -> Self {
        Self {
            groups: BTreeMap::new(),
            in_flight: None,
            earlier: Vec::new(),
            waiting: VecDeque::new(),
            limit: READ_AHEAD_BYTES,
            peak: 0,
            retain: false,
            nanoseconds: 0,
        }
    }
}

impl PayloadPrefetch {
    pub(super) fn collect(&mut self) {
        let batches = self.earlier.drain(..).chain(self.in_flight.take());
        let batches: Vec<InFlight> = batches.collect();
        if batches.is_empty() {
            return;
        }
        let started = Instant::now();
        for mut batch in batches {
            while let Ok((index, read)) = batch.results.recv() {
                batch.store(index, read);
            }
            for (group, range) in std::mem::take(&mut batch.groups) {
                let slots = batch.take_range(range);
                self.groups.insert(group, slots);
            }
        }
        self.add_nanoseconds(started);
    }

    /// The reads of `group`, waiting for those in flight. Empty for a group
    /// that was never queued, which then waits no longer either.
    pub(super) fn take_group(&mut self, group: WeightGroupId) -> VecDeque<Option<PayloadRead>> {
        self.waiting.retain(|waiting| *waiting != group);
        if let Some(slots) = Self::take_from(&mut self.in_flight, group, &mut self.nanoseconds) {
            return slots;
        }
        let holder = self
            .earlier
            .iter()
            .position(|batch| batch.groups.iter().any(|(id, _)| *id == group));
        if let Some(index) = holder {
            let mut batch = Some(self.earlier.remove(index));
            let taken = Self::take_from(&mut batch, group, &mut self.nanoseconds);
            if let Some(batch) = batch {
                self.earlier.insert(index, batch);
            }
            if let Some(slots) = taken {
                return slots;
            }
        }
        self.groups.remove(&group).unwrap_or_default()
    }

    fn take_from(
        in_flight: &mut Option<InFlight>,
        group: WeightGroupId,
        nanoseconds: &mut u128,
    ) -> Option<VecDeque<Option<PayloadRead>>> {
        let batch = in_flight.as_mut()?;
        let position = batch.groups.iter().position(|(id, _)| *id == group)?;
        let (_, range) = batch.groups.remove(position);
        let started = Instant::now();
        let slots = batch.take_range(range);
        if batch.groups.is_empty() {
            // Every read of the batch belongs to a taken group, so every reply
            // has arrived unless the readers are gone.
            *in_flight = None;
        }
        *nanoseconds = nanoseconds.saturating_add(started.elapsed().as_nanos());
        Some(slots)
    }

    /// Groups queued, being read or read, and not yet taken.
    fn pending(&self) -> impl Iterator<Item = WeightGroupId> + '_ {
        self.in_flight
            .iter()
            .chain(&self.earlier)
            .flat_map(|batch| batch.groups.iter().map(|(group, _)| *group))
            .chain(self.groups.keys().copied())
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
    /// Sets how many bytes may be read ahead of their use at once.
    #[must_use]
    pub fn with_read_ahead_bytes(mut self, bytes: u64) -> Self {
        self.payloads.prefetch.limit = bytes;
        self
    }

    /// Asks for the payloads of `groups` (storage misses, in action order) to
    /// be read ahead, starts as many reads as the limit and the host store
    /// allow, and returns without waiting.
    pub(super) fn prefetch_group_payloads(&mut self, groups: &[WeightGroupId]) {
        if !self.payloads.prefetch.retain {
            self.payloads.clear_prefetch();
        }
        let prefetch = &self.payloads.prefetch;
        let mut known: BTreeSet<WeightGroupId> = prefetch.pending().collect();
        known.extend(&prefetch.waiting);
        for group in groups {
            if self.weights.host_store.group(*group).is_none() && known.insert(*group) {
                self.payloads.prefetch.waiting.push_back(*group);
            }
        }
        self.payloads.queue_waiting_reads(&self.weights);
    }

    /// Most bytes of weight groups that were read ahead of their use at once.
    #[must_use]
    pub const fn read_ahead_peak_bytes(&self) -> u64 {
        self.payloads.prefetch.peak
    }

    #[must_use]
    pub fn payload_reader_threads(&self) -> usize {
        self.payloads.reader_threads()
    }
}

impl PayloadSource {
    /// Takes what was read ahead of `group` and queues waiting groups in the
    /// room it leaves.
    pub(super) fn claim_read_ahead<A>(
        &mut self,
        weights: &WeightResidency<A>,
        group: WeightGroupId,
    ) -> VecDeque<Option<PayloadRead>> {
        let slots = self.prefetch.take_group(group);
        self.queue_waiting_reads(weights);
        slots
    }

    /// Queues waiting groups in order while the bytes read ahead stay within
    /// the limit and the host store could admit them all. A single group may
    /// exceed the limit. A group the store would refuse keeps waiting.
    fn queue_waiting_reads<A>(&mut self, weights: &WeightResidency<A>) {
        if self.prefetch.waiting.is_empty() {
            return;
        }
        let pending = self.prefetch.pending();
        let mut held = pending
            .filter_map(|group| weights.expected_groups.get(&group))
            .fold(0_u64, |sum, expected| sum.saturating_add(expected.byte_len));
        let alone = held == 0;
        let mut selected: Vec<(WeightGroupId, usize)> = Vec::new();
        let mut tasks: Vec<ReadJob> = Vec::new();
        while let Some(group) = self.prefetch.waiting.front().copied() {
            let expected = match weights.expected_groups.get(&group) {
                Some(value) if weights.host_store.group(group).is_none() => value,
                Some(_) | None => {
                    self.prefetch.waiting.pop_front();
                    continue;
                }
            };
            let wanted = held.saturating_add(expected.byte_len);
            if (held > 0 && wanted > self.prefetch.limit)
                || weights.host_admission_bound(wanted) < wanted
            {
                break;
            }
            self.prefetch.waiting.pop_front();
            held = wanted;
            selected.push((group, expected.tensors.len()));
            let mut members = expected.tensors.iter();
            while let Some(tensor) = members.next() {
                let companion = if tensor.shares_range_with_next {
                    members.next().map(|next| Companion {
                        name: next.logical_name.clone(),
                        byte_len: next.byte_len,
                        buffer: None,
                    })
                } else {
                    None
                };
                tasks.push(ReadJob {
                    name: tensor.logical_name.clone(),
                    tensor_byte_len: tensor.tensor_byte_len,
                    byte_offset: tensor.byte_offset,
                    byte_len: tensor.byte_len,
                    shape: tensor.shape.clone(),
                    buffer: None,
                    companion,
                });
            }
        }
        // One read with nothing beside it gains nothing from a reader thread.
        let lone = tasks.len() == 1 && alone && self.prefetch.waiting.is_empty();
        if tasks.is_empty() || lone {
            return;
        }
        self.prefetch.peak = self.prefetch.peak.max(held);
        let started = Instant::now();
        // Buffers are taken here, on the calling thread, and moved into the
        // jobs; a read that fails returns none, which only costs a later fresh
        // allocation.
        let reads = tasks.iter().map(ReadJob::payload_count).sum();
        let jobs: Vec<ReadJob> = tasks
            .into_iter()
            .map(|job| ReadJob {
                buffer: self.pool.take(job.byte_len),
                companion: job.companion.map(|companion| Companion {
                    buffer: self.pool.take(companion.byte_len),
                    ..companion
                }),
                ..job
            })
            .collect();
        match self.readers.submit(jobs) {
            Ok(results) => {
                let batch = Some(InFlight::new(results, selected, reads));
                let prefetch = &mut self.prefetch;
                if let Some(earlier) = std::mem::replace(&mut prefetch.in_flight, batch) {
                    prefetch.earlier.push(earlier);
                }
            }
            Err(returned) => {
                for job in returned {
                    let companion = job.companion.and_then(|companion| companion.buffer);
                    for buffer in [job.buffer, companion].into_iter().flatten() {
                        self.pool.give(buffer);
                    }
                }
            }
        }
        let submitted = started.elapsed().as_nanos();
        let prefetch = &mut self.prefetch;
        prefetch.nanoseconds = prefetch.nanoseconds.saturating_add(submitted);
    }

    /// Forgets the groups that wait for room and waits for any in-flight batch,
    /// so no reader is writing into a buffer that is about to be dropped or
    /// reused, then discards unclaimed results; buffers of successful unclaimed
    /// reads go back to the pool.
    pub(super) fn clear_prefetch(&mut self) {
        self.prefetch.waiting.clear();
        self.prefetch.collect();
        for (_, slots) in std::mem::take(&mut self.prefetch.groups) {
            for (payload, _) in slots.into_iter().flatten().flatten() {
                self.pool.give(payload.into_buffer());
            }
        }
        self.prefetch.nanoseconds = 0;
    }

    /// Ends one routed operation's read-ahead: unclaimed reads are discarded
    /// unless read-ahead is retained across operations.
    pub(super) fn finish_prefetch(&mut self) {
        if !self.prefetch.retain {
            self.clear_prefetch();
        }
    }

    /// Keeps (`true`) or stops keeping read-ahead across routed operations.
    /// Stopping discards what is still unclaimed.
    pub(super) fn retain_prefetch(&mut self, retain: bool) {
        self.prefetch.retain = retain;
        if !retain {
            self.clear_prefetch();
        }
    }
}

mod admission;
#[cfg(test)]
mod tests;
