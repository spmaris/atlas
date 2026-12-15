use std::collections::VecDeque;

use super::reads::Reads;
use crate::runtime::payload_readers::{PayloadReaders, ReadJob};

/// The most started batches the store keeps; older ones are dropped.
pub(in crate::runtime) const STORED_BATCHES: usize = 32;

/// What identifies a batch: the checkpoint range of each job, in order.
type Key = Vec<(String, u64, u64)>;

fn key_of(jobs: &[ReadJob]) -> Key {
    jobs.iter()
        .map(|job| (job.name.clone(), job.byte_offset, job.byte_len))
        .collect()
}

/// Read batches started ahead of the step that needs them. Bytes at the same
/// checkpoint range are identical, so a batch with exactly the wanted ranges
/// can stand in for a fresh one; one never wanted is dropped unread.
#[derive(Default)]
pub(in crate::runtime) struct ReadStore {
    batches: VecDeque<(Key, Reads)>,
}

impl ReadStore {
    /// Submits `jobs` and keeps the started batch for a later `start`.
    pub(in crate::runtime) fn prefetch(
        &mut self,
        readers: &mut PayloadReaders,
        jobs: Vec<ReadJob>,
    ) {
        let key = key_of(&jobs);
        if self.batches.iter().any(|(stored, _)| *stored == key) {
            return;
        }
        self.insert(key, Reads::start(readers, jobs));
    }

    fn insert(&mut self, key: Key, reads: Reads) {
        if self.batches.len() >= STORED_BATCHES {
            self.batches.pop_front();
        }
        self.batches.push_back((key, reads));
    }

    /// The stored batch with exactly these ranges, removed from the store.
    fn take(&mut self, key: &Key) -> Option<Reads> {
        let at = self.batches.iter().position(|(stored, _)| stored == key)?;
        self.batches.remove(at).map(|(_, reads)| reads)
    }

    /// The stored batch for `jobs` if one was prefetched, else a fresh submit.
    pub(in crate::runtime) fn start(
        &mut self,
        readers: &mut PayloadReaders,
        jobs: Vec<ReadJob>,
    ) -> Reads {
        match self.take(&key_of(&jobs)) {
            Some(reads) => reads,
            None => Reads::start(readers, jobs),
        }
    }

    #[cfg(test)]
    pub(in crate::runtime) fn put_for_test(&mut self, jobs: &[ReadJob], reads: Reads) {
        self.insert(key_of(jobs), reads);
    }

    #[cfg(test)]
    pub(in crate::runtime) fn take_for_test(&mut self, jobs: &[ReadJob]) -> Option<Reads> {
        self.take(&key_of(jobs))
    }

    #[cfg(test)]
    pub(in crate::runtime) fn len(&self) -> usize {
        self.batches.len()
    }
}
