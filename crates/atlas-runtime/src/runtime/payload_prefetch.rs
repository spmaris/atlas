use std::{
    collections::{BTreeMap, VecDeque},
    sync::{
        Mutex,
        atomic::{AtomicUsize, Ordering},
    },
    time::Instant,
};

use atlas_checkpoint::{
    CheckpointError, CheckpointIndex, OwnedTensorPayload, PayloadBuffer, PayloadReadTiming,
};
use atlas_core::WeightGroupId;

use super::*;

const MAX_READER_THREADS: usize = 8;

/// Each payload carries the thread time its own read took; the consumer adds
/// it to the measurements of the group the payload belongs to.
type PayloadRead = Result<(OwnedTensorPayload, PayloadReadTiming), CheckpointError>;

/// Read-ahead results keyed by group, one slot per tensor in group order. A
/// `None` slot was not read ahead and is read serially by its consumer.
#[derive(Default)]
pub(super) struct PayloadPrefetch {
    groups: BTreeMap<WeightGroupId, VecDeque<Option<PayloadRead>>>,
    nanoseconds: u128,
}

impl PayloadPrefetch {
    pub(super) fn take_group(&mut self, group: WeightGroupId) -> VecDeque<Option<PayloadRead>> {
        self.groups.remove(&group).unwrap_or_default()
    }

    pub(super) fn take_nanoseconds(&mut self) -> u128 {
        std::mem::take(&mut self.nanoseconds)
    }
}

impl<B: DeviceMemoryBackend> Runtime<B> {
    pub(super) fn prefetch_group_payloads(&mut self, groups: &[WeightGroupId]) {
        self.payload_prefetch.groups.clear();
        let mut budget = self.host_admission_bound();
        let mut selected: Vec<WeightGroupId> = Vec::new();
        let mut tasks: Vec<(&str, u64)> = Vec::new();
        for group in groups {
            let Some(expected) = self.expected_groups.get(group) else {
                break;
            };
            if self.host_store.group(*group).is_some() || selected.contains(group) {
                continue;
            }
            budget = match budget.checked_sub(expected.byte_len) {
                Some(value) => value,
                None => break,
            };
            selected.push(*group);
            for tensor in &expected.tensors {
                tasks.push((tensor.logical_name.as_str(), tensor.byte_len));
            }
        }
        if tasks.len() < 2 {
            return;
        }
        let started = Instant::now();
        let buffers: Vec<Mutex<Option<PayloadBuffer>>> = tasks
            .iter()
            .map(|(_, byte_len)| Mutex::new(self.payload_pool.take(*byte_len)))
            .collect();
        let mut results = read_concurrently(&self.checkpoint, &tasks, &buffers).into_iter();
        for slot in buffers {
            if let Ok(Some(buffer)) = slot.into_inner() {
                self.payload_pool.give(buffer);
            }
        }
        let mut parked = BTreeMap::new();
        for group in selected {
            let count = self
                .expected_groups
                .get(&group)
                .map_or(0, |expected| expected.tensors.len());
            parked.insert(group, results.by_ref().take(count).collect());
        }
        self.payload_prefetch.groups = parked;
        self.payload_prefetch.nanoseconds = started.elapsed().as_nanos();
    }

    pub(super) fn clear_payload_prefetch(&mut self) {
        self.payload_prefetch.groups.clear();
        self.payload_prefetch.nanoseconds = 0;
    }
}

fn read_concurrently(
    checkpoint: &CheckpointIndex,
    tasks: &[(&str, u64)],
    buffers: &[Mutex<Option<PayloadBuffer>>],
) -> Vec<Option<PayloadRead>> {
    let next = AtomicUsize::new(0);
    let mut results: Vec<Option<PayloadRead>> = (0..tasks.len()).map(|_| None).collect();
    let mut panicked = false;
    std::thread::scope(|scope| {
        let mut handles = Vec::new();
        for _ in 0..tasks.len().min(MAX_READER_THREADS) {
            let spawned = std::thread::Builder::new()
                .name("atlas-payload-read".to_owned())
                .spawn_scoped(scope, || {
                    let mut done = Vec::new();
                    loop {
                        let index = next.fetch_add(1, Ordering::Relaxed);
                        let Some((name, byte_len)) = tasks.get(index) else {
                            return done;
                        };
                        let recycled = match buffers.get(index) {
                            Some(slot) => match slot.lock() {
                                Ok(mut guard) => guard.take(),
                                Err(_) => None,
                            },
                            None => None,
                        };
                        done.push((
                            index,
                            checkpoint.read_tensor_payload_exact_into(name, *byte_len, recycled),
                        ));
                    }
                });
            match spawned {
                Ok(handle) => handles.push(handle),
                Err(_) => break,
            }
        }
        for handle in handles {
            match handle.join() {
                Ok(done) => {
                    for (index, read) in done {
                        results[index] = Some(read);
                    }
                }
                Err(_) => panicked = true,
            }
        }
    });
    if panicked {
        for (slot, (name, _)) in results.iter_mut().zip(tasks) {
            if slot.is_none() {
                *slot = Some(Err(CheckpointError::PayloadReaderPanicked {
                    tensor: (*name).to_owned(),
                }));
            }
        }
    }
    results
}
