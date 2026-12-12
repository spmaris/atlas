//! Persistent reader threads for checkpoint payload read-ahead.
//!
//! Two lanes (large and small reads) each start threads lazily on their first
//! batch; threads live as long as the runtime. A job is one positioned tensor read into an owned buffer; the
//! thread does nothing else. Each batch has its own reply channel,
//! so results never mix between batches.

use std::{
    panic::{AssertUnwindSafe, catch_unwind},
    sync::{
        Arc, Mutex,
        mpsc::{Receiver, Sender, channel},
    },
    thread::JoinHandle,
};

use atlas_checkpoint::{
    CheckpointError, CheckpointIndex, OwnedTensorPayload, PayloadBuffer, PayloadRangeRequest,
    PayloadReadTiming,
};

/// Reader threads for batches with any large read. Large reads are
/// bandwidth-bound (6 threads reach 5.4 GB/s against 2.9 GB/s for one) and
/// slow down with more than 8 in flight.
pub(super) const MAX_LARGE_READER_THREADS: usize = 8;

/// Reader threads for batches of only small reads. Small row reads are
/// latency-bound and need many more in flight.
pub(super) const MAX_SMALL_READER_THREADS: usize = 32;

/// A batch whose every read is at most this many bytes uses the small lane.
const SMALL_READ_BYTES: u64 = 64 * 1024;

/// Each payload carries the thread time its own read took; the consumer adds
/// it to the measurements of the group the payload belongs to.
pub(super) type PayloadRead = Result<(OwnedTensorPayload, PayloadReadTiming), CheckpointError>;

type Reply = Sender<(usize, PayloadRead)>;

pub(super) struct ReadJob {
    pub(super) name: String,
    /// Bytes of the whole checkpoint tensor.
    pub(super) tensor_byte_len: u64,
    pub(super) byte_offset: u64,
    /// Bytes of the member, which is also the buffer size wanted.
    pub(super) byte_len: u64,
    pub(super) shape: Vec<u64>,
    pub(super) buffer: Option<PayloadBuffer>,
}

struct QueuedJob {
    index: usize,
    job: ReadJob,
    reply: Reply,
}

/// One queue with its own lazily started threads and thread cap.
struct Lane {
    cap: usize,
    sender: Option<Sender<QueuedJob>>,
    receiver: Arc<Mutex<Receiver<QueuedJob>>>,
    workers: Vec<JoinHandle<()>>,
}

impl Lane {
    fn new(cap: usize) -> Self {
        let (sender, receiver) = channel();
        Self {
            cap,
            sender: Some(sender),
            receiver: Arc::new(Mutex::new(receiver)),
            workers: Vec::new(),
        }
    }

    /// Queues `jobs`; gives every job back if no thread could be started or
    /// the queue is closed.
    fn submit(
        &mut self,
        checkpoint: &Arc<CheckpointIndex>,
        jobs: Vec<ReadJob>,
    ) -> Result<Receiver<(usize, PayloadRead)>, Vec<ReadJob>> {
        let wanted = jobs.len().min(self.cap);
        while self.workers.len() < wanted {
            let checkpoint = Arc::clone(checkpoint);
            let receiver = Arc::clone(&self.receiver);
            let spawned = std::thread::Builder::new()
                .name("atlas-payload-read".to_owned())
                .spawn(move || reader_loop(&checkpoint, &receiver));
            match spawned {
                Ok(handle) => self.workers.push(handle),
                // Fewer readers is slower, never wrong.
                Err(_) => break,
            }
        }
        let sender = match (&self.sender, self.workers.is_empty()) {
            (Some(sender), false) => sender,
            _ => return Err(jobs),
        };
        let (reply, results) = channel();
        let mut returned = Vec::new();
        for (index, job) in jobs.into_iter().enumerate() {
            match sender.send(QueuedJob {
                index,
                job,
                reply: reply.clone(),
            }) {
                Ok(()) => {}
                Err(failed) => returned.push((failed.0.index, failed.0.job)),
            }
        }
        if returned.is_empty() {
            Ok(results)
        } else {
            // The queue closed part-way; already queued jobs still reply, but
            // the batch is abandoned as a whole, so wait them out first.
            drop(reply);
            while results.recv().is_ok() {}
            returned.sort_by_key(|(index, _)| *index);
            Err(returned.into_iter().map(|(_, job)| job).collect())
        }
    }

    /// Closes the queue; threads finish queued reads, then exit and are
    /// joined. A thread that panicked is ignored.
    fn close(&mut self) {
        self.sender = None;
        for handle in self.workers.drain(..) {
            match handle.join() {
                Ok(()) | Err(_) => {}
            }
        }
    }
}

/// True when every read in the batch is small enough for the small lane.
fn is_small_batch(jobs: &[ReadJob]) -> bool {
    jobs.iter().all(|job| job.byte_len <= SMALL_READ_BYTES)
}

pub(super) struct PayloadReaders {
    checkpoint: Arc<CheckpointIndex>,
    large: Lane,
    small: Lane,
}

impl PayloadReaders {
    pub(super) fn new(checkpoint: Arc<CheckpointIndex>) -> Self {
        Self {
            checkpoint,
            large: Lane::new(MAX_LARGE_READER_THREADS),
            small: Lane::new(MAX_SMALL_READER_THREADS),
        }
    }

    pub(super) fn thread_count(&self) -> usize {
        self.large.workers.len() + self.small.workers.len()
    }

    /// Queues `jobs` and returns the receiver of their results, or gives every
    /// job back if no thread could be started or the queue is closed. Results
    /// arrive tagged with the job's position in `jobs`. A batch goes to the
    /// small lane only if all its reads are small; it is never split.
    pub(super) fn submit(
        &mut self,
        jobs: Vec<ReadJob>,
    ) -> Result<Receiver<(usize, PayloadRead)>, Vec<ReadJob>> {
        let lane = if is_small_batch(&jobs) {
            &mut self.small
        } else {
            &mut self.large
        };
        lane.submit(&self.checkpoint, jobs)
    }
}

impl Drop for PayloadReaders {
    fn drop(&mut self) {
        self.large.close();
        self.small.close();
    }
}

fn reader_loop(checkpoint: &CheckpointIndex, receiver: &Mutex<Receiver<QueuedJob>>) {
    loop {
        let next = match receiver.lock() {
            Ok(guard) => guard.recv(),
            Err(poisoned) => poisoned.into_inner().recv(),
        };
        let QueuedJob { index, job, reply } = match next {
            Ok(value) => value,
            Err(_) => return,
        };
        let ReadJob {
            name,
            tensor_byte_len,
            byte_offset,
            byte_len,
            shape,
            buffer,
        } = job;
        // A panicking read must not kill the thread: queued jobs would then
        // have no reader and their batch would never complete.
        let read = match catch_unwind(AssertUnwindSafe(|| {
            let range = PayloadRangeRequest {
                offset: byte_offset,
                length: byte_len,
                shape: &shape,
            };
            checkpoint.read_tensor_payload_range_into(&name, tensor_byte_len, range, buffer)
        })) {
            Ok(value) => value,
            Err(_) => Err(CheckpointError::PayloadReaderPanicked { tensor: name }),
        };
        // A closed reply channel means the batch was abandoned; the result,
        // and any buffer in it, is dropped.
        match reply.send((index, read)) {
            Ok(()) | Err(_) => {}
        }
    }
}

#[cfg(test)]
mod tests;
