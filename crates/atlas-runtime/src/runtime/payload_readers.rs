//! Persistent reader threads for checkpoint payload read-ahead.
//!
//! Three lanes (large reads, small reads, and small reads that would wait long)
//! each start threads lazily; threads live as long as the runtime. A job is one
//! positioned tensor read into an owned buffer; the thread does nothing else.
//! Each batch has its own reply channel, so results never mix between batches.

use std::{
    panic::{AssertUnwindSafe, catch_unwind},
    sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
        mpsc::{Receiver, Sender, channel},
    },
    thread::JoinHandle,
};

use super::cache_domain::CacheDomain;
use atlas_checkpoint::{
    CheckpointError, CheckpointIndex, OwnedTensorPayload, PayloadBuffer, PayloadRangeRequest,
    PayloadReadTiming, SharedPairRequest,
};

/// Reader threads for batches with any large read. Large reads are
/// bandwidth-bound (6 threads reach 5.4 GB/s against 2.9 GB/s for one) and
/// slow down with more than 8 in flight.
pub(super) const MAX_LARGE_READER_THREADS: usize = 8;

/// Reader threads for batches with any large read when the checkpoint stores
/// its experts in blocks that each read takes apart (4-bit GGUF files).
/// Measured with DeepSeek V4.1 on one PCIe 4.0 drive and a host store of
/// 48 GiB: 4 threads give the first token about 10 % earlier than 8 and decode
/// about 8 % faster; 3 are level with 4. Other drives may want another count,
/// and DeepSeek V4 from GGUF was not measured.
pub(super) const REARRANGING_READER_THREADS: usize = 4;

/// Reader threads for batches of only small reads. Small row reads are
/// latency-bound and need many more in flight.
pub(super) const MAX_SMALL_READER_THREADS: usize = 32;

/// Further threads for small reads, used only while several batches wait, as in
/// a prompt chunk, which submits 16 reads per token: 4 KiB reads take 4.9 us each
/// with 16 threads, 2.7 with 32, 1.8 with 64 and no less with more.
pub(super) const MAX_BACKLOG_READER_THREADS: usize = 48;

/// Batches' worth of reads the small lane holds before the backlog lane helps.
const SMALL_LANE_ROUNDS: usize = 2;

/// A batch whose every read is at most this many bytes uses the small lane.
const SMALL_READ_BYTES: u64 = 64 * 1024;

/// Each payload carries the thread time its own read took; the consumer adds
/// it to the measurements of the group the payload belongs to.
pub(super) type PayloadRead = Result<(OwnedTensorPayload, PayloadReadTiming), CheckpointError>;

/// Position and result of one payload. `None` means that the read it was part
/// of failed; the error came with the payload before it.
pub(super) type PayloadReply = (usize, Option<PayloadRead>);

type Reply = Sender<PayloadReply>;

pub(super) struct ReadJob {
    pub(super) name: String,
    /// Bytes of the whole checkpoint tensor.
    pub(super) tensor_byte_len: u64,
    pub(super) byte_offset: u64,
    /// Bytes of the member, which is also the buffer size wanted.
    pub(super) byte_len: u64,
    pub(super) shape: Vec<u64>,
    pub(super) buffer: Option<PayloadBuffer>,
    /// A second tensor that the same checkpoint range holds. Its payload has
    /// the position after this job's own.
    pub(super) companion: Option<Companion>,
}

/// The scales that lie between the codes a [`ReadJob`] reads.
pub(super) struct Companion {
    pub(super) name: String,
    pub(super) byte_len: u64,
    pub(super) buffer: Option<PayloadBuffer>,
}

impl ReadJob {
    /// Payloads this job replies with.
    pub(super) fn payload_count(&self) -> usize {
        1 + usize::from(self.companion.is_some())
    }
}

struct QueuedJob {
    index: usize,
    job: ReadJob,
    reply: Reply,
}

/// One queue with its own lazily started threads and thread cap.
struct Lane {
    cap: usize,
    /// Whether threads stay on the CPUs next to the thread they are started for.
    near: bool,
    /// Jobs queued or being read.
    unread: Arc<AtomicUsize>,
    sender: Option<Sender<QueuedJob>>,
    receiver: Arc<Mutex<Receiver<QueuedJob>>>,
    workers: Vec<JoinHandle<()>>,
}

impl Lane {
    fn new(cap: usize, near: bool) -> Self {
        let (sender, receiver) = channel();
        Self {
            cap,
            near,
            unread: Arc::new(AtomicUsize::new(0)),
            sender: Some(sender),
            receiver: Arc::new(Mutex::new(receiver)),
            workers: Vec::new(),
        }
    }

    fn unread(&self) -> usize {
        self.unread.load(Ordering::Relaxed)
    }

    /// Queues `jobs`; gives every job back if no thread could be started or
    /// the queue is closed. Starts threads for them and `waiting` more, up to the cap.
    fn submit(
        &mut self,
        checkpoint: &Arc<CheckpointIndex>,
        jobs: Vec<ReadJob>,
        waiting: usize,
    ) -> Result<Receiver<PayloadReply>, Vec<ReadJob>> {
        let wanted = jobs.len().saturating_add(waiting).min(self.cap);
        let domain = match self.near && self.workers.len() < wanted {
            true => CacheDomain::of_this_thread(),
            false => None,
        };
        while self.workers.len() < wanted {
            let checkpoint = Arc::clone(checkpoint);
            let receiver = Arc::clone(&self.receiver);
            let unread = Arc::clone(&self.unread);
            let spawned = std::thread::Builder::new()
                .name("atlas-payload-read".to_owned())
                .spawn(move || {
                    if let Some(domain) = domain {
                        domain.keep_this_thread();
                    }
                    reader_loop(&checkpoint, &receiver, &unread);
                });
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
        let mut next_index = 0_usize;
        for job in jobs {
            let index = next_index;
            next_index += job.payload_count();
            self.unread.fetch_add(1, Ordering::Relaxed);
            match sender.send(QueuedJob {
                index,
                job,
                reply: reply.clone(),
            }) {
                Ok(()) => {}
                Err(failed) => {
                    self.unread.fetch_sub(1, Ordering::Relaxed);
                    returned.push((failed.0.index, failed.0.job));
                }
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
    backlog: Lane,
}

impl PayloadReaders {
    pub(super) fn new(checkpoint: Arc<CheckpointIndex>) -> Self {
        let large = match checkpoint.rearranges_blocks() {
            true => REARRANGING_READER_THREADS,
            false => MAX_LARGE_READER_THREADS,
        };
        Self {
            checkpoint,
            large: Lane::new(large, false),
            small: Lane::new(MAX_SMALL_READER_THREADS, true),
            backlog: Lane::new(MAX_BACKLOG_READER_THREADS, true),
        }
    }

    pub(super) fn thread_count(&self) -> usize {
        self.large.workers.len() + self.small.workers.len() + self.backlog.workers.len()
    }

    /// Queues `jobs` and returns the receiver of their results, or gives every
    /// job back if no thread could be started or the queue is closed. Results
    /// arrive tagged with the payload's position, counting a companion after the
    /// payload of its job. A batch goes to the
    /// small or the backlog lane only if all its reads are small; it is never split.
    pub(super) fn submit(
        &mut self,
        jobs: Vec<ReadJob>,
    ) -> Result<Receiver<PayloadReply>, Vec<ReadJob>> {
        if !is_small_batch(&jobs) {
            return self.large.submit(&self.checkpoint, jobs, 0);
        }
        if !self.small_lane_is_behind() {
            return self.small.submit(&self.checkpoint, jobs, 0);
        }
        let waiting = self.backlog.unread();
        match self.backlog.submit(&self.checkpoint, jobs, waiting) {
            Ok(results) => Ok(results),
            // No thread for the backlog: the small lane has some.
            Err(jobs) => self.small.submit(&self.checkpoint, jobs, 0),
        }
    }

    /// Whether the small lane has several rounds of reads waiting, and more per
    /// thread than the backlog lane.
    fn small_lane_is_behind(&self) -> bool {
        let (unread, threads) = (self.small.unread(), self.small.workers.len());
        unread >= threads.max(1) * SMALL_LANE_ROUNDS
            && unread * self.backlog.cap >= self.backlog.unread() * threads
    }
}

impl Drop for PayloadReaders {
    fn drop(&mut self) {
        self.large.close();
        self.small.close();
        self.backlog.close();
    }
}

fn reader_loop(
    checkpoint: &CheckpointIndex,
    receiver: &Mutex<Receiver<QueuedJob>>,
    unread: &AtomicUsize,
) {
    // Stored bytes of shared ranges, kept so that each read does not map fresh
    // memory; as large as the largest such range.
    let mut scratch = None;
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
            companion,
        } = job;
        if let Some(companion) = companion {
            let request = SharedPairRequest {
                codes: &name,
                codes_byte_len: tensor_byte_len,
                scales: &companion.name,
                scales_byte_len: companion.byte_len,
            };
            let buffers = [buffer, companion.buffer];
            let (codes, scales) = match catch_unwind(AssertUnwindSafe(|| {
                checkpoint.read_shared_pair_into(request, buffers, &mut scratch)
            })) {
                Ok(Ok([codes, scales])) => (Ok(codes), Some(Ok(scales))),
                // The group fails on the codes, so the scales have no result.
                Ok(Err(error)) => (Err(error), None),
                Err(_) => (
                    Err(CheckpointError::PayloadReaderPanicked { tensor: name }),
                    None,
                ),
            };
            unread.fetch_sub(1, Ordering::Relaxed);
            for (index, read) in [(index, Some(codes)), (index + 1, scales)] {
                match reply.send((index, read)) {
                    Ok(()) | Err(_) => {}
                }
            }
            continue;
        }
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
        unread.fetch_sub(1, Ordering::Relaxed);
        // A closed reply channel means the batch was abandoned; the result,
        // and any buffer in it, is dropped.
        match reply.send((index, Some(read))) {
            Ok(()) | Err(_) => {}
        }
    }
}

#[cfg(test)]
mod tests;
