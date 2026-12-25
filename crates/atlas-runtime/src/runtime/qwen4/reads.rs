use std::sync::mpsc::Receiver;

use atlas_checkpoint::CheckpointError;

use crate::RuntimeError;
use crate::runtime::payload_readers::{PayloadReaders, PayloadReply, ReadJob};

/// A batch of positioned reads either queued on the reader pool or kept to run on the calling thread.
pub(in crate::runtime) enum Reads {
    Queued(Receiver<PayloadReply>),
    Serial(Vec<ReadJob>),
    /// Bytes already in hand, with nothing left to read.
    Ready(Vec<Vec<u8>>),
}

impl Reads {
    pub(in crate::runtime) fn start(readers: &mut PayloadReaders, jobs: Vec<ReadJob>) -> Self {
        match readers.submit(jobs) {
            Ok(receiver) => Self::Queued(receiver),
            Err(jobs) => Self::Serial(jobs),
        }
    }

    /// The bytes of every job, in job order; `count` is the number of jobs
    /// and `failed` turns a failed read's job index and error into the result.
    pub(in crate::runtime) fn wait(
        self,
        checkpoint: &atlas_checkpoint::CheckpointIndex,
        count: usize,
        failed: impl Fn(usize, CheckpointError) -> RuntimeError,
    ) -> Result<Vec<Vec<u8>>, RuntimeError> {
        let mut rows: Vec<Vec<u8>> = vec![Vec::new(); count];
        match self {
            Self::Ready(ready) => {
                if ready.len() != count {
                    return Err(RuntimeError::ForwardContract);
                }
                return Ok(ready);
            }
            Self::Queued(receiver) => {
                let mut seen = vec![false; count];
                for _ in 0..count {
                    let Ok((index, read)) = receiver.recv() else {
                        return Err(RuntimeError::ForwardContract);
                    };
                    let (Some(slot), Some(done)) = (rows.get_mut(index), seen.get_mut(index))
                    else {
                        return Err(RuntimeError::ForwardContract);
                    };
                    match read {
                        Some(Ok((payload, _))) => *slot = payload.bytes().to_vec(),
                        Some(Err(source)) => return Err(failed(index, source)),
                        // Row reads have no companions.
                        None => return Err(RuntimeError::ForwardContract),
                    }
                    *done = true;
                }
                if seen.contains(&false) {
                    return Err(RuntimeError::ForwardContract);
                }
            }
            Self::Serial(jobs) => {
                for (index, job) in jobs.iter().enumerate() {
                    let read = checkpoint.read_tensor_range_exact(
                        &job.name,
                        job.tensor_byte_len,
                        job.byte_offset,
                        job.byte_len,
                    );
                    match (rows.get_mut(index), read) {
                        (Some(slot), Ok(bytes)) => *slot = bytes,
                        (_, Err(source)) => return Err(failed(index, source)),
                        (None, Ok(_)) => return Err(RuntimeError::ForwardContract),
                    }
                }
            }
        }
        Ok(rows)
    }
}
