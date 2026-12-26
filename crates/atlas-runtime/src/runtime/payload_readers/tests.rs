use super::*;
use atlas_checkpoint::CheckpointSource;

const TENSOR: usize = 128 * 1024;

fn fixture() -> (tempfile::TempDir, Arc<CheckpointIndex>) {
    let directory = tempfile::tempdir().expect("temp dir");
    let header = format!(
        "{{\"t\":{{\"dtype\":\"U8\",\"shape\":[{TENSOR}],\"data_offsets\":[0,{TENSOR}]}}}}"
    );
    let mut file = (header.len() as u64).to_le_bytes().to_vec();
    file.extend_from_slice(header.as_bytes());
    file.extend_from_slice(&vec![7_u8; TENSOR]);
    let path = directory.path().join("m.safetensors");
    std::fs::write(&path, file).expect("write checkpoint");
    let index = CheckpointIndex::open(CheckpointSource::SingleFile(path)).expect("open");
    (directory, Arc::new(index))
}

fn job(byte_len: u64) -> ReadJob {
    ReadJob {
        name: "t".to_owned(),
        tensor_byte_len: TENSOR as u64,
        byte_offset: 0,
        byte_len,
        shape: vec![byte_len],
        buffer: None,
        companion: None,
    }
}

fn run(readers: &mut PayloadReaders, jobs: Vec<ReadJob>) {
    let count = jobs.len();
    let Ok(results) = readers.submit(jobs) else {
        panic!("batch was not queued");
    };
    assert_eq!(results.iter().count(), count);
}

#[test]
fn only_all_small_batches_use_the_small_lane() {
    assert!(is_small_batch(&[job(1), job(SMALL_READ_BYTES)]));
    assert!(!is_small_batch(&[job(1), job(SMALL_READ_BYTES + 1)]));

    let (_directory, index) = fixture();
    let jobs = |large: bool| {
        let mut jobs: Vec<ReadJob> = (0..40).map(|_| job(100)).collect();
        if large {
            jobs[17] = job(TENSOR as u64);
        }
        jobs
    };

    let mut readers = PayloadReaders::new(Arc::clone(&index));
    run(&mut readers, jobs(true));
    assert_eq!(readers.thread_count(), MAX_LARGE_READER_THREADS);

    let mut readers = PayloadReaders::new(index);
    run(&mut readers, jobs(false));
    assert_eq!(readers.thread_count(), MAX_SMALL_READER_THREADS);
    assert!(readers.thread_count() > MAX_LARGE_READER_THREADS);
}

/// Queues `batches` of 16 small reads while no thread can take one.
fn queue(readers: &mut PayloadReaders, batches: usize) -> Vec<Receiver<PayloadReply>> {
    let queues = [&readers.small.receiver, &readers.backlog.receiver].map(Arc::clone);
    let _held = queues.each_ref().map(|queue| queue.lock().expect("queue"));
    (0..batches)
        .map(|_| {
            let Ok(results) = readers.submit((0..16).map(|_| job(100)).collect()) else {
                panic!("batch was not queued");
            };
            results
        })
        .collect()
}

#[test]
fn only_batches_that_would_wait_long_use_the_backlog_lane() {
    let (_directory, index) = fixture();
    for (batches, threads) in [(1, 16), (2, 16), (3, 32), (4, 48), (5, 64), (40, 64)] {
        // New readers each time: an idle one holds its queue, which `queue` locks.
        let mut readers = PayloadReaders::new(Arc::clone(&index));
        for results in queue(&mut readers, batches) {
            assert_eq!(results.iter().count(), 16);
        }
        assert_eq!(readers.thread_count(), threads, "after {batches} batches");
        assert_eq!(readers.small.workers.len(), 16);
        // A reader counts its read as done before it replies.
        assert_eq!(readers.small.unread() + readers.backlog.unread(), 0);
    }
}

#[test]
fn waiting_reads_are_shared_out_by_threads() {
    let (_directory, index) = fixture();
    let mut readers = PayloadReaders::new(index);
    let queues = [&readers.small.receiver, &readers.backlog.receiver].map(Arc::clone);
    let held = queues.each_ref().map(|queue| queue.lock().expect("queue"));
    let waiting: Vec<_> = (0..64)
        .map(|_| readers.submit((0..16).map(|_| job(100)).collect()))
        .collect();
    let (small, backlog) = (readers.small.unread(), readers.backlog.unread());
    assert_eq!(small + backlog, 64 * 16);
    assert!((240..=288).contains(&small), "{small} in the small lane");
    drop(held);
    for results in waiting {
        assert_eq!(results.map_or(0, |results| results.iter().count()), 16);
    }
}

const EXPERTS: u64 = 3;
const CODES: u64 = 2048 * 16;
const SCALES: u64 = 2048;

/// Three MXFP4 matrices, each served as a codes and a scales tensor.
fn stacked_experts() -> (tempfile::TempDir, Arc<CheckpointIndex>) {
    use atlas_checkpoint::{Gguf, GgufLayout, GgufView};
    use atlas_testkit::gguf_writer::{GgufWriter, MXFP4, mxfp4_blocks};

    let stack = (0..EXPERTS as u8)
        .flat_map(|e| mxfp4_blocks(&[e + 1; CODES as usize], &[e + 100; SCALES as usize]))
        .collect();
    let directory = tempfile::tempdir().expect("temp dir");
    let path = directory.path().join("m.gguf");
    let file = GgufWriter::default().tensor("exps", MXFP4, &[EXPERTS, 1024, 64], stack);
    std::fs::write(&path, file.build()).expect("write checkpoint");
    let view = |name: String, layout| GgufView {
        name,
        source: "exps".to_owned(),
        layout,
    };
    let views: Vec<GgufView> = (0..EXPERTS)
        .flat_map(|index| {
            [
                view(format!("codes{index}"), GgufLayout::Mxfp4Codes { index }),
                view(format!("scales{index}"), GgufLayout::Mxfp4Scales { index }),
            ]
        })
        .collect();
    let gguf = Gguf::open(&path).expect("header");
    let index = CheckpointIndex::from_gguf(gguf, &views).expect("index");
    (directory, Arc::new(index))
}

fn pair(codes: u64, scales: u64) -> ReadJob {
    ReadJob {
        name: format!("codes{codes}"),
        tensor_byte_len: CODES,
        byte_offset: 0,
        byte_len: CODES,
        shape: vec![1024, 32],
        buffer: None,
        companion: Some(Companion {
            name: format!("scales{scales}"),
            byte_len: SCALES,
            buffer: None,
        }),
    }
}

fn replies(index: Arc<CheckpointIndex>, jobs: Vec<ReadJob>) -> Vec<PayloadReply> {
    let mut readers = PayloadReaders::new(index);
    let Ok(results) = readers.submit(jobs) else {
        panic!("batch was not queued");
    };
    let mut replies: Vec<PayloadReply> = results.iter().collect();
    replies.sort_by_key(|(index, _)| *index);
    replies
}

/// Only the number of threads is of interest: the file has no such tensor, so
/// every job replies with an error.
#[test]
fn a_checkpoint_with_blocks_to_take_apart_gets_fewer_large_readers() {
    let (_directory, index) = stacked_experts();
    let mut readers = PayloadReaders::new(index);
    run(&mut readers, (0..40).map(|_| job(TENSOR as u64)).collect());
    assert_eq!(readers.thread_count(), REARRANGING_READER_THREADS);
}

#[test]
fn one_job_replies_with_codes_and_scales_in_order() {
    let (_directory, index) = stacked_experts();
    let replies = replies(index, vec![pair(0, 0), pair(1, 1), pair(2, 2)]);
    assert_eq!(replies.len(), 6);
    for (position, (index, read)) in replies.into_iter().enumerate() {
        assert_eq!(index, position);
        let Some(Ok((payload, _))) = read else {
            panic!("payload {position} was not read");
        };
        let expert = position as u8 / 2;
        let (byte, length) = match position % 2 {
            0 => (expert + 1, CODES),
            _ => (expert + 100, SCALES),
        };
        assert_eq!(payload.byte_len(), length);
        assert!(payload.bytes().iter().all(|value| *value == byte));
    }
}

#[test]
fn a_failed_pair_replies_for_both_and_leaves_the_others() {
    let (_directory, index) = stacked_experts();
    let replies = replies(index, vec![pair(0, 1), pair(2, 2)]);
    let kinds: Vec<Option<bool>> = replies
        .iter()
        .map(|(_, read)| read.as_ref().map(Result::is_ok))
        .collect();
    assert_eq!(kinds, [Some(false), None, Some(true), Some(true)]);
}
