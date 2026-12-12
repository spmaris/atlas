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
