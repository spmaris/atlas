//! Reads through an index built from a GGUF file.

use atlas_checkpoint::{
    CheckpointError, CheckpointIndex, Gguf, GgufError, GgufLayout, GgufView, PayloadRangeRequest,
    SharedPairRequest,
};
use atlas_core::StoredDType;
use atlas_testkit::{
    gguf_writer::{BF16, GgufWriter, I32, MXFP4, Q8_0, dequantize_q8_0, mxfp4_blocks},
    ok,
};

fn pattern(length: usize, seed: usize) -> Vec<u8> {
    (0..length)
        .map(|i| ((i * 131 + seed) % 253) as u8)
        .collect()
}

const EXPERTS: usize = 3;
const ROWS: usize = 64;
const COLUMNS: usize = 256;
const CODES: usize = ROWS * COLUMNS / 2;
const SCALES: usize = ROWS * COLUMNS / 32;

fn view(name: &str, source: &str, layout: GgufLayout) -> GgufView {
    GgufView {
        name: name.to_owned(),
        source: source.to_owned(),
        layout,
    }
}

fn open(views: &[GgufView]) -> (tempfile::TempDir, Result<CheckpointIndex, CheckpointError>) {
    let stack: Vec<u8> = (0..EXPERTS)
        .flat_map(|e| mxfp4_blocks(&pattern(CODES, e), &pattern(SCALES, 90 + e)))
        .collect();
    let bytes = GgufWriter::default()
        .tensor("plain", BF16, &[4, 5], pattern(40, 7))
        .tensor("q8", Q8_0, &[3, 64], (0..204).collect())
        .tensor(
            "exps",
            MXFP4,
            &[EXPERTS as u64, ROWS as u64, COLUMNS as u64],
            stack,
        )
        .tensor(
            "ids",
            I32,
            &[2, 1],
            [5_i32, -6].iter().flat_map(|v| v.to_le_bytes()).collect(),
        )
        .build();
    let directory = ok(tempfile::tempdir());
    let path = directory.path().join("model.gguf");
    ok(std::fs::write(&path, bytes));
    let index = CheckpointIndex::from_gguf(ok(Gguf::open(&path)), views);
    (directory, index)
}

fn all_views() -> Vec<GgufView> {
    let mut views = vec![
        view("atlas.plain", "plain", GgufLayout::Whole),
        view("atlas.q8", "q8", GgufLayout::Whole),
        view("atlas.q8.values", "q8", GgufLayout::WholeInF32),
        view("atlas.plain.f32", "plain", GgufLayout::WholeInF32),
        view("atlas.ids", "ids", GgufLayout::WidenedToI64),
    ];
    for index in 0..EXPERTS as u64 {
        views.push(view(
            &format!("e{index}.weight"),
            "exps",
            GgufLayout::Mxfp4Codes { index },
        ));
        views.push(view(
            &format!("e{index}.scale"),
            "exps",
            GgufLayout::Mxfp4Scales { index },
        ));
    }
    views
}

#[test]
fn views_have_atlas_names_types_and_bytes() {
    let (_directory, index) = open(&all_views());
    let index = ok(index);
    let check = |name: &str, dtype, shape: &[u64], bytes: &[u8]| {
        let tensor = match index.tensor_by_name(name) {
            Some(value) => value,
            None => panic!("{name} is not indexed"),
        };
        assert_eq!((tensor.dtype(), tensor.shape()), (dtype, shape), "{name}");
        let payload = ok(index.read_tensor_payload_exact(name, bytes.len() as u64));
        assert_eq!(payload.bytes(), bytes, "{name}");
        assert_eq!(payload.byte_len(), bytes.len() as u64);
        assert_eq!((payload.stored_dtype(), payload.shape()), (dtype, shape));
        match index.read_tensor_payload_exact(name, bytes.len() as u64 + 1) {
            Err(CheckpointError::PayloadLengthMismatch { indexed, .. }) => {
                assert_eq!(indexed, bytes.len() as u64);
            }
            other => panic!("{:?}", other.err()),
        }
    };
    check("atlas.plain", StoredDType::Bf16, &[4, 5], &pattern(40, 7));
    let ids: Vec<u8> = [5_i64, -6].iter().flat_map(|v| v.to_le_bytes()).collect();
    check("atlas.ids", StoredDType::I64, &[2, 1], &ids);
    for e in 0..EXPERTS {
        check(
            &format!("e{e}.weight"),
            StoredDType::I8,
            &[ROWS as u64, COLUMNS as u64 / 2],
            &pattern(CODES, e),
        );
        check(
            &format!("e{e}.scale"),
            StoredDType::F8E8M0,
            &[ROWS as u64, COLUMNS as u64 / 32],
            &pattern(SCALES, 90 + e),
        );
    }
    let values: Vec<u8> = dequantize_q8_0(&(0..204).collect::<Vec<u8>>())
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect();
    check("atlas.q8.values", StoredDType::F32, &[3, 64], &values);
    // Whole blocks of 32 values can be read on their own.
    assert_eq!(
        ok(index.read_tensor_range_exact("atlas.q8.values", 768, 128, 256)),
        values[128..384]
    );
    match index.read_tensor_range_exact("atlas.q8.values", 768, 64, 128) {
        Err(CheckpointError::PayloadRangeSplitsBlock { .. }) => {}
        other => panic!("{:?}", other.err()),
    }
    check(
        "atlas.plain.f32",
        StoredDType::Bf16,
        &[4, 5],
        &pattern(40, 7),
    );
    let first_row: Vec<u8> = (2..34).chain(36..68).chain([0, 1, 34, 35]).collect();
    let q8 = ok(index.read_tensor_payload_exact("atlas.q8", 204));
    assert_eq!(
        (q8.stored_dtype(), q8.shape()),
        (StoredDType::Q8Block32, &[3, 64][..])
    );
    assert_eq!(q8.bytes()[..68], first_row);
    // One row by both range reads.
    let row: Vec<u8> = first_row.iter().map(|byte| byte + 68).collect();
    assert_eq!(
        ok(index.read_tensor_range_exact("atlas.q8", 204, 68, 68)),
        row
    );
    let request = PayloadRangeRequest {
        offset: 68,
        length: 68,
        shape: &[1, 64],
    };
    let (payload, _) = ok(index.read_tensor_payload_range_into("atlas.q8", 204, request, None));
    assert_eq!((payload.bytes(), payload.shape()), (&row[..], &[1, 64][..]));
}

#[test]
fn ranges_that_split_a_block_or_leave_the_tensor_are_refused() {
    let (_directory, index) = open(&all_views());
    let index = ok(index);
    match index.read_tensor_range_exact("atlas.q8", 204, 34, 68) {
        Err(CheckpointError::PayloadRangeSplitsBlock { .. }) => {}
        other => panic!("{:?}", other.err()),
    }
    for (offset, length) in [(204, 68), (u64::MAX - 67, 68)] {
        match index.read_tensor_range_exact("atlas.q8", 204, offset, length) {
            Err(CheckpointError::PayloadRangeOutOfBounds { .. }) => {}
            other => panic!("{:?}", other.err()),
        }
    }
}

#[test]
fn a_pair_read_equals_the_two_reads_and_reuses_its_buffers() {
    let (_directory, index) = open(&all_views());
    let index = ok(index);
    assert!(index.shares_stored_range("e1.weight", "e1.scale"));
    assert!(!index.shares_stored_range("e1.weight", "e2.scale"));
    assert!(!index.shares_stored_range("e1.scale", "e1.weight"));
    assert!(!index.shares_stored_range("atlas.plain", "atlas.plain"));
    let mut scratch = None;
    let mut buffers = [None, None];
    for e in [1, 0, 2] {
        let (codes_name, scales_name) = (format!("e{e}.weight"), format!("e{e}.scale"));
        let request = SharedPairRequest {
            codes: &codes_name,
            codes_byte_len: CODES as u64,
            scales: &scales_name,
            scales_byte_len: SCALES as u64,
        };
        let [(codes, _), (scales, _)] =
            ok(index.read_shared_pair_into(request, buffers, &mut scratch));
        assert_eq!(codes.bytes(), pattern(CODES, e));
        assert_eq!(scales.bytes(), pattern(SCALES, 90 + e));
        assert!(scratch.is_some());
        buffers = [Some(codes.into_buffer()), Some(scales.into_buffer())];
    }
    let mixed = SharedPairRequest {
        codes: "e0.weight",
        codes_byte_len: CODES as u64,
        scales: "e1.scale",
        scales_byte_len: SCALES as u64,
    };
    match index.read_shared_pair_into(mixed, [None, None], &mut scratch) {
        Err(CheckpointError::NotASharedPair { .. }) => {}
        other => panic!("{:?}", other.err()),
    }
}

#[test]
fn views_that_do_not_fit_their_tensor_are_refused() {
    for (source, layout) in [
        ("plain", GgufLayout::WidenedToI64),
        ("plain", GgufLayout::Mxfp4Codes { index: 0 }),
        ("exps", GgufLayout::Whole),
        (
            "exps",
            GgufLayout::Mxfp4Scales {
                index: EXPERTS as u64,
            },
        ),
    ] {
        let (_directory, index) = open(&[view("t", source, layout)]);
        match index {
            Err(CheckpointError::Gguf(GgufError::ViewMismatch { .. })) => {}
            other => panic!("{source} {layout:?}: {:?}", other.map(|_| ())),
        }
    }
    match open(&[view("t", "absent", GgufLayout::Whole)]).1 {
        Err(CheckpointError::Gguf(GgufError::UnknownTensor { .. })) => {}
        other => panic!("{:?}", other.map(|_| ())),
    }
    let twice = [
        view("t", "plain", GgufLayout::Whole),
        view("t", "ids", GgufLayout::Whole),
    ];
    match open(&twice).1 {
        Err(CheckpointError::DuplicateTensor { .. }) => {}
        other => panic!("{:?}", other.map(|_| ())),
    }
}
