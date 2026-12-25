//! GGUF header, directory and split sets: round trips and every refusal.

use std::{fs, path::PathBuf};

use atlas_checkpoint::{CheckpointError, GgmlType, Gguf, GgufError, GgufValue};
use atlas_testkit::{
    gguf_writer::{BF16, F32, GgufWriter, I32, MXFP4, MetaValue, Q8_0},
    ok,
};

struct Fixture {
    directory: tempfile::TempDir,
}

impl Fixture {
    fn new() -> Self {
        Self {
            directory: ok(tempfile::tempdir()),
        }
    }

    fn write(&self, name: &str, bytes: &[u8]) -> PathBuf {
        let path = self.directory.path().join(name);
        ok(fs::write(&path, bytes));
        path
    }
}

#[track_caller]
fn refusal(bytes: &[u8]) -> CheckpointError {
    let fixture = Fixture::new();
    match Gguf::open(&fixture.write("model.gguf", bytes)) {
        Ok(_) => panic!("the file was accepted"),
        Err(error) => error,
    }
}

macro_rules! assert_refused {
    ($bytes:expr, $pattern:pat $(if $guard:expr)?) => {
        match refusal(&$bytes) {
            CheckpointError::Gguf($pattern) $(if $guard)? => {}
            other => panic!("refused for another reason: {other:?}"),
        }
    };
}

fn small() -> GgufWriter {
    GgufWriter::default()
        .with("general.architecture", MetaValue::text("deepseek4"))
        .tensor("a.weight", F32, &[2, 3], (0..24).collect())
        .tensor("b.weight", BF16, &[5], (0..10).collect())
}

#[test]
fn a_file_round_trips_with_every_value_type() {
    let writer = small()
        .with("u8", MetaValue::U8(200))
        .with("i8", MetaValue::I8(-3))
        .with("u16", MetaValue::U16(60000))
        .with("i16", MetaValue::I16(-300))
        .with("u32", MetaValue::U32(u32::MAX))
        .with("i32", MetaValue::I32(43))
        .with("f32", MetaValue::F32(1.5))
        .with("bool", MetaValue::Bool(true))
        .with("u64", MetaValue::U64(u64::MAX))
        .with("i64", MetaValue::I64(i64::MIN))
        .with("f64", MetaValue::F64(-0.25))
        .with("empty", MetaValue::Array(4, vec![]))
        .with(
            "words",
            MetaValue::Array(8, vec![MetaValue::text("α"), MetaValue::text("")]),
        );
    let fixture = Fixture::new();
    for version in [2, 3] {
        let bytes = GgufWriter {
            version,
            ..writer.clone()
        }
        .build();
        let path = fixture.write("model.gguf", &bytes);
        let gguf = ok(Gguf::open(&path));
        let metadata = gguf.metadata();
        assert_eq!(metadata.architecture(), Some("deepseek4"));
        assert_eq!(metadata.keys().len(), 14);
        for (key, value) in [
            ("u8", GgufValue::Unsigned(200)),
            ("i8", GgufValue::Signed(-3)),
            ("u16", GgufValue::Unsigned(60000)),
            ("i16", GgufValue::Signed(-300)),
            ("u32", GgufValue::Unsigned(u64::from(u32::MAX))),
            ("i32", GgufValue::Signed(43)),
            ("f32", GgufValue::F32(1.5)),
            ("bool", GgufValue::Bool(true)),
            ("u64", GgufValue::Unsigned(u64::MAX)),
            ("i64", GgufValue::Signed(i64::MIN)),
            ("f64", GgufValue::F64(-0.25)),
            ("empty", GgufValue::Array(vec![])),
            (
                "words",
                GgufValue::Array(vec![
                    GgufValue::Text("α".to_owned()),
                    GgufValue::Text(String::new()),
                ]),
            ),
        ] {
            assert_eq!(metadata.get(key), Some(&value), "{key}");
        }
        assert_eq!(metadata.get("i32").and_then(GgufValue::as_u64), Some(43));
        assert_eq!(metadata.get("i8").and_then(GgufValue::as_u64), None);

        let tensors: Vec<_> = gguf.tensors().collect();
        assert_eq!(tensors.len(), 2);
        let a = tensors[0].1;
        assert_eq!((tensors[0].0, a.ggml_type()), ("a.weight", GgmlType::F32));
        assert_eq!(a.shape(), [2, 3]);
        let range = a.absolute_range().clone();
        assert!(range.start.is_multiple_of(32));
        assert_eq!(
            bytes[range.start as usize..range.end as usize],
            (0..24).collect::<Vec<u8>>()
        );
        let b = tensors[1].1.absolute_range();
        assert_eq!((b.start, b.end), (range.start + 32, range.start + 42));
    }
}

#[test]
fn block_types_take_their_block_bytes_and_alignment_moves_the_data() {
    let bytes = GgufWriter::default()
        .with_alignment(4096)
        .tensor("q", Q8_0, &[3, 64], vec![1; 3 * 2 * 34])
        .tensor("m", MXFP4, &[2, 4, 32], vec![2; 8 * 17])
        .tensor("i", I32, &[1], vec![3; 4])
        .build();
    let fixture = Fixture::new();
    let gguf = ok(Gguf::open(&fixture.write("model.gguf", &bytes)));
    for (name, length) in [("q", 204), ("m", 136), ("i", 4)] {
        let range = match gguf.tensor(name) {
            Some(tensor) => tensor.absolute_range(),
            None => panic!("{name} is missing"),
        };
        assert!(range.start.is_multiple_of(4096));
        assert_eq!(range.end - range.start, length);
    }
}

/// Cutting the file anywhere gives a typed refusal, never a panic or a short
/// directory.
#[test]
fn every_truncation_is_refused() {
    let bytes = small()
        .with(
            "list",
            MetaValue::Array(8, vec![MetaValue::text("one"), MetaValue::text("two")]),
        )
        .build();
    for length in 0..bytes.len() {
        match refusal(&bytes[..length]) {
            CheckpointError::Gguf(
                GgufError::Truncated { .. } | GgufError::LengthOutOfBounds { .. },
            )
            | CheckpointError::TensorRangePastEnd { .. } => {}
            other => panic!("cut at {length}: {other:?}"),
        }
    }
}

/// Any single corrupted header byte is either refused or still describes
/// tensors inside the file.
#[test]
fn corrupted_header_bytes_never_escape_the_file() {
    let bytes = small().build();
    let fixture = Fixture::new();
    for position in 0..bytes.len() - 42 {
        for value in [0, 1, 9, 0x7f, 0xff] {
            let mut changed = bytes.clone();
            changed[position] = value;
            if let Ok(gguf) = Gguf::open(&fixture.write("model.gguf", &changed)) {
                for (_, tensor) in gguf.tensors() {
                    let range = tensor.absolute_range();
                    assert!(range.start < range.end && range.end <= bytes.len() as u64);
                }
            }
        }
    }
}

#[test]
fn foreign_files_and_versions_are_refused() {
    assert_refused!(*b"GGML0000000000000000000000", GgufError::Magic { .. });
    let with_version = |version| GgufWriter { version, ..small() }.build();
    assert_refused!(with_version(1), GgufError::Version { version: 1, .. });
    assert_refused!(with_version(4), GgufError::Version { version: 4, .. });
    assert_refused!(with_version(3 << 24), GgufError::BigEndian { .. });
}

#[test]
fn lengths_beyond_the_file_are_refused_before_they_are_used() {
    // Tensor count, metadata count, first key length.
    for (offset, name) in [
        (8, "tensor count"),
        (16, "metadata count"),
        (24, "a metadata key"),
    ] {
        for declared in [u64::MAX, 1 << 40, 100_000] {
            let mut bytes = small().build();
            bytes[offset..offset + 8].copy_from_slice(&declared.to_le_bytes());
            assert_refused!(
                bytes,
                GgufError::LengthOutOfBounds { what, declared: found, .. }
                    if what == name && found == declared
            );
        }
    }
    let mut bytes = GgufWriter::default()
        .with("k", MetaValue::Array(10, vec![]))
        .build();
    let length_at = bytes.len() - 8;
    bytes[length_at..].copy_from_slice(&(1_u64 << 61).to_le_bytes());
    assert_refused!(bytes, GgufError::LengthOutOfBounds { .. });
}

#[test]
fn malformed_metadata_is_refused() {
    let with = |key: &str, value| GgufWriter::default().with(key, value).build();
    assert_refused!(
        with("k", MetaValue::Array(9, vec![])),
        GgufError::NestedArray { .. }
    );
    assert_refused!(
        with("k", MetaValue::Array(13, vec![])),
        GgufError::ValueType { value_type: 13, .. }
    );
    assert_refused!(with("", MetaValue::U8(1)), GgufError::InvalidText { .. });
    assert_refused!(with("a\0", MetaValue::U8(1)), GgufError::InvalidText { .. });

    let mut bytes = with("flag", MetaValue::Bool(true));
    let last = bytes.len() - 1;
    bytes[last] = 2;
    assert_refused!(bytes, GgufError::InvalidBool { value: 2, .. });

    let mut bytes = with("word", MetaValue::text("x"));
    let last = bytes.len() - 1;
    bytes[last] = 0xff;
    assert_refused!(bytes, GgufError::InvalidText { .. });

    let twice = GgufWriter::default()
        .with("k", MetaValue::U8(1))
        .with("k", MetaValue::U8(1));
    assert_refused!(twice.build(), GgufError::DuplicateKey { .. });

    for value in [
        MetaValue::U32(0),
        MetaValue::U32(4),
        MetaValue::U32(48),
        MetaValue::text("32"),
    ] {
        assert_refused!(
            with("general.alignment", value),
            GgufError::Alignment { .. }
        );
    }
}

#[test]
fn malformed_tensor_entries_are_refused() {
    let one = |type_id, shape: &[u64], bytes| {
        GgufWriter::default()
            .tensor("t", type_id, shape, vec![0; bytes])
            .build()
    };
    assert_refused!(
        one(F32, &[], 40),
        GgufError::DimensionCount { dimensions: 0, .. }
    );
    assert_refused!(
        one(F32, &[1, 1, 1, 1, 1], 4),
        GgufError::DimensionCount { dimensions: 5, .. }
    );
    assert_refused!(one(F32, &[2, 0], 40), GgufError::TensorSize { .. });
    assert_refused!(one(F32, &[1 << 63], 40), GgufError::TensorSize { .. });
    assert_refused!(
        one(F32, &[1 << 40, 1 << 40], 40),
        GgufError::TensorSize { .. }
    );
    assert_refused!(one(F32, &[1 << 62], 40), GgufError::TensorSize { .. });
    // 4 was Q4_2, which ggml removed.
    for ggml_type in [4, 44, 142, u32::MAX] {
        assert_refused!(
            one(ggml_type, &[32], 40),
            GgufError::TensorType { ggml_type: found, .. } if found == ggml_type
        );
    }
    assert_refused!(
        one(Q8_0, &[2, 48], 102),
        GgufError::PartialBlock { columns: 48, .. }
    );
}

#[test]
fn bad_offsets_are_refused() {
    let writer = small();
    assert_refused!(
        writer.build_with_offsets(&[0, 24]),
        GgufError::MisalignedTensor { offset: 24, .. }
    );
    match refusal(&writer.build_with_offsets(&[0, 0])) {
        CheckpointError::OverlappingTensorRanges { .. } => {}
        other => panic!("{other:?}"),
    }
    for offset in [64, 1 << 40, u64::MAX - 31] {
        match refusal(&writer.build_with_offsets(&[0, offset])) {
            CheckpointError::TensorRangePastEnd { tensor, .. } => assert_eq!(tensor, "b.weight"),
            other => panic!("{other:?}"),
        }
    }
    let twice = GgufWriter::default()
        .tensor("t", F32, &[1], vec![0; 4])
        .tensor("t", F32, &[1], vec![0; 4]);
    match refusal(&twice.build()) {
        CheckpointError::DuplicateTensor { tensor } => assert_eq!(tensor, "t"),
        other => panic!("{other:?}"),
    }
}

fn part(number: u16, count: u16, tensors: i32) -> GgufWriter {
    GgufWriter::default()
        .with("split.no", MetaValue::U16(number))
        .with("split.count", MetaValue::U16(count))
        .with("split.tensors.count", MetaValue::I32(tensors))
}

/// As published: the first part has the metadata and no tensors.
fn write_split(fixture: &Fixture) -> [PathBuf; 3] {
    let first = part(0, 3, 2).with("general.architecture", MetaValue::text("deepseek4"));
    let second = part(1, 3, 2).tensor("a", F32, &[1], vec![1; 4]);
    let third = part(2, 3, 2).tensor("b", F32, &[1], vec![2; 4]);
    [
        fixture.write("m-00001-of-00003.gguf", &first.build()),
        fixture.write("m-00002-of-00003.gguf", &second.build()),
        fixture.write("m-00003-of-00003.gguf", &third.build()),
    ]
}

#[test]
fn a_split_set_opens_from_any_part() {
    let fixture = Fixture::new();
    let paths = write_split(&fixture);
    for path in &paths {
        let gguf = ok(Gguf::open(path));
        assert_eq!(gguf.metadata().architecture(), Some("deepseek4"));
        assert!(gguf.paths().eq(paths.iter()));
        let parts: Vec<_> = gguf.tensors().map(|(n, t)| (n, t.part())).collect();
        assert_eq!(parts, [("a", 1), ("b", 2)]);
    }
}

#[test]
fn incomplete_or_mixed_split_sets_are_refused() {
    let open = |change: &dyn Fn(&Fixture)| {
        let fixture = Fixture::new();
        let paths = write_split(&fixture);
        change(&fixture);
        match Gguf::open(&paths[0]) {
            Ok(_) => panic!("a broken split set was accepted"),
            Err(error) => error,
        }
    };
    let third = "m-00003-of-00003.gguf";
    match open(&|f| ok(fs::remove_file(f.directory.path().join(third)))) {
        CheckpointError::Io { path, .. } => assert!(path.ends_with(third)),
        other => panic!("{other:?}"),
    }
    match open(&|f| {
        f.write(third, &part(1, 3, 2).build());
    }) {
        CheckpointError::Gguf(GgufError::SplitMismatch {
            number: 2,
            named: 3,
            ..
        }) => {}
        other => panic!("{other:?}"),
    }
    match open(&|f| {
        f.write(third, &part(2, 4, 2).build());
    }) {
        CheckpointError::Gguf(GgufError::SplitMismatch { count: 4, .. }) => {}
        other => panic!("{other:?}"),
    }
    match open(&|f| {
        f.write(third, &small().build());
    }) {
        CheckpointError::Gguf(GgufError::SplitMetadata {
            key: "split.no", ..
        }) => {}
        other => panic!("{other:?}"),
    }
    match open(&|f| {
        f.write(third, &part(2, 3, 2).build());
    }) {
        CheckpointError::Gguf(GgufError::SplitTensorCount {
            expected: 2,
            actual: 1,
        }) => {}
        other => panic!("{other:?}"),
    }
    match open(&|f| {
        let repeated = part(2, 3, 2).tensor("a", F32, &[1], vec![1; 4]);
        f.write(third, &repeated.build());
    }) {
        CheckpointError::DuplicateTensor { tensor } => assert_eq!(tensor, "a"),
        other => panic!("{other:?}"),
    }
    assert_refused!(part(0, 3, 2).build(), GgufError::SplitName { .. });
}

/// A file that is published apart from the set `write_split` writes: it calls
/// itself the only part but names the tensor count of the set.
fn lone_file(tensor: &str, value: u8) -> Vec<u8> {
    part(0, 1, 2)
        .tensor(tensor, F32, &[1], vec![value; 4])
        .build()
}

#[test]
fn a_replacement_file_takes_the_place_of_a_part_or_of_its_tensors() {
    let fixture = Fixture::new();
    let paths = write_split(&fixture);
    let table = fixture.write("table.gguf_file", &lone_file("b", 9));
    let source = |gguf: &Gguf, name| gguf.tensor_path(name).map(PathBuf::from);
    // With all parts there, and with the part it replaces absent.
    for absent in [false, true] {
        if absent {
            ok(fs::remove_file(&paths[2]));
        }
        let gguf = ok(Gguf::open_with_replacement(&paths[0], &table));
        assert_eq!(gguf.tensors().count(), 2);
        assert_eq!(source(&gguf, "a"), Some(paths[1].clone()));
        assert_eq!(source(&gguf, "b"), Some(table.clone()));
        assert_eq!(gguf.metadata().architecture(), Some("deepseek4"));
    }
    // The same file under the name of the part.
    ok(fs::copy(&table, &paths[2]));
    let gguf = ok(Gguf::open(&paths[0]));
    assert_eq!(source(&gguf, "b"), Some(paths[2].clone()));
}

#[test]
fn a_missing_or_wrong_replacement_names_its_file() {
    let fixture = Fixture::new();
    let paths = write_split(&fixture);
    let table = fixture.write("table.gguf", &lone_file("b", 9));
    let refused = |replacement: &PathBuf| match Gguf::open_with_replacement(&paths[0], replacement)
    {
        Ok(_) => panic!("a broken set was accepted"),
        Err(error) => error,
    };
    let nowhere = fixture.directory.path().join("nowhere.gguf");
    match refused(&nowhere) {
        CheckpointError::Io { path, .. } => assert_eq!(path, nowhere),
        other => panic!("{other:?}"),
    }
    let empty = fixture.write("empty.gguf", &part(0, 1, 2).build());
    match refused(&empty) {
        CheckpointError::Gguf(GgufError::EmptyReplacement { path }) => assert_eq!(path, empty),
        other => panic!("{other:?}"),
    }
    // Part 2 is absent and the table does not hold its tensor.
    ok(fs::remove_file(&paths[1]));
    match refused(&table) {
        CheckpointError::Gguf(GgufError::MissingPart { path, replacement }) => {
            assert_eq!((path, replacement), (paths[1].clone(), table.clone()));
        }
        other => panic!("{other:?}"),
    }
    match Gguf::open(&paths[0]) {
        Err(CheckpointError::Io { path, .. }) => assert_eq!(path, paths[1]),
        other => panic!("{:?}", other.map(|_| ())),
    }
    // A lone file of another set does not pass as a part.
    let other = part(0, 1, 7).tensor("a", F32, &[1], vec![1; 4]).build();
    fixture.write("m-00002-of-00003.gguf", &other);
    match Gguf::open(&paths[0]) {
        Err(CheckpointError::Gguf(GgufError::SplitMismatch { path, .. })) => {
            assert_eq!(path, paths[1]);
        }
        other => panic!("{:?}", other.map(|_| ())),
    }
}
