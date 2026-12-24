//! The header of one GGUF file: magic, version, metadata and the tensor
//! directory. See `ggml/include/gguf.h` for the layout.

use std::{collections::BTreeMap, fs::File, ops::Range, path::Path};

use super::{GgmlType, GgufError, GgufMetadata, GgufValue, cursor::HeaderCursor};
use crate::CheckpointError;

const MAGIC: [u8; 4] = *b"GGUF";
const DEFAULT_ALIGNMENT: u64 = 32;
const ALIGNMENT_KEY: &str = "general.alignment";
/// Smallest encodings: a key with its value type and one byte of value, and a
/// tensor entry with one dimension.
const MIN_KEY_VALUE_BYTES: u64 = 8 + 4 + 1;
const MIN_TENSOR_BYTES: u64 = 8 + 4 + 8 + 4 + 8;

const TYPE_TEXT: u32 = 8;
const TYPE_ARRAY: u32 = 9;

#[derive(Clone, Debug)]
pub(super) struct HeaderTensor {
    pub(super) ggml_type: GgmlType,
    /// Row-major shape, the reverse of ggml's dimension order.
    pub(super) shape: Vec<u64>,
    pub(super) absolute_range: Range<u64>,
}

pub(super) struct ParsedFile {
    pub(super) file: File,
    pub(super) metadata: GgufMetadata,
    pub(super) tensors: BTreeMap<String, HeaderTensor>,
}

pub(super) fn read_file(path: &Path) -> Result<ParsedFile, CheckpointError> {
    let io = |source| CheckpointError::Io {
        path: path.to_path_buf(),
        source,
    };
    let file = match File::open(path) {
        Ok(value) => value,
        Err(source) => return Err(io(source)),
    };
    let file_length = match file.metadata() {
        Ok(value) => value.len(),
        Err(source) => return Err(io(source)),
    };
    let parsed = parse(
        &mut HeaderCursor::new(&file, path, file_length),
        path,
        file_length,
    );
    match parsed {
        Ok((metadata, tensors)) => Ok(ParsedFile {
            file,
            metadata,
            tensors,
        }),
        Err(error) => Err(error),
    }
}

type Header = (GgufMetadata, BTreeMap<String, HeaderTensor>);

fn parse(
    cursor: &mut HeaderCursor<'_>,
    path: &Path,
    file_length: u64,
) -> Result<Header, CheckpointError> {
    match cursor.bytes::<4>("magic") {
        Ok(MAGIC) => {}
        Ok(_) => return Err(refuse(GgufError::Magic { path: path.into() })),
        Err(error) => return Err(error),
    }
    match cursor.u32("version") {
        Ok(2 | 3) => {}
        Ok(version) if version != 0 && version & 0xffff == 0 => {
            return Err(refuse(GgufError::BigEndian { path: path.into() }));
        }
        Ok(version) => {
            return Err(refuse(GgufError::Version {
                path: path.into(),
                version,
            }));
        }
        Err(error) => return Err(error),
    }
    let tensor_count = match cursor.count(MIN_TENSOR_BYTES, "tensor count") {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    let key_count = match cursor.count(MIN_KEY_VALUE_BYTES, "metadata count") {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    let metadata = match read_metadata(cursor, path, key_count) {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    let alignment = match alignment(&metadata, path) {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    let mut entries = Vec::new();
    for _ in 0..tensor_count {
        match read_tensor(cursor, path, alignment) {
            Ok(value) => entries.push(value),
            Err(error) => return Err(error),
        }
    }
    // The header is at most 100 MB and the alignment a u32: no overflow.
    let data_start = cursor.position().next_multiple_of(alignment);
    match place_tensors(entries, path, data_start, file_length) {
        Ok(tensors) => Ok((metadata, tensors)),
        Err(error) => Err(error),
    }
}

const fn refuse(error: GgufError) -> CheckpointError {
    CheckpointError::Gguf(error)
}

fn read_metadata(
    cursor: &mut HeaderCursor<'_>,
    path: &Path,
    count: usize,
) -> Result<GgufMetadata, CheckpointError> {
    let mut metadata = GgufMetadata::default();
    for _ in 0..count {
        let key = match cursor.name("a metadata key") {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        let value_type = match cursor.u32("a value type") {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        let value = if value_type == TYPE_ARRAY {
            read_array(cursor, path, &key)
        } else {
            read_scalar(cursor, path, &key, value_type)
        };
        match value {
            Ok(value) => {
                if !metadata.insert(key.clone(), value) {
                    return Err(refuse(GgufError::DuplicateKey {
                        path: path.into(),
                        key,
                    }));
                }
            }
            Err(error) => return Err(error),
        }
    }
    Ok(metadata)
}

fn read_array(
    cursor: &mut HeaderCursor<'_>,
    path: &Path,
    key: &str,
) -> Result<GgufValue, CheckpointError> {
    let element_type = match cursor.u32("an array element type") {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    let element_bytes = match element_type {
        0 | 1 | 7 => 1,
        2 | 3 => 2,
        4..=6 => 4,
        TYPE_TEXT | 10..=12 => 8,
        TYPE_ARRAY => {
            return Err(refuse(GgufError::NestedArray {
                path: path.into(),
                key: key.to_owned(),
            }));
        }
        _ => return Err(unknown_value_type(path, key, element_type)),
    };
    let count = match cursor.count(element_bytes, "an array length") {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    // Grown as elements arrive: the count is bounded only by the header size.
    let mut values = Vec::new();
    for _ in 0..count {
        match read_scalar(cursor, path, key, element_type) {
            Ok(value) => values.push(value),
            Err(error) => return Err(error),
        }
    }
    Ok(GgufValue::Array(values))
}

fn unknown_value_type(path: &Path, key: &str, value_type: u32) -> CheckpointError {
    refuse(GgufError::ValueType {
        path: path.into(),
        key: key.to_owned(),
        value_type,
    })
}

fn read_scalar(
    cursor: &mut HeaderCursor<'_>,
    path: &Path,
    key: &str,
    value_type: u32,
) -> Result<GgufValue, CheckpointError> {
    const WHAT: &str = "a metadata value";
    match value_type {
        0 => cursor
            .bytes::<1>(WHAT)
            .map(|[value]| GgufValue::Unsigned(value.into())),
        1 => cursor
            .bytes(WHAT)
            .map(|bytes| GgufValue::Signed(i8::from_le_bytes(bytes).into())),
        2 => cursor
            .bytes(WHAT)
            .map(|bytes| GgufValue::Unsigned(u16::from_le_bytes(bytes).into())),
        3 => cursor
            .bytes(WHAT)
            .map(|bytes| GgufValue::Signed(i16::from_le_bytes(bytes).into())),
        4 => cursor
            .u32(WHAT)
            .map(|value| GgufValue::Unsigned(value.into())),
        5 => cursor
            .bytes(WHAT)
            .map(|bytes| GgufValue::Signed(i32::from_le_bytes(bytes).into())),
        6 => cursor
            .bytes(WHAT)
            .map(|bytes| GgufValue::F32(f32::from_le_bytes(bytes))),
        7 => match cursor.bytes::<1>(WHAT) {
            Ok([0]) => Ok(GgufValue::Bool(false)),
            Ok([1]) => Ok(GgufValue::Bool(true)),
            Ok([value]) => Err(refuse(GgufError::InvalidBool {
                path: path.into(),
                key: key.to_owned(),
                value,
            })),
            Err(error) => Err(error),
        },
        TYPE_TEXT => cursor.text(WHAT).map(GgufValue::Text),
        10 => cursor.u64(WHAT).map(GgufValue::Unsigned),
        11 => cursor
            .bytes(WHAT)
            .map(|bytes| GgufValue::Signed(i64::from_le_bytes(bytes))),
        12 => cursor
            .bytes(WHAT)
            .map(|bytes| GgufValue::F64(f64::from_le_bytes(bytes))),
        _ => Err(unknown_value_type(path, key, value_type)),
    }
}

fn alignment(metadata: &GgufMetadata, path: &Path) -> Result<u64, CheckpointError> {
    match metadata.get(ALIGNMENT_KEY) {
        None => Ok(DEFAULT_ALIGNMENT),
        Some(GgufValue::Unsigned(value))
            if value.is_power_of_two() && *value >= 8 && *value <= u64::from(u32::MAX) =>
        {
            Ok(*value)
        }
        Some(_) => Err(refuse(GgufError::Alignment { path: path.into() })),
    }
}

struct Entry {
    name: String,
    ggml_type: GgmlType,
    shape: Vec<u64>,
    offset: u64,
    bytes: u64,
}

fn read_tensor(
    cursor: &mut HeaderCursor<'_>,
    path: &Path,
    alignment: u64,
) -> Result<Entry, CheckpointError> {
    let name = match cursor.name("a tensor name") {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    let dimensions = match cursor.u32("a dimension count") {
        Ok(value @ 1..=4) => value,
        Ok(dimensions) => {
            return Err(refuse(GgufError::DimensionCount {
                path: path.into(),
                tensor: name,
                dimensions,
            }));
        }
        Err(error) => return Err(error),
    };
    let mut shape = Vec::with_capacity(4);
    for _ in 0..dimensions {
        match cursor.u64("a dimension") {
            // Dimensions are signed in the file.
            Ok(value) if value != 0 && i64::try_from(value).is_ok() => shape.push(value),
            Ok(_) => return Err(bad_size(path, name)),
            Err(error) => return Err(error),
        }
    }
    let columns = shape[0];
    shape.reverse();
    let id = match cursor.u32("a tensor type") {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    let ggml_type = match GgmlType::from_id(id) {
        Some(value) => value,
        None => {
            return Err(refuse(GgufError::TensorType {
                path: path.into(),
                tensor: name,
                ggml_type: id,
            }));
        }
    };
    let offset = match cursor.u64("a tensor offset") {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    if !columns.is_multiple_of(ggml_type.block_elements()) {
        return Err(refuse(GgufError::PartialBlock {
            path: path.into(),
            tensor: name,
            columns,
        }));
    }
    let bytes = shape
        .iter()
        .try_fold(1_u64, |total, dimension| total.checked_mul(*dimension))
        .and_then(|n| (n / ggml_type.block_elements()).checked_mul(ggml_type.block_bytes()));
    let bytes = match bytes {
        Some(value) => value,
        None => return Err(bad_size(path, name)),
    };
    if !offset.is_multiple_of(alignment) {
        return Err(refuse(GgufError::MisalignedTensor {
            path: path.into(),
            tensor: name,
            offset,
            alignment,
        }));
    }
    Ok(Entry {
        name,
        ggml_type,
        shape,
        offset,
        bytes,
    })
}

fn bad_size(path: &Path, tensor: String) -> CheckpointError {
    refuse(GgufError::TensorSize {
        path: path.into(),
        tensor,
    })
}

/// Turns directory offsets into file ranges and refuses ranges that leave the
/// file or overlap, and repeated names.
fn place_tensors(
    mut entries: Vec<Entry>,
    path: &Path,
    data_start: u64,
    file_length: u64,
) -> Result<BTreeMap<String, HeaderTensor>, CheckpointError> {
    entries.sort_by_key(|entry| entry.offset);
    let mut previous: Option<(String, u64)> = None;
    let mut tensors = BTreeMap::new();
    for entry in entries {
        let start = data_start.checked_add(entry.offset);
        let end = start.and_then(|start| start.checked_add(entry.bytes));
        let range = match (start, end) {
            (Some(start), Some(end)) if end <= file_length => start..end,
            _ => {
                return Err(CheckpointError::TensorRangePastEnd {
                    path: path.to_path_buf(),
                    tensor: entry.name,
                });
            }
        };
        match previous {
            Some((first, previous_end)) if range.start < previous_end => {
                return Err(CheckpointError::OverlappingTensorRanges {
                    path: path.to_path_buf(),
                    first,
                    second: entry.name,
                });
            }
            _ => previous = Some((entry.name.clone(), range.end)),
        }
        let tensor = HeaderTensor {
            ggml_type: entry.ggml_type,
            shape: entry.shape,
            absolute_range: range,
        };
        if tensors.insert(entry.name.clone(), tensor).is_some() {
            return Err(CheckpointError::DuplicateTensor { tensor: entry.name });
        }
    }
    Ok(tensors)
}
