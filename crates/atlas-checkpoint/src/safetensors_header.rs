use std::{collections::BTreeMap, fs::File, io::Read, path::Path};

use atlas_core::StoredDType;
use serde::Deserialize;

use crate::{CheckpointError, unique_map::UniqueStringMap};

const MAX_HEADER_BYTES: u64 = 100_000_000;

#[derive(Debug, Deserialize)]
struct RawTensor {
    dtype: String,
    shape: Vec<u64>,
    data_offsets: [u64; 2],
}

#[derive(Clone, Debug)]
pub(crate) struct HeaderTensor {
    pub(crate) dtype: StoredDType,
    pub(crate) shape: Vec<u64>,
    pub(crate) relative_start: u64,
    pub(crate) relative_end: u64,
}

pub(crate) struct ParsedShard {
    /// The descriptor opened to parse this header, handed to the index so that
    /// payload reads never resolve the shard pathname a second time.
    pub(crate) file: File,
    pub(crate) file_length: u64,
    pub(crate) payload_start: u64,
    pub(crate) tensors: BTreeMap<String, HeaderTensor>,
}

pub(crate) fn read_header(path: &Path) -> Result<ParsedShard, CheckpointError> {
    let mut file = match File::open(path) {
        Ok(value) => value,
        Err(source) => {
            return Err(CheckpointError::Io {
                path: path.to_path_buf(),
                source,
            });
        }
    };
    let file_length = match file.metadata() {
        Ok(value) => value.len(),
        Err(source) => {
            return Err(CheckpointError::Io {
                path: path.to_path_buf(),
                source,
            });
        }
    };
    let mut prefix = [0_u8; 8];
    if let Err(source) = file.read_exact(&mut prefix) {
        if source.kind() == std::io::ErrorKind::UnexpectedEof {
            return Err(CheckpointError::TruncatedPrefix {
                path: path.to_path_buf(),
            });
        }
        return Err(CheckpointError::Io {
            path: path.to_path_buf(),
            source,
        });
    }
    let header_length = u64::from_le_bytes(prefix);
    if header_length > MAX_HEADER_BYTES {
        return Err(CheckpointError::HeaderTooLarge {
            path: path.to_path_buf(),
            length: header_length,
        });
    }
    let payload_start = match 8_u64.checked_add(header_length) {
        Some(value) => value,
        None => {
            return Err(CheckpointError::HeaderTooLarge {
                path: path.to_path_buf(),
                length: header_length,
            });
        }
    };
    if payload_start > file_length {
        return Err(CheckpointError::TruncatedHeader {
            path: path.to_path_buf(),
            declared: header_length,
            available: file_length.saturating_sub(8),
        });
    }
    let header_size: usize = match header_length.try_into() {
        Ok(value) => value,
        Err(_) => {
            return Err(CheckpointError::HeaderTooLarge {
                path: path.to_path_buf(),
                length: header_length,
            });
        }
    };
    let mut header_bytes = vec![0_u8; header_size];
    if let Err(source) = file.read_exact(&mut header_bytes) {
        if source.kind() == std::io::ErrorKind::UnexpectedEof {
            return Err(CheckpointError::TruncatedHeader {
                path: path.to_path_buf(),
                declared: header_length,
                available: file_length.saturating_sub(8),
            });
        }
        return Err(CheckpointError::Io {
            path: path.to_path_buf(),
            source,
        });
    }
    let raw: UniqueStringMap<serde_json::Value> = match serde_json::from_slice(&header_bytes) {
        Ok(value) => value,
        Err(source) => {
            return Err(CheckpointError::MalformedJson {
                path: path.to_path_buf(),
                source,
            });
        }
    };
    let (raw, duplicate) = raw.into_parts();
    if let Some(tensor) = duplicate {
        return Err(CheckpointError::DuplicateTensor { tensor });
    }
    let mut tensors = BTreeMap::new();
    for (name, value) in raw {
        if name == "__metadata__" {
            continue;
        }
        let tensor: RawTensor = match serde_json::from_value(value) {
            Ok(value) => value,
            Err(source) => {
                return Err(CheckpointError::MalformedJson {
                    path: path.to_path_buf(),
                    source,
                });
            }
        };
        let dtype = match parse_dtype(&tensor.dtype) {
            Some(value) => value,
            None => {
                return Err(CheckpointError::UnsupportedDType {
                    tensor: name,
                    dtype: tensor.dtype,
                });
            }
        };
        let start = tensor.data_offsets[0];
        let end = tensor.data_offsets[1];
        if start > end {
            return Err(CheckpointError::InvalidTensorOffsets {
                path: path.to_path_buf(),
                tensor: name,
                start,
                end,
            });
        }
        let absolute_end = match payload_start.checked_add(end) {
            Some(value) => value,
            None => {
                return Err(CheckpointError::TensorRangePastEnd {
                    path: path.to_path_buf(),
                    tensor: name,
                });
            }
        };
        if absolute_end > file_length {
            return Err(CheckpointError::TensorRangePastEnd {
                path: path.to_path_buf(),
                tensor: name,
            });
        }
        if let Err(error) = validate_tensor_bytes(&name, dtype, &tensor.shape, end - start) {
            return Err(error);
        }
        let header_tensor = HeaderTensor {
            dtype,
            shape: tensor.shape,
            relative_start: start,
            relative_end: end,
        };
        if tensors.insert(name.clone(), header_tensor).is_some() {
            return Err(CheckpointError::DuplicateTensor { tensor: name });
        }
    }
    if let Err(error) = validate_non_overlapping_ranges(path, &tensors) {
        return Err(error);
    }
    Ok(ParsedShard {
        file,
        file_length,
        payload_start,
        tensors,
    })
}

fn validate_non_overlapping_ranges(
    path: &Path,
    tensors: &BTreeMap<String, HeaderTensor>,
) -> Result<(), CheckpointError> {
    let mut ranges: Vec<(&str, u64, u64)> = tensors
        .iter()
        .map(|(name, tensor)| (name.as_str(), tensor.relative_start, tensor.relative_end))
        .collect();
    ranges.sort_by(|left, right| (left.1, left.2, left.0).cmp(&(right.1, right.2, right.0)));
    let mut active: Option<(&str, u64)> = None;
    for (name, start, end) in ranges {
        if start == end {
            continue;
        }
        match active {
            Some((previous_name, previous_end)) if start < previous_end => {
                return Err(CheckpointError::OverlappingTensorRanges {
                    path: path.to_path_buf(),
                    first: previous_name.to_owned(),
                    second: name.to_owned(),
                });
            }
            Some((_, previous_end)) if end <= previous_end => {}
            Some(_) | None => active = Some((name, end)),
        }
    }
    Ok(())
}

fn validate_tensor_bytes(
    name: &str,
    dtype: StoredDType,
    shape: &[u64],
    bytes: u64,
) -> Result<(), CheckpointError> {
    let mut elements = 1_u64;
    for dimension in shape {
        elements = match elements.checked_mul(*dimension) {
            Some(value) => value,
            None => {
                return Err(CheckpointError::ShapeOverflow {
                    tensor: name.to_owned(),
                });
            }
        };
    }
    let bits = match elements.checked_mul(u64::from(dtype.bits_per_element())) {
        Some(value) => value,
        None => {
            return Err(CheckpointError::ShapeOverflow {
                tensor: name.to_owned(),
            });
        }
    };
    let expected = match bits.checked_add(7) {
        Some(value) => value / 8,
        None => {
            return Err(CheckpointError::ShapeOverflow {
                tensor: name.to_owned(),
            });
        }
    };
    if expected != bytes {
        return Err(CheckpointError::TensorByteLengthMismatch {
            tensor: name.to_owned(),
        });
    }
    Ok(())
}

fn parse_dtype(value: &str) -> Option<StoredDType> {
    match value {
        "BOOL" => Some(StoredDType::Bool),
        "U8" => Some(StoredDType::U8),
        "I8" => Some(StoredDType::I8),
        "F4" => Some(StoredDType::F4),
        "F6_E2M3" => Some(StoredDType::F6E2M3),
        "F6_E3M2" => Some(StoredDType::F6E3M2),
        "F8_E4M3" | "F8_E4M3FN" => Some(StoredDType::F8E4M3),
        "F8_E5M2" => Some(StoredDType::F8E5M2),
        "F8_E8M0" => Some(StoredDType::F8E8M0),
        "F8_E4M3FNUZ" => Some(StoredDType::F8E4M3Fnuz),
        "F8_E5M2FNUZ" => Some(StoredDType::F8E5M2Fnuz),
        "F16" => Some(StoredDType::F16),
        "BF16" => Some(StoredDType::Bf16),
        "F32" => Some(StoredDType::F32),
        "F64" => Some(StoredDType::F64),
        "I16" => Some(StoredDType::I16),
        "I32" => Some(StoredDType::I32),
        "I64" => Some(StoredDType::I64),
        "U16" => Some(StoredDType::U16),
        "U32" => Some(StoredDType::U32),
        "U64" => Some(StoredDType::U64),
        "C64" => Some(StoredDType::C64),
        _ => None,
    }
}
