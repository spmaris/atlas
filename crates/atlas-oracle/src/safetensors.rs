use std::collections::BTreeMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use super::error::OracleError;

pub const INDEX_FILE: &str = "model.safetensors.index.json";
/// Upper bound on a plausible JSON header (the real shards use ~170 KB).
const MAX_HEADER_BYTES: u64 = 100 * 1024 * 1024;

#[derive(Debug, Clone, PartialEq)]
pub struct TensorInfo {
    pub dtype: String,
    pub shape: Vec<usize>,
    pub start: u64,
    pub end: u64,
}

#[derive(Debug, Clone)]
pub struct ShardHeader {
    pub tensors: BTreeMap<String, TensorInfo>,
}

impl ShardHeader {
    pub fn read(path: &Path) -> Result<Self, OracleError> {
        let mut file = match File::open(path) {
            Ok(file) => file,
            Err(error) => return Err(OracleError::io("open shard", &error)),
        };
        let file_len = match file.metadata() {
            Ok(metadata) => metadata.len(),
            Err(error) => return Err(OracleError::io("stat shard", &error)),
        };
        if file_len < 8 {
            return Err(OracleError::MalformedHeader {
                reason: "file shorter than the 8-byte length prefix",
            });
        }
        let mut prefix = [0_u8; 8];
        if let Err(error) = file.read_exact(&mut prefix) {
            return Err(OracleError::io("read header length", &error));
        }
        let header_len = u64::from_le_bytes(prefix);
        if header_len > MAX_HEADER_BYTES || header_len > file_len - 8 {
            return Err(OracleError::MalformedHeader {
                reason: "header length exceeds the file or the sanity bound",
            });
        }
        let mut header_bytes = vec![0_u8; header_len as usize];
        if let Err(error) = file.read_exact(&mut header_bytes) {
            return Err(OracleError::io("read header", &error));
        }
        let value: serde_json::Value = match serde_json::from_slice(&header_bytes) {
            Ok(value) => value,
            Err(_) => {
                return Err(OracleError::Json {
                    context: "safetensors header",
                });
            }
        };
        let object = match value.as_object() {
            Some(object) => object,
            None => {
                return Err(OracleError::MalformedHeader {
                    reason: "header is not a json object",
                });
            }
        };
        let data_base = 8 + header_len;
        let mut tensors = BTreeMap::new();
        for (name, entry) in object {
            if name == "__metadata__" {
                continue;
            }
            let info = parse_entry(entry, data_base, file_len)?;
            tensors.insert(name.clone(), info);
        }
        Ok(Self { tensors })
    }
}

fn parse_entry(
    entry: &serde_json::Value,
    data_base: u64,
    file_len: u64,
) -> Result<TensorInfo, OracleError> {
    let bad = |reason: &'static str| OracleError::MalformedHeader { reason };
    let dtype = match entry.get("dtype").and_then(serde_json::Value::as_str) {
        Some(dtype) => dtype.to_owned(),
        None => return Err(bad("tensor entry lacks a dtype")),
    };
    let mut shape = Vec::new();
    match entry.get("shape").and_then(serde_json::Value::as_array) {
        Some(dims) => {
            for dim in dims {
                match dim.as_u64() {
                    Some(dim) => shape.push(dim as usize),
                    None => return Err(bad("tensor shape holds a non-integer")),
                }
            }
        }
        None => return Err(bad("tensor entry lacks a shape")),
    }
    let offsets = match entry
        .get("data_offsets")
        .and_then(serde_json::Value::as_array)
    {
        Some(offsets) if offsets.len() == 2 => offsets,
        _ => return Err(bad("tensor entry lacks a two-element data_offsets")),
    };
    let (begin, end) = match (offsets[0].as_u64(), offsets[1].as_u64()) {
        (Some(begin), Some(end)) if begin <= end => (begin, end),
        _ => return Err(bad("tensor data_offsets are not an ordered integer pair")),
    };
    let (start, end) = match (data_base.checked_add(begin), data_base.checked_add(end)) {
        (Some(start), Some(end)) if end <= file_len => (start, end),
        _ => return Err(bad("tensor data range lies outside the shard file")),
    };
    Ok(TensorInfo {
        dtype,
        shape,
        start,
        end,
    })
}

#[derive(Debug)]
pub struct Checkpoint {
    root: PathBuf,
    weight_map: BTreeMap<String, String>,
    shards: BTreeMap<String, ShardHeader>,
}

impl Checkpoint {
    pub fn open(root: &Path) -> Result<Self, OracleError> {
        let index_text = match std::fs::read_to_string(root.join(INDEX_FILE)) {
            Ok(text) => text,
            Err(error) => return Err(OracleError::io("read index", &error)),
        };
        let value: serde_json::Value = match serde_json::from_str(&index_text) {
            Ok(value) => value,
            Err(_) => {
                return Err(OracleError::Json {
                    context: "safetensors index",
                });
            }
        };
        let map = match value
            .get("weight_map")
            .and_then(serde_json::Value::as_object)
        {
            Some(map) => map,
            None => {
                return Err(OracleError::MalformedHeader {
                    reason: "index lacks a weight_map object",
                });
            }
        };
        let mut weight_map = BTreeMap::new();
        let mut shards = BTreeMap::new();
        for (tensor, shard) in map {
            let shard = match shard.as_str() {
                Some(shard) if !shard.contains('/') && !shard.contains('\\') && shard != ".." => {
                    shard.to_owned()
                }
                _ => {
                    return Err(OracleError::MalformedHeader {
                        reason: "weight_map entries must be plain shard file names",
                    });
                }
            };
            if !shards.contains_key(&shard) {
                let header = ShardHeader::read(&root.join(&shard))?;
                shards.insert(shard.clone(), header);
            }
            weight_map.insert(tensor.clone(), shard);
        }
        Ok(Self {
            root: root.to_path_buf(),
            weight_map,
            shards,
        })
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    pub fn info(&self, name: &str) -> Result<&TensorInfo, OracleError> {
        let shard = match self.weight_map.get(name) {
            Some(shard) => shard,
            None => {
                return Err(OracleError::TensorNotInIndex {
                    name: name.to_owned(),
                });
            }
        };
        match self
            .shards
            .get(shard)
            .and_then(|header| header.tensors.get(name))
        {
            Some(info) => Ok(info),
            None => Err(OracleError::TensorMissingFromShard {
                name: name.to_owned(),
            }),
        }
    }

    pub fn expect(
        &self,
        name: &str,
        dtypes: &[&'static str],
        shape: &[usize],
    ) -> Result<&TensorInfo, OracleError> {
        let info = self.info(name)?;
        if !dtypes.contains(&info.dtype.as_str()) {
            return Err(OracleError::DtypeMismatch {
                name: name.to_owned(),
                expected: dtypes.to_vec(),
                found: info.dtype.clone(),
            });
        }
        if info.shape != shape {
            return Err(OracleError::ShapeMismatch {
                name: name.to_owned(),
                expected: shape.to_vec(),
                found: info.shape.clone(),
            });
        }
        Ok(info)
    }

    pub fn read(&self, name: &str, offset: u64, len: usize) -> Result<Vec<u8>, OracleError> {
        let info = self.info(name)?;
        let begin = match info.start.checked_add(offset) {
            Some(begin) => begin,
            None => {
                return Err(OracleError::TensorOutOfBounds {
                    name: name.to_owned(),
                });
            }
        };
        match begin.checked_add(len as u64) {
            Some(end) if end <= info.end => {}
            _ => {
                return Err(OracleError::TensorOutOfBounds {
                    name: name.to_owned(),
                });
            }
        }
        let shard = match self.weight_map.get(name) {
            Some(shard) => shard,
            None => {
                return Err(OracleError::TensorNotInIndex {
                    name: name.to_owned(),
                });
            }
        };
        let mut file = match File::open(self.root.join(shard)) {
            Ok(file) => file,
            Err(error) => return Err(OracleError::io("open shard", &error)),
        };
        if let Err(error) = file.seek(SeekFrom::Start(begin)) {
            return Err(OracleError::io("seek tensor", &error));
        }
        let mut bytes = vec![0_u8; len];
        match file.read_exact(&mut bytes) {
            Ok(()) => Ok(bytes),
            Err(error) => Err(OracleError::io("read tensor", &error)),
        }
    }

    pub fn read_all(&self, name: &str) -> Result<Vec<u8>, OracleError> {
        let len = {
            let info = self.info(name)?;
            (info.end - info.start) as usize
        };
        self.read(name, 0, len)
    }
}

#[derive(Debug, Clone)]
pub struct TensorSpec {
    pub name: String,
    pub dtype: &'static str,
    pub shape: Vec<usize>,
    pub bytes: Vec<u8>,
}

impl TensorSpec {
    pub fn new(name: &str, dtype: &'static str, shape: Vec<usize>, bytes: Vec<u8>) -> Self {
        Self {
            name: name.to_owned(),
            dtype,
            shape,
            bytes,
        }
    }
}

pub fn write_safetensors(path: &Path, tensors: &[TensorSpec]) -> Result<(), OracleError> {
    let mut header = serde_json::Map::new();
    let mut offset = 0_u64;
    for tensor in tensors {
        let end = offset + tensor.bytes.len() as u64;
        header.insert(
            tensor.name.clone(),
            serde_json::json!({
                "dtype": tensor.dtype,
                "shape": tensor.shape,
                "data_offsets": [offset, end],
            }),
        );
        offset = end;
    }
    let header_bytes = serde_json::Value::Object(header).to_string().into_bytes();
    let mut file = match File::create(path) {
        Ok(file) => file,
        Err(error) => return Err(OracleError::io("create shard", &error)),
    };
    let mut write = |bytes: &[u8]| match file.write_all(bytes) {
        Ok(()) => Ok(()),
        Err(error) => Err(OracleError::io("write shard", &error)),
    };
    write(&(header_bytes.len() as u64).to_le_bytes())?;
    write(&header_bytes)?;
    for tensor in tensors {
        write(&tensor.bytes)?;
    }
    Ok(())
}
