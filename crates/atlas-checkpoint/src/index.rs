use std::{
    collections::{BTreeMap, BTreeSet},
    fs::File,
    ops::Range,
    os::unix::fs::FileExt,
    path::{Component, Path, PathBuf},
};

use atlas_core::StoredDType;

use crate::{
    CheckpointError,
    manifest::read_weight_map,
    safetensors_header::{HeaderTensor, read_header},
};

#[derive(Clone, Debug)]
pub enum CheckpointSource {
    Manifest(PathBuf),
    SingleFile(PathBuf),
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct ShardId(u32);
impl ShardId {
    #[must_use]
    pub const fn value(self) -> u32 {
        self.0
    }
}

#[derive(Clone, Debug)]
pub struct ShardInfo {
    id: ShardId,
    path: PathBuf,
    file_length: u64,
}
impl ShardInfo {
    #[must_use]
    pub const fn id(&self) -> ShardId {
        self.id
    }
    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }
    #[must_use]
    pub const fn file_length(&self) -> u64 {
        self.file_length
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TensorLocation {
    shard: ShardId,
    absolute_range: Range<u64>,
}
impl TensorLocation {
    #[must_use]
    pub const fn shard(&self) -> ShardId {
        self.shard
    }
    #[must_use]
    pub const fn absolute_range(&self) -> &Range<u64> {
        &self.absolute_range
    }
}

#[derive(Clone, Debug)]
pub struct IndexedTensor {
    name: String,
    dtype: StoredDType,
    shape: Vec<u64>,
    location: TensorLocation,
}

pub struct OwnedTensorPayload {
    logical_name: String,
    shard_id: ShardId,
    absolute_range: Range<u64>,
    stored_dtype: StoredDType,
    shape: Vec<u64>,
    bytes: Box<[u8]>,
}

impl OwnedTensorPayload {
    #[must_use]
    pub fn logical_name(&self) -> &str {
        &self.logical_name
    }

    #[must_use]
    pub const fn shard_id(&self) -> ShardId {
        self.shard_id
    }

    #[must_use]
    pub const fn absolute_range(&self) -> &Range<u64> {
        &self.absolute_range
    }

    #[must_use]
    pub const fn stored_dtype(&self) -> StoredDType {
        self.stored_dtype
    }

    #[must_use]
    pub fn shape(&self) -> &[u64] {
        &self.shape
    }

    #[must_use]
    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }

    #[must_use]
    pub fn byte_len(&self) -> u64 {
        self.absolute_range.end - self.absolute_range.start
    }
}
impl IndexedTensor {
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }
    #[must_use]
    pub const fn dtype(&self) -> StoredDType {
        self.dtype
    }
    #[must_use]
    pub fn shape(&self) -> &[u64] {
        &self.shape
    }
    #[must_use]
    pub const fn location(&self) -> &TensorLocation {
        &self.location
    }
}

/// Ownership lives here rather than in the public [`ShardInfo`] so that shard
/// metadata stays copyable, descriptor-free, and safe to expose, while every
/// payload read goes through the descriptor opened at index time.
struct RetainedShard {
    id: ShardId,
    file: File,
}

pub struct CheckpointIndex {
    root: PathBuf,
    shards: Vec<ShardInfo>,
    retained_shards: BTreeMap<ShardId, RetainedShard>,
    tensors_by_name: BTreeMap<String, IndexedTensor>,
}

impl CheckpointIndex {
    pub fn open(source: CheckpointSource) -> Result<Self, CheckpointError> {
        match source {
            CheckpointSource::SingleFile(path) => Self::open_single(path),
            CheckpointSource::Manifest(path) => Self::open_manifest(path),
        }
    }

    fn open_single(path: PathBuf) -> Result<Self, CheckpointError> {
        let canonical = match canonical_file(&path) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        let root = match canonical.parent() {
            Some(value) => value.to_path_buf(),
            None => canonical.clone(),
        };
        let parsed = match read_header(&canonical) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        let shard = ShardInfo {
            id: ShardId(0),
            path: canonical,
            file_length: parsed.file_length,
        };
        assemble(
            root,
            vec![(shard, parsed.file, parsed.payload_start, parsed.tensors)],
            None,
        )
    }

    fn open_manifest(path: PathBuf) -> Result<Self, CheckpointError> {
        let canonical_manifest = match canonical_file(&path) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        let root = match canonical_manifest.parent() {
            Some(value) => value.to_path_buf(),
            None => canonical_manifest.clone(),
        };
        let weight_map = match read_weight_map(&canonical_manifest) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        if weight_map.is_empty() {
            return Err(CheckpointError::EmptyCheckpoint);
        }
        let mut shard_names = BTreeSet::new();
        for shard_name in weight_map.values() {
            shard_names.insert(shard_name.clone());
        }
        let mut parsed_shards = Vec::new();
        let mut canonical_shards = BTreeMap::new();
        for (index, shard_name) in shard_names.into_iter().enumerate() {
            let relative = PathBuf::from(&shard_name);
            if escapes_root(&relative) {
                return Err(CheckpointError::ShardPathEscape {
                    root: root.clone(),
                    shard: relative,
                });
            }
            let joined = root.join(&relative);
            let canonical = match canonical_file(&joined) {
                Ok(value) => value,
                Err(error) => return Err(error),
            };
            canonical_shards.insert(shard_name.clone(), canonical.clone());
            if !canonical.starts_with(&root) {
                return Err(CheckpointError::ShardPathEscape {
                    root: root.clone(),
                    shard: canonical,
                });
            }
            let parsed = match read_header(&canonical) {
                Ok(value) => value,
                Err(error) => return Err(error),
            };
            let id = match shard_id_from_index(index) {
                Ok(value) => value,
                Err(error) => return Err(error),
            };
            let shard = ShardInfo {
                id,
                path: canonical,
                file_length: parsed.file_length,
            };
            parsed_shards.push((shard, parsed.file, parsed.payload_start, parsed.tensors));
        }
        let mut declared_tensors = BTreeMap::new();
        for (tensor, shard_name) in weight_map {
            let shard_path = match canonical_shards.get(&shard_name) {
                Some(value) => value.clone(),
                None => root.join(shard_name),
            };
            declared_tensors.insert(tensor, shard_path);
        }
        assemble(root, parsed_shards, Some(declared_tensors))
    }

    #[must_use]
    pub fn root(&self) -> &Path {
        &self.root
    }
    #[must_use]
    pub fn shards(&self) -> &[ShardInfo] {
        &self.shards
    }
    #[must_use]
    pub fn tensors(&self) -> impl ExactSizeIterator<Item = &IndexedTensor> {
        self.tensors_by_name.values()
    }
    #[must_use]
    pub fn tensor_by_name(&self, name: &str) -> Option<&IndexedTensor> {
        self.tensors_by_name.get(name)
    }

    pub fn read_tensor_payload_exact(
        &self,
        logical_name: &str,
        expected_byte_len: u64,
    ) -> Result<OwnedTensorPayload, CheckpointError> {
        let indexed = match self.tensors_by_name.get(logical_name) {
            Some(value) => value,
            None => {
                return Err(CheckpointError::UnknownTensor {
                    tensor: logical_name.to_owned(),
                });
            }
        };
        let absolute_range = indexed.location.absolute_range.clone();
        let indexed_byte_len = match payload_range_length(logical_name, &absolute_range) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        if expected_byte_len != indexed_byte_len {
            return Err(CheckpointError::PayloadLengthMismatch {
                tensor: logical_name.to_owned(),
                requested: expected_byte_len,
                indexed: indexed_byte_len,
            });
        }
        let shard = match self
            .shards
            .iter()
            .find(|shard| shard.id == indexed.location.shard)
        {
            Some(value) => value,
            None => {
                return Err(CheckpointError::UnknownPayloadShard {
                    tensor: logical_name.to_owned(),
                    shard: indexed.location.shard,
                });
            }
        };
        let retained = match self.retained_shards.get(&indexed.location.shard) {
            Some(value) => value,
            None => {
                return Err(CheckpointError::MissingRetainedShard {
                    tensor: logical_name.to_owned(),
                    shard: indexed.location.shard,
                });
            }
        };
        let mut bytes = match allocate_payload_bytes(logical_name, indexed_byte_len) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        atlas_utils::trace!(
            tensor = logical_name,
            retained_shard_id = retained.id.value(),
            offset = absolute_range.start,
            requested_bytes = indexed_byte_len,
            "starting exact checkpoint tensor payload read"
        );
        match read_payload_exact_at(
            &retained.file,
            &shard.path,
            logical_name,
            retained.id,
            absolute_range.start,
            indexed_byte_len,
            &mut bytes,
        ) {
            Ok(()) => {}
            Err(error) => return Err(error),
        }
        atlas_utils::trace!(
            tensor = logical_name,
            retained_shard_id = retained.id.value(),
            requested_bytes = indexed_byte_len,
            payload_read_bytes = bytes.len(),
            "completed exact checkpoint tensor payload read"
        );
        Ok(OwnedTensorPayload {
            logical_name: logical_name.to_owned(),
            shard_id: shard.id,
            absolute_range,
            stored_dtype: indexed.dtype,
            shape: indexed.shape.clone(),
            bytes: bytes.into_boxed_slice(),
        })
    }
}

fn read_payload_exact_at(
    file: &File,
    path: &Path,
    logical_name: &str,
    shard: ShardId,
    start: u64,
    requested: u64,
    bytes: &mut [u8],
) -> Result<(), CheckpointError> {
    let length = bytes.len();
    let mut bytes_read = 0_usize;
    while bytes_read < length {
        let offset = match next_payload_offset(logical_name, start, bytes_read) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        match file.read_at(&mut bytes[bytes_read..], offset) {
            Ok(0) => {
                return Err(CheckpointError::PayloadShortRead {
                    path: path.to_path_buf(),
                    tensor: logical_name.to_owned(),
                    shard,
                    requested,
                    read: bytes_read as u64,
                });
            }
            Ok(read) => {
                bytes_read = match bytes_read.checked_add(read) {
                    Some(value) => value,
                    None => {
                        return Err(CheckpointError::PayloadOffsetOverflow {
                            tensor: logical_name.to_owned(),
                            offset,
                            read: read as u64,
                        });
                    }
                };
            }
            Err(source) if source.kind() == std::io::ErrorKind::Interrupted => {}
            Err(source) => {
                return Err(CheckpointError::PayloadRead {
                    path: path.to_path_buf(),
                    tensor: logical_name.to_owned(),
                    shard,
                    offset,
                    requested,
                    read: bytes_read as u64,
                    source,
                });
            }
        }
    }
    Ok(())
}

fn payload_range_length(logical_name: &str, range: &Range<u64>) -> Result<u64, CheckpointError> {
    match range.end.checked_sub(range.start) {
        Some(value) => Ok(value),
        None => Err(CheckpointError::InvalidPayloadRange {
            tensor: logical_name.to_owned(),
            start: range.start,
            end: range.end,
        }),
    }
}

fn payload_length_to_usize(logical_name: &str, length: u64) -> Result<usize, CheckpointError> {
    match length.try_into() {
        Ok(value) => Ok(value),
        Err(_) => Err(CheckpointError::PayloadLengthConversion {
            tensor: logical_name.to_owned(),
            length,
        }),
    }
}

fn allocate_payload_bytes(logical_name: &str, length: u64) -> Result<Vec<u8>, CheckpointError> {
    let length_usize = match payload_length_to_usize(logical_name, length) {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    let mut bytes = Vec::new();
    if let Err(source) = bytes.try_reserve_exact(length_usize) {
        return Err(CheckpointError::PayloadAllocation {
            tensor: logical_name.to_owned(),
            length,
            source,
        });
    }
    bytes.resize(length_usize, 0);
    Ok(bytes)
}

fn next_payload_offset(
    logical_name: &str,
    start: u64,
    bytes_read: usize,
) -> Result<u64, CheckpointError> {
    let read: u64 = match bytes_read.try_into() {
        Ok(value) => value,
        Err(_) => {
            return Err(CheckpointError::PayloadOffsetOverflow {
                tensor: logical_name.to_owned(),
                offset: start,
                read: u64::MAX,
            });
        }
    };
    match start.checked_add(read) {
        Some(value) => Ok(value),
        None => Err(CheckpointError::PayloadOffsetOverflow {
            tensor: logical_name.to_owned(),
            offset: start,
            read,
        }),
    }
}

fn assemble(
    root: PathBuf,
    parsed_shards: Vec<(ShardInfo, File, u64, BTreeMap<String, HeaderTensor>)>,
    manifest: Option<BTreeMap<String, PathBuf>>,
) -> Result<CheckpointIndex, CheckpointError> {
    let mut selected = BTreeMap::<String, (ShardId, u64, HeaderTensor)>::new();
    let mut seen_tensor_names = BTreeSet::new();
    for (shard, _, payload_start, tensors) in &parsed_shards {
        for (name, tensor) in tensors {
            if !seen_tensor_names.insert(name.clone()) {
                return Err(CheckpointError::DuplicateTensor {
                    tensor: name.clone(),
                });
            }
            let include = match &manifest {
                Some(map) => match map.get(name) {
                    Some(declared) => shard.path == *declared,
                    None => false,
                },
                None => true,
            };
            if include
                && selected
                    .insert(name.clone(), (shard.id, *payload_start, tensor.clone()))
                    .is_some()
            {
                return Err(CheckpointError::DuplicateTensor {
                    tensor: name.clone(),
                });
            }
        }
    }
    if let Some(weight_map) = &manifest {
        for (tensor, declared_shard) in weight_map {
            if !selected.contains_key(tensor) {
                return Err(CheckpointError::ManifestTensorMissing {
                    tensor: tensor.clone(),
                    shard: declared_shard.clone(),
                });
            }
        }
    }
    let mut tensors_by_name = BTreeMap::new();
    let mut tensor_count = 0_u64;
    for (name, (shard, payload_start, tensor)) in selected {
        tensor_count = match next_tensor_count(tensor_count) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        let start = match payload_start.checked_add(tensor.relative_start) {
            Some(value) => value,
            None => {
                return Err(CheckpointError::TensorRangePastEnd {
                    path: root.clone(),
                    tensor: name,
                });
            }
        };
        let end = match payload_start.checked_add(tensor.relative_end) {
            Some(value) => value,
            None => {
                return Err(CheckpointError::TensorRangePastEnd {
                    path: root.clone(),
                    tensor: name,
                });
            }
        };
        let indexed = IndexedTensor {
            name: name.clone(),
            dtype: tensor.dtype,
            shape: tensor.shape,
            location: TensorLocation {
                shard,
                absolute_range: start..end,
            },
        };
        tensors_by_name.insert(name, indexed);
    }
    let mut shards = Vec::with_capacity(parsed_shards.len());
    let mut retained_shards = BTreeMap::new();
    for (shard, file, _, _) in parsed_shards {
        let id = shard.id;
        if retained_shards
            .insert(id, RetainedShard { id, file })
            .is_some()
        {
            return Err(CheckpointError::DuplicateShardDescriptor { shard: id });
        }
        shards.push(shard);
    }
    Ok(CheckpointIndex {
        root,
        shards,
        retained_shards,
        tensors_by_name,
    })
}

fn canonical_file(path: &Path) -> Result<PathBuf, CheckpointError> {
    match std::fs::canonicalize(path) {
        Ok(value) => Ok(value),
        Err(source) => Err(CheckpointError::Io {
            path: path.to_path_buf(),
            source,
        }),
    }
}

fn shard_id_from_index(index: usize) -> Result<ShardId, CheckpointError> {
    match index.try_into() {
        Ok(value) => Ok(ShardId(value)),
        Err(_) => Err(CheckpointError::TooManyShards {
            count: match index.checked_add(1) {
                Some(value) => value,
                None => usize::MAX,
            },
        }),
    }
}

fn next_tensor_count(current: u64) -> Result<u64, CheckpointError> {
    match current.checked_add(1) {
        Some(value) => Ok(value),
        None => Err(CheckpointError::TooManyTensors { count: current }),
    }
}

fn escapes_root(path: &Path) -> bool {
    if path.is_absolute() {
        return true;
    }
    let mut depth = 0_u64;
    for component in path.components() {
        match component {
            Component::Normal(_) => depth = depth.saturating_add(1),
            Component::ParentDir => {
                if depth == 0 {
                    return true;
                }
                depth -= 1;
            }
            Component::CurDir => {}
            Component::RootDir | Component::Prefix(_) => return true,
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use std::ops::Range;

    use super::{
        ShardId, allocate_payload_bytes, next_payload_offset, next_tensor_count,
        payload_length_to_usize, payload_range_length, read_payload_exact_at, shard_id_from_index,
    };
    use crate::CheckpointError;

    /// Linux permits opening a directory read-only but rejects `read_at` on it,
    /// which yields a genuine positioned-read failure without any descriptor
    /// manipulation or unsafe code.
    #[cfg(target_os = "linux")]
    #[test]
    fn positioned_read_failure_preserves_io_source() {
        let directory = match tempfile::tempdir() {
            Ok(value) => value,
            Err(error) => panic!("cannot create temporary directory: {error:?}"),
        };
        let file = match std::fs::File::open(directory.path()) {
            Ok(value) => value,
            Err(error) => panic!("cannot open directory descriptor: {error:?}"),
        };
        let mut bytes = [0_u8; 4];

        let result = read_payload_exact_at(
            &file,
            directory.path(),
            "weight",
            ShardId(3),
            17,
            4,
            &mut bytes,
        );

        match result {
            Ok(()) => panic!("directory read unexpectedly succeeded"),
            Err(CheckpointError::PayloadRead {
                tensor,
                shard,
                offset,
                requested,
                read,
                source,
                ..
            }) => {
                assert_eq!(tensor, "weight");
                assert_eq!(shard, ShardId(3));
                assert_eq!(offset, 17);
                assert_eq!(requested, 4);
                assert_eq!(read, 0);
                assert!(source.raw_os_error().is_some());
            }
            Err(error) => panic!("unexpected error: {error:?}"),
        }
    }

    #[test]
    fn positioned_read_reports_a_truncated_payload_as_a_short_read() {
        let directory = match tempfile::tempdir() {
            Ok(value) => value,
            Err(error) => panic!("cannot create temporary directory: {error:?}"),
        };
        let path = directory.path().join("short.bin");
        match std::fs::write(&path, [1_u8, 2, 3]) {
            Ok(()) => {}
            Err(error) => panic!("cannot write fixture: {error:?}"),
        }
        let file = match std::fs::File::open(&path) {
            Ok(value) => value,
            Err(error) => panic!("cannot open fixture: {error:?}"),
        };
        let mut bytes = [0_u8; 5];

        let result = read_payload_exact_at(&file, &path, "weight", ShardId(0), 0, 5, &mut bytes);

        assert!(matches!(
            result,
            Err(CheckpointError::PayloadShortRead {
                requested: 5,
                read: 3,
                ..
            })
        ));
    }

    #[test]
    fn cardinality_overflow_uses_specific_checkpoint_errors() {
        let shard_result = shard_id_from_index(u32::MAX as usize + 1);
        assert!(matches!(
            shard_result,
            Err(CheckpointError::TooManyShards { .. })
        ));
        assert!(matches!(
            next_tensor_count(u64::MAX),
            Err(CheckpointError::TooManyTensors { count: u64::MAX })
        ));
    }

    #[test]
    fn payload_range_and_offset_arithmetic_is_checked() {
        let invalid_range = Range { start: 9, end: 4 };
        assert!(matches!(
            payload_range_length("weight", &invalid_range),
            Err(CheckpointError::InvalidPayloadRange {
                start: 9,
                end: 4,
                ..
            })
        ));
        assert!(matches!(
            next_payload_offset("weight", u64::MAX, 1),
            Err(CheckpointError::PayloadOffsetOverflow {
                offset: u64::MAX,
                read: 1,
                ..
            })
        ));
    }

    #[cfg(target_pointer_width = "32")]
    #[test]
    fn payload_length_conversion_rejects_unrepresentable_u64() {
        assert!(matches!(
            payload_length_to_usize("weight", u64::MAX),
            Err(CheckpointError::PayloadLengthConversion {
                length: u64::MAX,
                ..
            })
        ));
    }

    #[cfg(target_pointer_width = "64")]
    #[test]
    fn payload_length_conversion_accepts_u64_on_the_supported_platform() {
        assert!(matches!(payload_length_to_usize("weight", 7), Ok(7)));
    }

    #[cfg(target_pointer_width = "64")]
    #[test]
    fn payload_allocation_failure_is_typed() {
        assert!(matches!(
            allocate_payload_bytes("weight", u64::MAX),
            Err(CheckpointError::PayloadAllocation {
                length: u64::MAX,
                ..
            })
        ));
    }
}
