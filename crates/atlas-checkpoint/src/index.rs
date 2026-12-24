use std::{
    collections::{BTreeMap, BTreeSet},
    fs::File,
    ops::Range,
    path::{Component, Path, PathBuf},
};

use atlas_core::StoredDType;

use crate::{
    CheckpointError,
    gguf::SourceEncoding,
    manifest::read_weight_map,
    payload_read::open_direct_descriptor,
    safetensors_header::{HeaderTensor, read_header},
};

mod encoded_read;
mod from_gguf;
mod read;
mod read_range;

pub use encoded_read::{SharedPairRequest, TimedPayload};

/// A byte range of one tensor payload and the shape its bytes are read as.
#[derive(Clone, Copy, Debug)]
pub struct PayloadRangeRequest<'a> {
    pub offset: u64,
    pub length: u64,
    pub shape: &'a [u64],
}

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
    encoding: SourceEncoding,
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
    /// Where the stored bytes are. In a GGUF file these can be fewer or more
    /// than the bytes a read of the tensor returns.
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
    direct: Option<File>,
}

pub struct CheckpointIndex {
    root: PathBuf,
    shards: Vec<ShardInfo>,
    retained_shards: BTreeMap<ShardId, RetainedShard>,
    tensors_by_name: BTreeMap<String, IndexedTensor>,
    absent_tensors: BTreeSet<String>,
}

impl CheckpointIndex {
    pub fn open(source: CheckpointSource) -> Result<Self, CheckpointError> {
        Self::open_with_absent(source, |_| false)
    }

    /// [`Self::open`] that accepts a missing shard file when `may_be_absent`
    /// holds for the name of every tensor the manifest places in it. Those
    /// tensors are not indexed; [`Self::absent_tensors`] names them.
    pub fn open_with_absent(
        source: CheckpointSource,
        may_be_absent: impl Fn(&str) -> bool,
    ) -> Result<Self, CheckpointError> {
        match source {
            CheckpointSource::SingleFile(path) => Self::open_single(path),
            CheckpointSource::Manifest(path) => Self::open_manifest(path, may_be_absent),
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
        };
        assemble(
            root,
            vec![(shard, parsed.file, parsed.payload_start, parsed.tensors)],
            None,
        )
    }

    fn open_manifest(
        path: PathBuf,
        may_be_absent: impl Fn(&str) -> bool,
    ) -> Result<Self, CheckpointError> {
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
        for shard_name in shard_names {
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
                Err(CheckpointError::Io { source, .. })
                    if source.kind() == std::io::ErrorKind::NotFound
                        && weight_map.iter().all(|(tensor, shard)| {
                            *shard != shard_name || may_be_absent(tensor)
                        }) =>
                {
                    continue;
                }
                Err(error) => return Err(error),
            };
            canonical_shards.insert(shard_name.clone(), canonical.clone());
            if !canonical.starts_with(&root) && !is_symlink(&joined) {
                return Err(CheckpointError::ShardPathEscape {
                    root: root.clone(),
                    shard: canonical,
                });
            }
            let parsed = match read_header(&canonical) {
                Ok(value) => value,
                Err(error) => return Err(error),
            };
            let id = match shard_id_from_index(parsed_shards.len()) {
                Ok(value) => value,
                Err(error) => return Err(error),
            };
            let shard = ShardInfo {
                id,
                path: canonical,
            };
            parsed_shards.push((shard, parsed.file, parsed.payload_start, parsed.tensors));
        }
        let mut declared_tensors = BTreeMap::new();
        let mut absent_tensors = BTreeSet::new();
        for (tensor, shard_name) in weight_map {
            match canonical_shards.get(&shard_name) {
                Some(value) => {
                    declared_tensors.insert(tensor, value.clone());
                }
                None => {
                    absent_tensors.insert(tensor);
                }
            }
        }
        match assemble(root, parsed_shards, Some(declared_tensors)) {
            Ok(index) => Ok(Self {
                absent_tensors,
                ..index
            }),
            Err(error) => Err(error),
        }
    }

    /// Names of the manifest's tensors whose shard file was accepted as
    /// missing.
    pub fn absent_tensors(&self) -> impl ExactSizeIterator<Item = &str> {
        self.absent_tensors.iter().map(String::as_str)
    }

    #[must_use]
    pub fn root(&self) -> &Path {
        &self.root
    }
    #[must_use]
    pub fn shards(&self) -> &[ShardInfo] {
        &self.shards
    }
    pub fn tensors(&self) -> impl ExactSizeIterator<Item = &IndexedTensor> {
        self.tensors_by_name.values()
    }
    #[must_use]
    pub fn tensor_by_name(&self, name: &str) -> Option<&IndexedTensor> {
        self.tensors_by_name.get(name)
    }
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
            encoding: SourceEncoding::Plain,
        };
        tensors_by_name.insert(name, indexed);
    }
    let mut shards = Vec::with_capacity(parsed_shards.len());
    let mut retained_shards = BTreeMap::new();
    for (shard, file, _, _) in parsed_shards {
        let id = shard.id;
        let direct = open_direct_descriptor(&file);
        if retained_shards
            .insert(id, RetainedShard { id, file, direct })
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
        absent_tensors: BTreeSet::new(),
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

/// True when the in-root path is itself a symlink, which the checkpoint
/// directory owner placed deliberately (e.g. a pack reusing original shards).
fn is_symlink(path: &Path) -> bool {
    match std::fs::symlink_metadata(path) {
        Ok(metadata) => metadata.file_type().is_symlink(),
        Err(_) => false,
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
mod tests;
