use std::{
    collections::{BTreeMap, BTreeSet},
    path::PathBuf,
};

use super::{
    CheckpointIndex, IndexedTensor, RetainedShard, ShardInfo, TensorLocation, canonical_file,
    shard_id_from_index,
};
use crate::{
    CheckpointError, Gguf, GgufError, GgufView, gguf::resolve_view,
    payload_read::open_direct_descriptor,
};

impl CheckpointIndex {
    /// An index of the tensors that `views` take out of an opened GGUF
    /// checkpoint, under their Atlas names. GGUF tensors no view names are not
    /// indexed. Reads return the bytes in the layout of the view, whatever the
    /// block layout in the file.
    pub fn from_gguf(gguf: Gguf, views: &[GgufView]) -> Result<Self, CheckpointError> {
        let mut tensors_by_name = BTreeMap::new();
        for view in views {
            let tensor = match gguf.tensor(&view.source) {
                Some(value) => value,
                None => {
                    return Err(CheckpointError::Gguf(GgufError::UnknownTensor {
                        tensor: view.source.clone(),
                    }));
                }
            };
            let resolved = match resolve_view(view, tensor) {
                Ok(value) => value,
                Err(error) => return Err(CheckpointError::Gguf(error)),
            };
            let shard = match shard_id_from_index(tensor.part()) {
                Ok(value) => value,
                Err(error) => return Err(error),
            };
            // Inside the tensor, whose range was checked against the file.
            let start = tensor.absolute_range().start + resolved.offset;
            let indexed = IndexedTensor {
                name: view.name.clone(),
                dtype: resolved.dtype,
                shape: resolved.shape,
                location: TensorLocation {
                    shard,
                    absolute_range: start..start + resolved.length,
                },
                encoding: resolved.encoding,
            };
            if tensors_by_name.insert(view.name.clone(), indexed).is_some() {
                return Err(CheckpointError::DuplicateTensor {
                    tensor: view.name.clone(),
                });
            }
        }
        let mut shards = Vec::new();
        let mut retained_shards = BTreeMap::new();
        for (part, (path, file)) in gguf.into_files().enumerate() {
            let id = match shard_id_from_index(part) {
                Ok(value) => value,
                Err(error) => return Err(error),
            };
            let path = match canonical_file(&path) {
                Ok(value) => value,
                Err(error) => return Err(error),
            };
            let direct = open_direct_descriptor(&file);
            retained_shards.insert(id, RetainedShard { id, file, direct });
            shards.push(ShardInfo { id, path });
        }
        let root = match shards.first().and_then(|shard| shard.path.parent()) {
            Some(value) => value.to_path_buf(),
            None => PathBuf::new(),
        };
        Ok(Self {
            root,
            shards,
            retained_shards,
            tensors_by_name,
            absent_tensors: BTreeSet::new(),
        })
    }
}
