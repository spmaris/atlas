//! GGUF files: header, metadata, tensor directory and split sets.
//!
//! This module knows the container and the block layouts, not the models. A
//! model adapter says which GGUF tensor serves which Atlas tensor with a list
//! of [`GgufView`]s, and `CheckpointIndex::from_gguf` turns both into the same
//! index that SafeTensors checkpoints have.

mod cursor;
mod error;
mod ggml_type;
mod header;
mod split;
mod value;
mod view;

use std::{
    collections::BTreeMap,
    fs::File,
    ops::Range,
    path::{Path, PathBuf},
};

pub use error::GgufError;
pub use ggml_type::GgmlType;
pub use value::{GgufMetadata, GgufValue};
pub use view::{GgufLayout, GgufView};

pub(crate) use view::{SourceEncoding, resolve_view};

use crate::CheckpointError;

/// One tensor of the directory, under its GGUF name.
#[derive(Clone, Debug)]
pub struct GgufTensor {
    ggml_type: GgmlType,
    shape: Vec<u64>,
    part: usize,
    absolute_range: Range<u64>,
}

impl GgufTensor {
    #[must_use]
    pub const fn ggml_type(&self) -> GgmlType {
        self.ggml_type
    }

    /// Row-major shape: the reverse of the order ggml prints, so the last
    /// dimension is the one that is contiguous in the file.
    #[must_use]
    pub fn shape(&self) -> &[u64] {
        &self.shape
    }

    /// Position of the tensor's file in [`Gguf::paths`].
    #[must_use]
    pub const fn part(&self) -> usize {
        self.part
    }

    /// The tensor's bytes in its file.
    #[must_use]
    pub const fn absolute_range(&self) -> &Range<u64> {
        &self.absolute_range
    }
}

struct Part {
    path: PathBuf,
    file: File,
}

/// An opened GGUF checkpoint: one file, or every part of a split set.
pub struct Gguf {
    parts: Vec<Part>,
    metadata: GgufMetadata,
    tensors: BTreeMap<String, GgufTensor>,
}

impl Gguf {
    /// Opens the file at `path`. If it is any part of a split set, all parts
    /// are opened from the same directory and checked against each other.
    pub fn open(path: &Path) -> Result<Self, CheckpointError> {
        split::open(path, None)
    }

    /// [`Self::open`] with the tensors of the file at `replacement` in place of
    /// those of the same names. Parts of the set may be absent if they hold
    /// nothing but replaced tensors.
    pub fn open_with_replacement(path: &Path, replacement: &Path) -> Result<Self, CheckpointError> {
        split::open(path, Some(replacement))
    }

    /// The metadata of the first part, which is where writers put it.
    #[must_use]
    pub const fn metadata(&self) -> &GgufMetadata {
        &self.metadata
    }

    pub fn tensors(&self) -> impl ExactSizeIterator<Item = (&str, &GgufTensor)> {
        self.tensors
            .iter()
            .map(|(name, tensor)| (name.as_str(), tensor))
    }

    #[must_use]
    pub fn tensor(&self, name: &str) -> Option<&GgufTensor> {
        self.tensors.get(name)
    }

    /// The file that holds the tensor `name`.
    #[must_use]
    pub fn tensor_path(&self, name: &str) -> Option<&Path> {
        self.tensors
            .get(name)
            .and_then(|tensor| self.parts.get(tensor.part))
            .map(|part| part.path.as_path())
    }

    /// The opened files in part order, a replacement last.
    pub fn paths(&self) -> impl ExactSizeIterator<Item = &Path> {
        self.parts.iter().map(|part| part.path.as_path())
    }

    pub(crate) fn into_files(self) -> impl Iterator<Item = (PathBuf, File)> {
        self.parts.into_iter().map(|part| (part.path, part.file))
    }
}
