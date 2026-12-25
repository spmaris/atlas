use std::{
    collections::BTreeMap,
    io::ErrorKind,
    path::{Path, PathBuf},
};

use super::{
    Gguf, GgufError, GgufMetadata, GgufTensor, GgufValue, Part,
    header::{HeaderTensor, ParsedFile, read_file},
};
use crate::CheckpointError;

const NUMBER_KEY: &str = "split.no";
const COUNT_KEY: &str = "split.count";
const TENSORS_KEY: &str = "split.tensors.count";

/// `<prefix>-NNNNN-of-NNNNN.gguf`, numbered from one.
struct SplitName {
    prefix: String,
    number: u64,
    count: u64,
}

impl SplitName {
    fn parse(path: &Path) -> Option<Self> {
        let stem = path.file_name()?.to_str()?.strip_suffix(".gguf")?;
        let (rest, count) = stem.rsplit_once("-of-")?;
        let (prefix, number) = rest.rsplit_once('-')?;
        let digits = |text: &str| {
            if text.len() == 5 && text.bytes().all(|byte| byte.is_ascii_digit()) {
                text.parse().ok()
            } else {
                None
            }
        };
        Some(Self {
            prefix: prefix.to_owned(),
            number: digits(number)?,
            count: digits(count)?,
        })
    }

    fn sibling(&self, path: &Path, number: u64) -> PathBuf {
        path.with_file_name(format!(
            "{}-{number:05}-of-{:05}.gguf",
            self.prefix, self.count
        ))
    }
}

/// The files of a set and what its first file says about their number.
struct SplitSet {
    files: Vec<(PathBuf, ParsedFile)>,
    /// Tensors in all files; `None` for a file that is not split.
    tensors: Option<u64>,
    /// The first part that is absent.
    absent: Option<PathBuf>,
}

pub(super) fn open(path: &Path, replacement: Option<&Path>) -> Result<Gguf, CheckpointError> {
    let set = match read_set(path, replacement.is_some()) {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    let (expected, absent) = (set.tensors, set.absent);
    let mut gguf = match collect(set.files) {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    if let Some(replacement) = replacement {
        match replace_tensors(&mut gguf, replacement) {
            Ok(()) => {}
            Err(error) => return Err(error),
        }
    }
    let actual = gguf.tensors.len() as u64;
    match (expected, absent, replacement) {
        (Some(expected), Some(path), Some(replacement)) if actual != expected => {
            Err(CheckpointError::Gguf(GgufError::MissingPart {
                path,
                replacement: replacement.to_path_buf(),
            }))
        }
        (Some(expected), ..) if actual != expected => {
            Err(CheckpointError::Gguf(GgufError::SplitTensorCount {
                expected,
                actual,
            }))
        }
        _ => Ok(gguf),
    }
}

fn replace_tensors(gguf: &mut Gguf, path: &Path) -> Result<(), CheckpointError> {
    let parsed = match read_file(path) {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    if parsed.tensors.is_empty() {
        return Err(CheckpointError::Gguf(GgufError::EmptyReplacement {
            path: path.to_path_buf(),
        }));
    }
    let part = gguf.parts.len();
    for (name, tensor) in parsed.tensors {
        gguf.tensors.insert(name, tensor.in_part(part));
    }
    gguf.parts.push(Part {
        path: path.to_path_buf(),
        file: parsed.file,
    });
    Ok(())
}

/// Reads every file of the set of `path`. With `may_lack_parts`, files that do
/// not exist are left out.
fn read_set(path: &Path, may_lack_parts: bool) -> Result<SplitSet, CheckpointError> {
    let first = match read_file(path) {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    let count = match first.metadata.get(COUNT_KEY) {
        None => 1,
        Some(_) => match split_value(&first.metadata, path, COUNT_KEY) {
            Ok(value) => value,
            Err(error) => return Err(error),
        },
    };
    if count <= 1 {
        return Ok(SplitSet {
            files: vec![(path.to_path_buf(), first)],
            tensors: None,
            absent: None,
        });
    }
    let name = match SplitName::parse(path) {
        Some(value) => value,
        None => {
            return Err(CheckpointError::Gguf(GgufError::SplitName {
                path: path.to_path_buf(),
            }));
        }
    };
    let tensors = match split_value(&first.metadata, path, TENSORS_KEY) {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    match check_part(&first.metadata, path, name.number, name.count) {
        Ok(()) => {}
        Err(error) => return Err(error),
    }
    // The count is at most 99999 here: it equals the five digits of the name.
    let mut opened = Some(first);
    let mut files = Vec::new();
    let mut absent = None;
    for number in 1..=count {
        let part_path = name.sibling(path, number);
        let parsed = match opened.take_if(|_| number == name.number) {
            Some(value) => value,
            None => match read_file(&part_path) {
                Ok(value) => value,
                Err(CheckpointError::Io { source, .. })
                    if may_lack_parts && source.kind() == ErrorKind::NotFound =>
                {
                    absent.get_or_insert(part_path);
                    continue;
                }
                Err(error) => return Err(error),
            },
        };
        if !is_lone_file_of(&parsed.metadata, tensors) {
            match check_part(&parsed.metadata, &part_path, number, name.count) {
                Ok(()) => {}
                Err(error) => return Err(error),
            }
        }
        files.push((part_path, parsed));
    }
    Ok(SplitSet {
        files,
        tensors: Some(tensors),
        absent,
    })
}

/// Whether a file calls itself the only part, but of a set of `tensors`
/// tensors. Tables that are published apart from their set say so; under the
/// name of a part such a file stands for that part.
fn is_lone_file_of(metadata: &GgufMetadata, tensors: u64) -> bool {
    let value = |key| metadata.get(key).and_then(GgufValue::as_u64);
    value(NUMBER_KEY) == Some(0)
        && value(COUNT_KEY) == Some(1)
        && value(TENSORS_KEY) == Some(tensors)
}

fn split_value(
    metadata: &GgufMetadata,
    path: &Path,
    key: &'static str,
) -> Result<u64, CheckpointError> {
    match metadata.get(key).and_then(GgufValue::as_u64) {
        Some(value) => Ok(value),
        None => Err(CheckpointError::Gguf(GgufError::SplitMetadata {
            path: path.to_path_buf(),
            key,
        })),
    }
}

fn check_part(
    metadata: &GgufMetadata,
    path: &Path,
    named: u64,
    expected: u64,
) -> Result<(), CheckpointError> {
    let index = match split_value(metadata, path, NUMBER_KEY) {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    let count = match split_value(metadata, path, COUNT_KEY) {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    let number = index.saturating_add(1);
    if number == named && count == expected {
        return Ok(());
    }
    Err(CheckpointError::Gguf(GgufError::SplitMismatch {
        path: path.to_path_buf(),
        number,
        count,
        named,
        expected,
    }))
}

impl HeaderTensor {
    fn in_part(self, part: usize) -> GgufTensor {
        GgufTensor {
            ggml_type: self.ggml_type,
            shape: self.shape,
            part,
            absolute_range: self.absolute_range,
        }
    }
}

fn collect(files: Vec<(PathBuf, ParsedFile)>) -> Result<Gguf, CheckpointError> {
    let mut parts = Vec::with_capacity(files.len());
    let mut metadata = None;
    let mut tensors = BTreeMap::new();
    for (part, (path, parsed)) in files.into_iter().enumerate() {
        for (name, tensor) in parsed.tensors {
            if tensors.insert(name.clone(), tensor.in_part(part)).is_some() {
                return Err(CheckpointError::DuplicateTensor { tensor: name });
            }
        }
        metadata.get_or_insert(parsed.metadata);
        parts.push(Part {
            path,
            file: parsed.file,
        });
    }
    Ok(Gguf {
        parts,
        metadata: metadata.unwrap_or_default(),
        tensors,
    })
}
