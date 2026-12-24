use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
};

use super::{
    Gguf, GgufError, GgufMetadata, GgufTensor, GgufValue, Part,
    header::{ParsedFile, read_file},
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

pub(super) fn open(path: &Path) -> Result<Gguf, CheckpointError> {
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
        return collect(vec![(path.to_path_buf(), first)]);
    }
    let name = match SplitName::parse(path) {
        Some(value) => value,
        None => {
            return Err(CheckpointError::Gguf(GgufError::SplitName {
                path: path.to_path_buf(),
            }));
        }
    };
    let expected = match split_value(&first.metadata, path, TENSORS_KEY) {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    match check_part(&first.metadata, path, name.number, name.count) {
        Ok(()) => {}
        Err(error) => return Err(error),
    }
    // The count is at most 99999 here: it equals the five digits of the name.
    let mut opened = Some(first);
    let mut parts = Vec::new();
    for number in 1..=count {
        let part_path = name.sibling(path, number);
        let parsed = match opened.take_if(|_| number == name.number) {
            Some(value) => value,
            None => match read_file(&part_path) {
                Ok(value) => value,
                Err(error) => return Err(error),
            },
        };
        match check_part(&parsed.metadata, &part_path, number, name.count) {
            Ok(()) => {}
            Err(error) => return Err(error),
        }
        parts.push((part_path, parsed));
    }
    match collect(parts) {
        Ok(gguf) if gguf.tensors.len() as u64 == expected => Ok(gguf),
        Ok(gguf) => Err(CheckpointError::Gguf(GgufError::SplitTensorCount {
            expected,
            actual: gguf.tensors.len() as u64,
        })),
        Err(error) => Err(error),
    }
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

fn collect(files: Vec<(PathBuf, ParsedFile)>) -> Result<Gguf, CheckpointError> {
    let mut parts = Vec::with_capacity(files.len());
    let mut metadata = None;
    let mut tensors = BTreeMap::new();
    for (part, (path, parsed)) in files.into_iter().enumerate() {
        for (name, tensor) in parsed.tensors {
            let tensor = GgufTensor {
                ggml_type: tensor.ggml_type,
                shape: tensor.shape,
                part,
                absolute_range: tensor.absolute_range,
            };
            if tensors.insert(name.clone(), tensor).is_some() {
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
