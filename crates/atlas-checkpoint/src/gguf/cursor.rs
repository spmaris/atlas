use std::{
    fs::File,
    io::{BufReader, ErrorKind, Read},
    path::Path,
};

use super::GgufError;
use crate::CheckpointError;

/// Header bytes accepted at most, as for SafeTensors headers. Tokenizer
/// arrays make real headers about 6 MB.
const MAX_HEADER_BYTES: u64 = 100_000_000;

/// A forward reader over a GGUF header. It knows how many bytes can still
/// follow, and no length from the file is used before it is checked against
/// that.
pub(super) struct HeaderCursor<'a> {
    reader: BufReader<&'a File>,
    path: &'a Path,
    position: u64,
    end: u64,
}

impl<'a> HeaderCursor<'a> {
    pub(super) fn new(file: &'a File, path: &'a Path, file_length: u64) -> Self {
        Self {
            reader: BufReader::with_capacity(1 << 16, file),
            path,
            position: 0,
            end: file_length.min(MAX_HEADER_BYTES),
        }
    }

    pub(super) const fn position(&self) -> u64 {
        self.position
    }

    fn available(&self) -> u64 {
        self.end - self.position
    }

    fn fill(&mut self, buffer: &mut [u8], what: &'static str) -> Result<(), CheckpointError> {
        let truncated = CheckpointError::Gguf(GgufError::Truncated {
            path: self.path.to_path_buf(),
            what,
            offset: self.position,
        });
        let length = buffer.len() as u64;
        if length > self.available() {
            return Err(truncated);
        }
        match self.reader.read_exact(buffer) {
            Ok(()) => {
                self.position += length;
                Ok(())
            }
            Err(source) if source.kind() == ErrorKind::UnexpectedEof => Err(truncated),
            Err(source) => Err(CheckpointError::Io {
                path: self.path.to_path_buf(),
                source,
            }),
        }
    }

    pub(super) fn bytes<const N: usize>(
        &mut self,
        what: &'static str,
    ) -> Result<[u8; N], CheckpointError> {
        let mut bytes = [0_u8; N];
        match self.fill(&mut bytes, what) {
            Ok(()) => Ok(bytes),
            Err(error) => Err(error),
        }
    }

    pub(super) fn u32(&mut self, what: &'static str) -> Result<u32, CheckpointError> {
        match self.bytes(what) {
            Ok(bytes) => Ok(u32::from_le_bytes(bytes)),
            Err(error) => Err(error),
        }
    }

    pub(super) fn u64(&mut self, what: &'static str) -> Result<u64, CheckpointError> {
        match self.bytes(what) {
            Ok(bytes) => Ok(u64::from_le_bytes(bytes)),
            Err(error) => Err(error),
        }
    }

    /// A count of items that take at least `item_bytes` bytes each. A count
    /// that the rest of the header cannot hold is refused.
    pub(super) fn count(
        &mut self,
        item_bytes: u64,
        what: &'static str,
    ) -> Result<usize, CheckpointError> {
        let offset = self.position;
        let declared = match self.u64(what) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        let fits = declared
            .checked_mul(item_bytes)
            .is_some_and(|bytes| bytes <= self.available());
        match (fits, usize::try_from(declared)) {
            (true, Ok(value)) => Ok(value),
            _ => Err(CheckpointError::Gguf(GgufError::LengthOutOfBounds {
                path: self.path.to_path_buf(),
                what,
                offset,
                declared,
                available: self.available(),
            })),
        }
    }

    pub(super) fn text(&mut self, what: &'static str) -> Result<String, CheckpointError> {
        let offset = self.position;
        let length = match self.count(1, what) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        let mut bytes = vec![0_u8; length];
        match self.fill(&mut bytes, what) {
            Ok(()) => {}
            Err(error) => return Err(error),
        }
        match String::from_utf8(bytes) {
            Ok(value) => Ok(value),
            Err(_) => Err(self.invalid_text(what, offset)),
        }
    }

    /// A key or tensor name: text without NUL.
    pub(super) fn name(&mut self, what: &'static str) -> Result<String, CheckpointError> {
        let offset = self.position;
        match self.text(what) {
            Ok(value) if value.is_empty() || value.contains('\0') => {
                Err(self.invalid_text(what, offset))
            }
            other => other,
        }
    }

    fn invalid_text(&self, what: &'static str, offset: u64) -> CheckpointError {
        CheckpointError::Gguf(GgufError::InvalidText {
            path: self.path.to_path_buf(),
            what,
            offset,
        })
    }
}
