//! A direct (`O_DIRECT`) read bypasses the page cache but needs the memory
//! address, file offset and length all page-aligned. A payload is therefore
//! read as its aligned superset `[floor(start), ceil(end))` into the page
//! aligned window of a [`PayloadBuffer`]; the tensor bytes sit `data_offset`
//! bytes into the window. Whenever direct I/O is unavailable or refused, the
//! same window is filled through the buffered descriptor instead, so the
//! bytes returned never depend on the path taken.

use std::{
    fs::File,
    os::{
        fd::AsRawFd,
        unix::fs::{FileExt, OpenOptionsExt},
    },
    path::Path,
};

use crate::{
    CheckpointError, ShardId,
    payload_buffer::{PAYLOAD_PAGE_BYTES, PayloadBuffer, payload_length_to_usize},
};

/// The descriptor is reopened through `/proc/self/fd/<fd>`, which names the
/// open file itself rather than its pathname, so the shard pathname is never
/// resolved a second time. Any failure, such as a filesystem that
/// refuses `O_DIRECT`, yields `None` and reads stay buffered.
pub(crate) fn open_direct_descriptor(file: &File) -> Option<File> {
    let path = format!("/proc/self/fd/{}", file.as_raw_fd());
    File::options()
        .read(true)
        .custom_flags(libc::O_DIRECT)
        .open(path)
        .ok()
}

pub(crate) struct ShardFiles<'a> {
    pub(crate) buffered: &'a File,
    pub(crate) direct: Option<&'a File>,
    /// Diagnostics only: reads never resolve this pathname.
    pub(crate) path: &'a Path,
    pub(crate) shard: ShardId,
}

pub(crate) struct PayloadSpan {
    pub(crate) data_offset: usize,
    pub(crate) window_len: usize,
}

impl PayloadSpan {
    pub(crate) fn new(
        logical_name: &str,
        start: u64,
        length: u64,
    ) -> Result<Self, CheckpointError> {
        let page = PAYLOAD_PAGE_BYTES as u64;
        let end = match start.checked_add(length) {
            Some(value) => value,
            None => {
                return Err(CheckpointError::PayloadOffsetOverflow {
                    tensor: logical_name.to_owned(),
                    offset: start,
                    read: length,
                });
            }
        };
        let data_offset = start % page;
        let aligned_end = match end.checked_add(page - 1) {
            Some(value) => value / page * page,
            None => {
                return Err(CheckpointError::PayloadOffsetOverflow {
                    tensor: logical_name.to_owned(),
                    offset: start,
                    read: length,
                });
            }
        };
        let window_len =
            match payload_length_to_usize(logical_name, aligned_end - (start - data_offset)) {
                Ok(value) => value,
                Err(error) => return Err(error),
            };
        Ok(Self {
            data_offset: data_offset as usize,
            window_len,
        })
    }
}

/// The buffer must hold `span.window_len` bytes. An unaligned buffer takes the
/// payload at offset zero through buffered reads only.
pub(crate) fn read_payload_into(
    files: &ShardFiles<'_>,
    logical_name: &str,
    start: u64,
    length: u64,
    span: &PayloadSpan,
    buffer: &mut PayloadBuffer,
) -> Result<usize, CheckpointError> {
    let length_usize = match payload_length_to_usize(logical_name, length) {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    let aligned = buffer.is_aligned();
    let data_offset = if aligned { span.data_offset } else { 0 };
    let origin = start - data_offset as u64;
    let need_end = data_offset + length_usize;
    if length_usize == 0 {
        return Ok(data_offset);
    }
    let direct = if aligned { files.direct } else { None };
    let window_end = need_end
        .next_multiple_of(PAYLOAD_PAGE_BYTES)
        .min(buffer.capacity());
    match read_window(
        files,
        direct,
        logical_name,
        length,
        origin,
        data_offset,
        &mut buffer.window_mut()[..window_end],
        need_end,
    ) {
        Ok(()) => Ok(data_offset),
        Err(error) => Err(error),
    }
}

/// Direct reads cover the page-rounded tail of the window and may stop short
/// at the end of the file once every needed byte has arrived. A direct read
/// that leaves the position unaligned, or that the filesystem refuses with
/// `InvalidInput`, hands the remainder to the buffered descriptor.
#[allow(
    clippy::too_many_arguments,
    reason = "one read loop shared by both descriptors"
)]
fn read_window(
    files: &ShardFiles<'_>,
    mut direct: Option<&File>,
    logical_name: &str,
    requested: u64,
    origin: u64,
    data_offset: usize,
    window: &mut [u8],
    need_end: usize,
) -> Result<(), CheckpointError> {
    // Buffered reads need only the tensor bytes; the page-aligned prefix is
    // read solely as part of a direct read.
    let mut position = if direct.is_some() { 0 } else { data_offset };
    while position < need_end {
        let offset = match next_payload_offset(logical_name, origin, position) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        let direct_now = if position % PAYLOAD_PAGE_BYTES == 0 {
            direct
        } else {
            None
        };
        let result = match direct_now {
            Some(file) => file.read_at(&mut window[position..], offset),
            None => files
                .buffered
                .read_at(&mut window[position..need_end], offset),
        };
        let tensor_bytes_read = position.saturating_sub(data_offset) as u64;
        match result {
            Ok(0) => {
                return Err(CheckpointError::PayloadShortRead {
                    path: files.path.to_path_buf(),
                    tensor: logical_name.to_owned(),
                    shard: files.shard,
                    requested,
                    read: tensor_bytes_read,
                });
            }
            Ok(read) => {
                position = match position.checked_add(read) {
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
            Err(source)
                if direct_now.is_some() && source.kind() == std::io::ErrorKind::InvalidInput =>
            {
                direct = None;
                position = position.max(data_offset);
            }
            Err(source) => {
                return Err(CheckpointError::PayloadRead {
                    path: files.path.to_path_buf(),
                    tensor: logical_name.to_owned(),
                    shard: files.shard,
                    offset,
                    requested,
                    read: tensor_bytes_read,
                    source,
                });
            }
        }
    }
    Ok(())
}

pub(crate) fn next_payload_offset(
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
