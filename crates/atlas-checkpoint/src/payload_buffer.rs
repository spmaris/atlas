use std::time::Instant;

use crate::CheckpointError;

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct PayloadReadTiming {
    pub allocation_nanoseconds: u128,
    pub read_nanoseconds: u128,
}

pub(crate) fn payload_length_to_usize(
    logical_name: &str,
    length: u64,
) -> Result<usize, CheckpointError> {
    match length.try_into() {
        Ok(value) => Ok(value),
        Err(_) => Err(CheckpointError::PayloadLengthConversion {
            tensor: logical_name.to_owned(),
            length,
        }),
    }
}

pub(crate) fn allocate_payload_bytes(
    logical_name: &str,
    length: u64,
) -> Result<Vec<u8>, CheckpointError> {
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

pub(crate) fn allocate_payload_bytes_timed(
    logical_name: &str,
    length: u64,
    timing: &mut PayloadReadTiming,
) -> Result<Vec<u8>, CheckpointError> {
    let started = Instant::now();
    let result = allocate_payload_bytes(logical_name, length);
    timing.allocation_nanoseconds = started.elapsed().as_nanos();
    result
}
