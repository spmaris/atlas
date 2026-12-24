use atlas_core::{StoredDType, TokenId};

use crate::{
    BackendError, DeviceAllocation, DeviceMemoryBackend, device_memory::checked_span_end,
    linear::stored_row_bytes,
};

pub struct DeviceAllocationView<'a, A: DeviceAllocation> {
    allocation: &'a A,
    offset: u64,
    length: u64,
}

impl<'a, A: DeviceAllocation> DeviceAllocationView<'a, A> {
    pub fn new(allocation: &'a A, offset: u64, length: u64) -> Result<Self, BackendError> {
        if allocation.is_released() {
            return Err(BackendError::AllocationAlreadyReleased {
                device: allocation.device_id(),
            });
        }
        match checked_span_end(offset, length, allocation.byte_len()) {
            Ok(_) => Ok(Self {
                allocation,
                offset,
                length,
            }),
            Err(error) => Err(error),
        }
    }

    #[must_use]
    pub fn device_id(&self) -> crate::DeviceId {
        self.allocation.device_id()
    }

    #[must_use]
    pub const fn offset(&self) -> u64 {
        self.offset
    }

    #[must_use]
    pub const fn length(&self) -> u64 {
        self.length
    }

    pub const fn allocation(&self) -> &'a A {
        self.allocation
    }

    /// A second view of the same span, for passing the view on more than once.
    #[must_use]
    pub const fn reborrow(&self) -> DeviceAllocationView<'a, A> {
        DeviceAllocationView {
            allocation: self.allocation,
            offset: self.offset,
            length: self.length,
        }
    }
}

pub struct DeviceAllocationViewMut<'a, A: DeviceAllocation> {
    allocation: &'a mut A,
    offset: u64,
    length: u64,
}

impl<'a, A: DeviceAllocation> DeviceAllocationViewMut<'a, A> {
    pub fn new(allocation: &'a mut A, offset: u64, length: u64) -> Result<Self, BackendError> {
        if allocation.is_released() {
            return Err(BackendError::AllocationAlreadyReleased {
                device: allocation.device_id(),
            });
        }
        match checked_span_end(offset, length, allocation.byte_len()) {
            Ok(_) => Ok(Self {
                allocation,
                offset,
                length,
            }),
            Err(error) => Err(error),
        }
    }

    #[must_use]
    pub fn device_id(&self) -> crate::DeviceId {
        self.allocation.device_id()
    }

    #[must_use]
    pub const fn offset(&self) -> u64 {
        self.offset
    }

    #[must_use]
    pub const fn length(&self) -> u64 {
        self.length
    }

    pub const fn allocation_mut(&mut self) -> &mut A {
        self.allocation
    }

    /// The same span as a read-only view, for reading what this view was just written with.
    #[must_use]
    pub const fn as_view(&self) -> DeviceAllocationView<'_, A> {
        DeviceAllocationView {
            allocation: &*self.allocation,
            offset: self.offset,
            length: self.length,
        }
    }

    /// The same span, borrowed for a shorter lifetime so this view can be used again afterwards.
    pub const fn reborrow(&mut self) -> DeviceAllocationViewMut<'_, A> {
        DeviceAllocationViewMut {
            allocation: &mut *self.allocation,
            offset: self.offset,
            length: self.length,
        }
    }
}

pub trait EmbeddingExecutionBackend: DeviceMemoryBackend {
    fn execute_embedding_to_f32(
        &mut self,
        weights: DeviceAllocationView<'_, Self::Allocation>,
        shape: &[u64],
        stored_dtype: StoredDType,
        token: TokenId,
        output: DeviceAllocationViewMut<'_, Self::Allocation>,
    ) -> Result<(), BackendError>;
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum EmbeddingExecutionOperation {
    Execute,
    Synchronize,
}

pub struct EmbeddingGeometry {
    pub row_offset: u64,
    pub row_bytes: u64,
    pub output_bytes: u64,
}

pub fn validate_embedding_geometry<A: DeviceAllocation>(
    device: crate::DeviceId,
    weights: &DeviceAllocationView<'_, A>,
    shape: &[u64],
    stored_dtype: StoredDType,
    token: TokenId,
    output: &DeviceAllocationViewMut<'_, A>,
) -> Result<EmbeddingGeometry, BackendError> {
    if weights.device_id() != device {
        return Err(BackendError::AllocationDeviceMismatch {
            expected: device,
            actual: weights.device_id(),
        });
    }
    if output.device_id() != device {
        return Err(BackendError::AllocationDeviceMismatch {
            expected: device,
            actual: output.device_id(),
        });
    }
    if shape.len() != 2 {
        return Err(BackendError::EmbeddingRankMismatch {
            actual: shape.len(),
        });
    }
    let alignment = match stored_dtype {
        StoredDType::F32 => 4_u64,
        StoredDType::Bf16 | StoredDType::Q8Block32 => 2_u64,
        _ => return Err(BackendError::UnsupportedEmbeddingDType { stored_dtype }),
    };
    let vocabulary = shape[0];
    let hidden_size = shape[1];
    if vocabulary == 0 {
        return Err(BackendError::EmbeddingZeroDimension {
            dimension: "vocabulary",
        });
    }
    if hidden_size == 0 {
        return Err(BackendError::EmbeddingZeroDimension {
            dimension: "hidden_size",
        });
    }
    if !weights.offset().is_multiple_of(alignment) {
        return Err(BackendError::EmbeddingSpanMisaligned {
            span: "weights",
            offset: weights.offset(),
            alignment,
        });
    }
    if !output.offset().is_multiple_of(4) {
        return Err(BackendError::EmbeddingSpanMisaligned {
            span: "output",
            offset: output.offset(),
            alignment: 4,
        });
    }
    if token.value() >= vocabulary {
        return Err(BackendError::EmbeddingTokenOutOfBounds { token, vocabulary });
    }
    let row_bytes = match stored_row_bytes(stored_dtype, hidden_size) {
        Ok(value) => value,
        Err(BackendError::LinearGeometryOverflow) => {
            return Err(BackendError::EmbeddingGeometryOverflow);
        }
        Err(error) => return Err(error),
    };
    let required_input = match vocabulary.checked_mul(row_bytes) {
        Some(value) => value,
        None => return Err(BackendError::EmbeddingGeometryOverflow),
    };
    if weights.length() != required_input {
        return Err(BackendError::EmbeddingInputByteLengthMismatch {
            expected: required_input,
            actual: weights.length(),
        });
    }
    let row_offset = match token.value().checked_mul(row_bytes) {
        Some(value) => value,
        None => return Err(BackendError::EmbeddingGeometryOverflow),
    };
    let output_bytes = match hidden_size.checked_mul(4) {
        Some(value) => value,
        None => return Err(BackendError::EmbeddingGeometryOverflow),
    };
    if output.length() != output_bytes {
        return Err(BackendError::EmbeddingOutputByteLengthMismatch {
            expected: output_bytes,
            actual: output.length(),
        });
    }
    Ok(EmbeddingGeometry {
        row_offset,
        row_bytes,
        output_bytes,
    })
}

/// Checks a batch of table rows against its outputs and returns the bytes of
/// one row and of one converted row: `rows` holds one row per output back to
/// back, and every output takes `copies` converted rows.
pub fn validate_embedding_rows_geometry<A: DeviceAllocation>(
    device: crate::DeviceId,
    rows: &DeviceAllocationView<'_, A>,
    hidden_size: u64,
    stored_dtype: StoredDType,
    copies: u64,
    outputs: &[DeviceAllocationViewMut<'_, A>],
) -> Result<(u64, u64), BackendError> {
    if rows.device_id() != device {
        return Err(BackendError::AllocationDeviceMismatch {
            expected: device,
            actual: rows.device_id(),
        });
    }
    let element_bytes = match stored_dtype {
        StoredDType::F32 => 4_u64,
        StoredDType::Bf16 => 2_u64,
        _ => return Err(BackendError::UnsupportedEmbeddingDType { stored_dtype }),
    };
    for (dimension, size) in [
        ("hidden_size", hidden_size),
        ("copies", copies),
        ("rows", outputs.len() as u64),
    ] {
        if size == 0 {
            return Err(BackendError::EmbeddingZeroDimension { dimension });
        }
    }
    if !rows.offset().is_multiple_of(element_bytes) {
        return Err(BackendError::EmbeddingSpanMisaligned {
            span: "weights",
            offset: rows.offset(),
            alignment: element_bytes,
        });
    }
    let row_bytes = match hidden_size.checked_mul(element_bytes) {
        Some(value) => value,
        None => return Err(BackendError::EmbeddingGeometryOverflow),
    };
    let required_input = match row_bytes.checked_mul(outputs.len() as u64) {
        Some(value) => value,
        None => return Err(BackendError::EmbeddingGeometryOverflow),
    };
    if rows.length() != required_input {
        return Err(BackendError::EmbeddingInputByteLengthMismatch {
            expected: required_input,
            actual: rows.length(),
        });
    }
    let slot_bytes = match hidden_size.checked_mul(4) {
        Some(value) => value,
        None => return Err(BackendError::EmbeddingGeometryOverflow),
    };
    let output_bytes = match slot_bytes.checked_mul(copies) {
        Some(value) => value,
        None => return Err(BackendError::EmbeddingGeometryOverflow),
    };
    for output in outputs {
        if output.device_id() != device {
            return Err(BackendError::AllocationDeviceMismatch {
                expected: device,
                actual: output.device_id(),
            });
        }
        if !output.offset().is_multiple_of(4) {
            return Err(BackendError::EmbeddingSpanMisaligned {
                span: "output",
                offset: output.offset(),
                alignment: 4,
            });
        }
        if output.length() != output_bytes {
            return Err(BackendError::EmbeddingOutputByteLengthMismatch {
                expected: output_bytes,
                actual: output.length(),
            });
        }
    }
    Ok((row_bytes, slot_bytes))
}
