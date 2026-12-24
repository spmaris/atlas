use std::borrow::Cow;

use thiserror::Error;

use crate::{PackedTensorLayout, Q8_BLOCK_COLUMNS, StoredDType, TensorSpec, WeightGroupMember};

#[derive(Clone, Copy, Debug, Eq, Error, PartialEq)]
pub enum MemberError {
    #[error("slice member needs a tensor of rank 1 or more, found rank {rank}")]
    SliceRankTooLow { rank: usize },
    #[error("slice index {index} is outside the leading axis of extent {extent}")]
    SliceIndexOutOfRange { index: u64, extent: u64 },
    #[error("a slice member cannot slice a packed tensor along its packed leading axis")]
    SlicePackedLeadingAxis,
    #[error("a slice does not start and end on a byte boundary")]
    SliceNotByteAligned,
    #[error("a row of a block-scaled tensor does not hold whole 32-column blocks")]
    PartialBlockRow,
    #[error("member byte arithmetic overflowed")]
    ByteLengthOverflow,
}

/// A member resolved against its tensor: the shape and dtype the consumers
/// see, and where its bytes sit in the tensor payload. A whole-tensor member
/// is the tensor itself at offset zero.
#[derive(Clone, Debug)]
pub struct MemberView<'a> {
    spec: Cow<'a, TensorSpec>,
    byte_offset: u64,
    byte_len: u64,
    tensor_byte_len: u64,
}

impl MemberView<'_> {
    /// The tensor spec as the member's consumers see it: the stored tensor
    /// for a whole member, the tensor without its leading axis for a slice.
    #[must_use]
    pub fn spec(&self) -> &TensorSpec {
        &self.spec
    }
    #[must_use]
    pub fn shape(&self) -> &[u64] {
        self.spec.shape()
    }
    #[must_use]
    pub const fn byte_offset(&self) -> u64 {
        self.byte_offset
    }
    #[must_use]
    pub const fn byte_len(&self) -> u64 {
        self.byte_len
    }
    /// Payload bytes of the whole stored tensor the member lives in.
    #[must_use]
    pub const fn tensor_byte_len(&self) -> u64 {
        self.tensor_byte_len
    }
}

/// Bits of a dense row-major tensor of `shape`.
fn bits_of(shape: &[u64], dtype: StoredDType) -> Result<u64, MemberError> {
    let mut elements = 1_u64;
    for dimension in shape {
        elements = match elements.checked_mul(*dimension) {
            Some(value) => value,
            None => return Err(MemberError::ByteLengthOverflow),
        };
    }
    if dtype == StoredDType::Q8Block32
        && !shape
            .last()
            .is_some_and(|columns| columns.is_multiple_of(Q8_BLOCK_COLUMNS))
    {
        return Err(MemberError::PartialBlockRow);
    }
    match dtype.storage_bits(elements) {
        Some(value) => Ok(value),
        None => Err(MemberError::ByteLengthOverflow),
    }
}

fn whole_byte_len(bits: u64) -> u64 {
    bits / 8 + u64::from(!bits.is_multiple_of(8))
}

impl WeightGroupMember {
    /// The single place that turns a member and its tensor into an effective
    /// view; validators and the runtime never recompute offsets or lengths.
    pub fn resolve<'a>(&self, tensor: &'a TensorSpec) -> Result<MemberView<'a>, MemberError> {
        let tensor_bits = match bits_of(tensor.shape(), tensor.stored_dtype()) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        let tensor_byte_len = whole_byte_len(tensor_bits);
        let index = match self.leading_index() {
            Some(value) => value,
            None => {
                return Ok(MemberView {
                    spec: Cow::Borrowed(tensor),
                    byte_offset: 0,
                    byte_len: tensor_byte_len,
                    tensor_byte_len,
                });
            }
        };
        let (extent, inner) = match tensor.shape().split_first() {
            Some((extent, inner)) => (*extent, inner),
            None => {
                return Err(MemberError::SliceRankTooLow { rank: 0 });
            }
        };
        let packed_layout = match tensor.packed_layout() {
            Some(layout) if layout.packed_axis() == 0 => {
                return Err(MemberError::SlicePackedLeadingAxis);
            }
            Some(layout) => Some(PackedTensorLayout::new(
                layout.logical_element_kind(),
                layout.logical_shape().get(1..).unwrap_or_default().to_vec(),
                layout.packed_axis() - 1,
                layout.elements_per_storage_element(),
                layout.element_order(),
            )),
            None => None,
        };
        if index >= extent {
            return Err(MemberError::SliceIndexOutOfRange { index, extent });
        }
        let inner_bits = match bits_of(inner, tensor.stored_dtype()) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        if !inner_bits.is_multiple_of(8) {
            return Err(MemberError::SliceNotByteAligned);
        }
        let byte_len = inner_bits / 8;
        let byte_offset = match byte_len.checked_mul(index) {
            Some(value) => value,
            None => return Err(MemberError::ByteLengthOverflow),
        };
        // A rank-1 tensor slices to one element, kept as shape `[1]`.
        let inner_shape = if inner.is_empty() {
            vec![1]
        } else {
            inner.to_vec()
        };
        let spec = match packed_layout {
            Some(layout) => TensorSpec::new_packed(
                tensor.id(),
                tensor.name(),
                inner_shape,
                tensor.stored_dtype(),
                tensor.quantization().cloned(),
                layout,
            ),
            None => TensorSpec::new(
                tensor.id(),
                tensor.name(),
                inner_shape,
                tensor.stored_dtype(),
                tensor.quantization().cloned(),
            ),
        };
        Ok(MemberView {
            spec: Cow::Owned(spec),
            byte_offset,
            byte_len,
            tensor_byte_len,
        })
    }

    /// The effective spec of this member, or `None` if the tensor is missing
    /// or the member does not resolve against it (plan construction refuses
    /// such members before any validator runs).
    pub fn effective_spec<'a>(
        &self,
        tensors: &'a std::collections::BTreeMap<crate::TensorId, TensorSpec>,
    ) -> Option<Cow<'a, TensorSpec>> {
        let tensor = match tensors.get(&self.tensor()) {
            Some(value) => value,
            None => return None,
        };
        match self.resolve(tensor) {
            Ok(view) => Some(view.spec),
            Err(_) => None,
        }
    }
}
