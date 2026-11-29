use crate::{StoredDType, TensorId, TensorSpec};
use thiserror::Error;

pub const BLOCK_SCALED_FP8_BLOCK_EDGE: u32 = 128;

#[derive(Clone, Debug, Eq, Error, PartialEq)]
pub enum BlockScaledFp8Error {
    #[error("block-scaled FP8 weight must be stored as F8E4M3, not {dtype:?}")]
    WeightDType { dtype: StoredDType },
    #[error("block-scaled FP8 scale must be stored as F8E8M0, not {dtype:?}")]
    ScaleDType { dtype: StoredDType },
    #[error("block-scaled FP8 weight must be an unpacked tensor")]
    PackedWeight,
    #[error("block-scaled FP8 weight must have a nonzero rank-2 shape")]
    WeightShape,
    #[error("block-scaled FP8 weight has no quantization metadata")]
    MissingQuantization,
    #[error("block-scaled FP8 block {block:?} is not the supported 128x128")]
    UnsupportedBlock { block: [u32; 2] },
    #[error("weight declares scale {declared:?} but the supplied scale tensor is {actual:?}")]
    ScaleLinkMismatch {
        declared: Option<TensorId>,
        actual: TensorId,
    },
    #[error("block-scaled FP8 scale has shape {actual:?}, expected {expected:?}")]
    ScaleShape {
        expected: [u64; 2],
        actual: Vec<u64>,
    },
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct BlockScaledFp8Pair {
    weight: TensorId,
    scale: TensorId,
    out_features: u64,
    in_features: u64,
}

impl BlockScaledFp8Pair {
    pub fn new(weight: &TensorSpec, scale: &TensorSpec) -> Result<Self, BlockScaledFp8Error> {
        if weight.stored_dtype() != StoredDType::F8E4M3 {
            return Err(BlockScaledFp8Error::WeightDType {
                dtype: weight.stored_dtype(),
            });
        }
        if weight.packed_layout().is_some() {
            return Err(BlockScaledFp8Error::PackedWeight);
        }
        let (out_features, in_features) = match weight.shape() {
            [out, input] if *out != 0 && *input != 0 => (*out, *input),
            _ => return Err(BlockScaledFp8Error::WeightShape),
        };
        let quantization = match weight.quantization() {
            Some(value) => value,
            None => return Err(BlockScaledFp8Error::MissingQuantization),
        };
        let edge = BLOCK_SCALED_FP8_BLOCK_EDGE;
        if quantization.block_size() != [edge, edge] {
            return Err(BlockScaledFp8Error::UnsupportedBlock {
                block: quantization.block_size(),
            });
        }
        if quantization.scale() != Some(scale.id()) {
            return Err(BlockScaledFp8Error::ScaleLinkMismatch {
                declared: quantization.scale(),
                actual: scale.id(),
            });
        }
        if scale.stored_dtype() != StoredDType::F8E8M0 {
            return Err(BlockScaledFp8Error::ScaleDType {
                dtype: scale.stored_dtype(),
            });
        }
        let edge = u64::from(edge);
        let expected = [out_features.div_ceil(edge), in_features.div_ceil(edge)];
        if scale.shape() != expected {
            return Err(BlockScaledFp8Error::ScaleShape {
                expected,
                actual: scale.shape().to_vec(),
            });
        }
        Ok(Self {
            weight: weight.id(),
            scale: scale.id(),
            out_features,
            in_features,
        })
    }

    #[must_use]
    pub const fn weight(&self) -> TensorId {
        self.weight
    }

    #[must_use]
    pub const fn scale(&self) -> TensorId {
        self.scale
    }

    #[must_use]
    pub const fn out_features(&self) -> u64 {
        self.out_features
    }

    #[must_use]
    pub const fn in_features(&self) -> u64 {
        self.in_features
    }

    #[must_use]
    pub const fn scale_shape(&self) -> [u64; 2] {
        let edge = BLOCK_SCALED_FP8_BLOCK_EDGE as u64;
        [
            self.out_features.div_ceil(edge),
            self.in_features.div_ceil(edge),
        ]
    }
}
