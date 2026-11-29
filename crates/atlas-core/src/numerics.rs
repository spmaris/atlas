use thiserror::Error;

#[derive(Clone, Copy, Debug, Error, Eq, PartialEq)]
pub enum NumericsPolicyError {
    #[error("activation quantization block size must be non-zero")]
    ZeroActivationBlock,
    #[error("KV non-RoPE quantization block size must be non-zero")]
    ZeroKvNonRopeBlock,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum OutputRounding {
    None,
    Bf16,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DynamicBlockFp8Ue8m0Policy {
    activation_block: u32,
    kv_non_rope_block: u32,
    output_rounding: OutputRounding,
}

impl DynamicBlockFp8Ue8m0Policy {
    pub fn new(
        activation_block: u32,
        kv_non_rope_block: u32,
        output_rounding: OutputRounding,
    ) -> Result<Self, NumericsPolicyError> {
        if activation_block == 0 {
            return Err(NumericsPolicyError::ZeroActivationBlock);
        }
        if kv_non_rope_block == 0 {
            return Err(NumericsPolicyError::ZeroKvNonRopeBlock);
        }
        Ok(Self {
            activation_block,
            kv_non_rope_block,
            output_rounding,
        })
    }

    #[must_use]
    pub const fn activation_block(self) -> u32 {
        self.activation_block
    }

    #[must_use]
    pub const fn kv_non_rope_block(self) -> u32 {
        self.kv_non_rope_block
    }

    #[must_use]
    pub const fn output_rounding(self) -> OutputRounding {
        self.output_rounding
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum QuantizedInputPolicy {
    NoneF32,
    DynamicBlockFp8Ue8m0(DynamicBlockFp8Ue8m0Policy),
}
