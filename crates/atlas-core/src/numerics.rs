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

/// Whether linear kernels may trade exact bits for speed. `Precise` is bit-equal
/// to the CPU reference; `Fast` may round activations per block to int8.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum LinearArithmetic {
    #[default]
    Precise,
    Fast,
}

/// Whether grouped attention sums over the keys in one ordered chain. `Ordered` is
/// bit-equal to the CPU reference; `Split` may sum parts of a token's context apart
/// and join them, a split that follows from the token's own key count alone.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum AttentionSums {
    #[default]
    Ordered,
    Split,
}

/// Operations of the gated DeltaNet recurrence. `Ordered` is bit-equal to the CPU
/// reference; `Fused` may use fused multiply-adds and another summation order, the
/// same for every token however many tokens or streams share its call.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum RecurrenceArithmetic {
    #[default]
    Ordered,
    Fused,
}

/// Precision every intermediate activation is rounded to between operations.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ActivationPrecision {
    F32,
    Bf16,
}

impl ActivationPrecision {
    /// Bytes of one element of a stored attention row (cached keys, values and
    /// pooled indexer keys). A BF16 element is the upper half of the F32 bits.
    #[must_use]
    pub const fn stored_bytes(self) -> u64 {
        match self {
            Self::F32 => 4,
            Self::Bf16 => 2,
        }
    }
}

/// Which values of a window key/value row are quantized.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum KvQuantizationSpan {
    /// All but the rotary tail.
    NonRotary,
    /// The whole row, rotary tail included.
    WholeRow,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DynamicBlockFp8Ue8m0Policy {
    activation_block: u32,
    kv_non_rope_block: u32,
    output_rounding: OutputRounding,
    kv_span: KvQuantizationSpan,
    quantized_output_down_input: bool,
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
            kv_span: KvQuantizationSpan::NonRotary,
            quantized_output_down_input: false,
        })
    }

    #[must_use]
    pub const fn with_kv_span(mut self, span: KvQuantizationSpan) -> Self {
        self.kv_span = span;
        self
    }

    #[must_use]
    pub const fn kv_span(self) -> KvQuantizationSpan {
        self.kv_span
    }

    /// The input of the grouped output-down projection is quantized too.
    #[must_use]
    pub const fn with_quantized_output_down_input(mut self) -> Self {
        self.quantized_output_down_input = true;
        self
    }

    #[must_use]
    pub const fn quantizes_output_down_input(self) -> bool {
        self.quantized_output_down_input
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

/// Number of accumulator lanes of the parallel summation order. Must be a
/// power of two; every implementation takes it from one constant.
pub const SUMMATION_LANES: usize = 64;

/// Number of consecutive terms one lane adds before the next lane takes over.
pub const SUMMATION_GROUP: usize = 8;

/// Order in which a long reduction adds its terms.
///
/// `Sequential` is one left-to-right f32 chain starting from +0.0.
///
/// `Parallel` over terms `t[0..n)` with `L = SUMMATION_LANES` and
/// `G = SUMMATION_GROUP`: every one of `L` lanes starts at +0.0; term `k` is
/// added (f32, round to nearest) to lane `(k / G) % L`, in increasing `k`;
/// then the lanes are combined by the adjacent pairwise tree
/// `((a0 + a1) + (a2 + a3)) + ...`, i.e. for `s = 1, 2, 4, ..` and
/// `j` stepping by `2s`, `a[j] = a[j] + a[j + s]`; the result is `a[0]`.
/// For a dot product the terms are `fl32(w[k] * x[k])` (no fused multiply-add);
/// for a sum of squares they are `fl32(v[k] * v[k])`.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum Summation {
    #[default]
    Sequential,
    Parallel,
}
