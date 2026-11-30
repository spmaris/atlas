//! All spans are F32. Quantized activations are stored as the E4M3 codes
//! decoded back to F32 (unscaled), followed by one F32 scale per block. A
//! decoded E4M3 value has at most four significant bits, so its product with
//! another E4M3 value is exact in F32 and the quantized linears accumulate the
//! same numbers a tensor core would.
//!
//! Every function here is plain scalar code with one rounding per operation
//! (no fused multiply-add); the HIP kernels use the same integer algorithms,
//! so the primitives are exact on both backends.

use crate::numerical::{check_read, check_write, f32_bytes, invalid};
use crate::{
    BackendError, DeviceAllocation, DeviceAllocationView, DeviceAllocationViewMut, DeviceId,
    DeviceMemoryBackend, NumericalGeometryFailure, NumericalOperand, NumericalPrimitive,
};

const FP8_MAX: f32 = 448.0;
/// `1 / 448` as the f32 constant the quantization kernel multiplies by.
const FP8_MAX_INV: f32 = 1.0 / FP8_MAX;
/// Floor of the per-block absolute maximum.
const AMAX_FLOOR: f32 = 1e-4;
/// Smallest normal E4M3 magnitude, `2^-6`.
const E4M3_MIN_NORMAL: f32 = 1.0 / 64.0;

/// Round-to-nearest-even F32 to BF16 and back to F32. NaN stays a quiet NaN
/// (payload high bits kept), overflow rounds to infinity, signed zero and
/// infinities are preserved.
pub(crate) fn bf16_round(x: f32) -> f32 {
    let bits = x.to_bits();
    if x.is_nan() {
        return f32::from_bits(((bits >> 16) | 0x0040) << 16);
    }
    let lsb = (bits >> 16) & 1;
    f32::from_bits((bits.wrapping_add(0x7FFF + lsb) >> 16) << 16)
}

/// The smallest power of two not below `amax / 448`, built from the IEEE
/// exponent bits (`fast_round_scale`).
pub(crate) fn fast_round_scale(amax: f32) -> f32 {
    let bits = (amax * FP8_MAX_INV).to_bits();
    let exponent = ((bits >> 23) & 0xFF) as i32;
    let mantissa = bits & 0x007F_FFFF;
    let log2_ceil = exponent - 127 + i32::from(mantissa != 0);
    f32::from_bits(((log2_ceil + 127) as u32) << 23)
}

/// F32 to E4M3 (`float8_e4m3fn`): round-to-nearest-even, saturating to +-448,
/// NaN to `0x7F`, the sign bit kept even when the value rounds to zero.
pub(crate) fn e4m3_encode(x: f32) -> u8 {
    if x.is_nan() {
        return 0x7F;
    }
    let sign: u8 = if x.is_sign_negative() { 0x80 } else { 0x00 };
    let magnitude = x.abs();
    if magnitude >= FP8_MAX {
        return 0x7E | sign;
    }
    if magnitude < E4M3_MIN_NORMAL {
        // Subnormals are multiples of 2^-9: scale exactly by 2^9 and round the
        // quotient to nearest, ties to even. Eight is the smallest normal.
        let scaled = magnitude * 512.0;
        let mut code = scaled as u32;
        let remainder = scaled - code as f32;
        if remainder > 0.5 || (remainder == 0.5 && code % 2 == 1) {
            code += 1;
        }
        return (code as u8) | sign;
    }
    let bits = magnitude.to_bits();
    let mut exponent = ((bits >> 23) & 0xFF) as i32 - 127;
    let mantissa = bits & 0x007F_FFFF;
    let mut top = mantissa >> 20;
    let rest = mantissa & 0x000F_FFFF;
    if rest > 0x0008_0000 || (rest == 0x0008_0000 && top % 2 == 1) {
        top += 1;
        if top == 8 {
            top = 0;
            exponent += 1;
        }
    }
    let code = (((exponent + 7) as u32) << 3) | top;
    (code.min(0x7E) as u8) | sign
}

/// E4M3 code to F32 (`0x7F` / `0xFF` are NaN).
pub(crate) fn e4m3_decode(code: u8) -> f32 {
    crate::block_scaled_fp8::decode_e4m3(code)
}

fn block_scale(block: &[f32]) -> f32 {
    let amax = block.iter().fold(0.0_f32, |acc, v| acc.max(v.abs()));
    fast_round_scale(amax.max(AMAX_FLOOR))
}

fn quantise_element(x: f32, scale: f32) -> f32 {
    let clamped = (x / scale).clamp(-FP8_MAX, FP8_MAX);
    e4m3_decode(e4m3_encode(clamped))
}

pub(crate) fn reference_activation_quantization(x: &[f32], block: usize) -> Vec<f32> {
    let mut values = Vec::with_capacity(x.len());
    let mut scales = Vec::with_capacity(x.len() / block);
    for chunk in x.chunks(block) {
        let scale = block_scale(chunk);
        scales.push(scale);
        for &element in chunk {
            values.push(quantise_element(element, scale));
        }
    }
    values.extend(scales);
    values
}

pub(crate) fn reference_fake_quantization(x: &[f32], block: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(x.len());
    for chunk in x.chunks(block) {
        let scale = block_scale(chunk);
        out.extend(
            chunk
                .iter()
                .map(|&element| bf16_round(quantise_element(element, scale) * scale)),
        );
    }
    out
}

fn blocks_of(
    elements: u64,
    block: u64,
    primitive: NumericalPrimitive,
) -> Result<u64, BackendError> {
    if elements == 0 || block == 0 {
        return Err(invalid(primitive, NumericalGeometryFailure::ZeroDimension));
    }
    if !elements.is_multiple_of(block) {
        return Err(invalid(primitive, NumericalGeometryFailure::Block));
    }
    match f32_bytes(elements, primitive) {
        Ok(_) => {}
        Err(error) => return Err(error),
    }
    Ok(elements / block)
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ActivationQuantizationGeometry {
    elements: u64,
    block: u64,
    blocks: u64,
}

impl ActivationQuantizationGeometry {
    pub fn new(elements: u64, block: u64) -> Result<Self, BackendError> {
        let blocks = match blocks_of(elements, block, NumericalPrimitive::ActivationQuantization) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        // `elements + blocks` F32 values fit because `elements * 4` did.
        match (elements + blocks).checked_mul(4) {
            Some(_) => {}
            None => {
                return Err(invalid(
                    NumericalPrimitive::ActivationQuantization,
                    NumericalGeometryFailure::Overflow,
                ));
            }
        }
        Ok(Self {
            elements,
            block,
            blocks,
        })
    }
    #[must_use]
    pub const fn elements(self) -> u64 {
        self.elements
    }
    #[must_use]
    pub const fn block(self) -> u64 {
        self.block
    }
    #[must_use]
    pub const fn blocks(self) -> u64 {
        self.blocks
    }
    #[must_use]
    pub const fn input_bytes(self) -> u64 {
        self.elements * 4
    }
    #[must_use]
    pub const fn values_bytes(self) -> u64 {
        self.elements * 4
    }
    #[must_use]
    pub const fn scales_bytes(self) -> u64 {
        self.blocks * 4
    }
    #[must_use]
    pub const fn output_bytes(self) -> u64 {
        (self.elements + self.blocks) * 4
    }

    pub(crate) fn validate<A: DeviceAllocation>(
        self,
        device: DeviceId,
        input: &DeviceAllocationView<'_, A>,
        output: &DeviceAllocationViewMut<'_, A>,
    ) -> Result<(), BackendError> {
        match check_read(
            device,
            input,
            self.input_bytes(),
            4,
            NumericalOperand::Input,
        ) {
            Ok(()) => {}
            Err(error) => return Err(error),
        }
        check_write(device, output, self.output_bytes())
    }
}

pub trait ActivationQuantizationExecutionBackend: DeviceMemoryBackend {
    fn execute_activation_quantization(
        &mut self,
        input: DeviceAllocationView<'_, Self::Allocation>,
        geometry: ActivationQuantizationGeometry,
        output: DeviceAllocationViewMut<'_, Self::Allocation>,
    ) -> Result<(), BackendError>;
    fn synchronize_activation_quantization(&mut self) -> Result<(), BackendError>;
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct KvFakeQuantizationGeometry {
    elements: u64,
    block: u64,
}

impl KvFakeQuantizationGeometry {
    pub fn new(elements: u64, block: u64) -> Result<Self, BackendError> {
        match blocks_of(elements, block, NumericalPrimitive::KvFakeQuantization) {
            Ok(_) => Ok(Self { elements, block }),
            Err(error) => Err(error),
        }
    }
    #[must_use]
    pub const fn elements(self) -> u64 {
        self.elements
    }
    #[must_use]
    pub const fn block(self) -> u64 {
        self.block
    }
    #[must_use]
    pub const fn bytes(self) -> u64 {
        self.elements * 4
    }

    pub(crate) fn validate<A: DeviceAllocation>(
        self,
        device: DeviceId,
        span: &DeviceAllocationViewMut<'_, A>,
    ) -> Result<(), BackendError> {
        check_write(device, span, self.bytes())
    }
}

pub trait KvFakeQuantizationExecutionBackend: DeviceMemoryBackend {
    fn execute_kv_fake_quantization(
        &mut self,
        span: DeviceAllocationViewMut<'_, Self::Allocation>,
        geometry: KvFakeQuantizationGeometry,
    ) -> Result<(), BackendError>;
    fn synchronize_kv_fake_quantization(&mut self) -> Result<(), BackendError>;
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Bf16RoundingGeometry {
    elements: u64,
}

impl Bf16RoundingGeometry {
    pub fn new(elements: u64) -> Result<Self, BackendError> {
        match f32_bytes(elements, NumericalPrimitive::Bf16Rounding) {
            Ok(_) => Ok(Self { elements }),
            Err(error) => Err(error),
        }
    }
    #[must_use]
    pub const fn elements(self) -> u64 {
        self.elements
    }
    #[must_use]
    pub const fn bytes(self) -> u64 {
        self.elements * 4
    }

    pub(crate) fn validate<A: DeviceAllocation>(
        self,
        device: DeviceId,
        span: &DeviceAllocationViewMut<'_, A>,
    ) -> Result<(), BackendError> {
        check_write(device, span, self.bytes())
    }
}

pub trait Bf16RoundingExecutionBackend: DeviceMemoryBackend {
    fn execute_bf16_rounding(
        &mut self,
        span: DeviceAllocationViewMut<'_, Self::Allocation>,
        geometry: Bf16RoundingGeometry,
    ) -> Result<(), BackendError>;
    fn synchronize_bf16_rounding(&mut self) -> Result<(), BackendError>;
}
