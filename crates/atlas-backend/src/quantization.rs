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

    pub fn validate<A: DeviceAllocation>(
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

    pub fn validate<A: DeviceAllocation>(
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

    pub fn validate<A: DeviceAllocation>(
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
