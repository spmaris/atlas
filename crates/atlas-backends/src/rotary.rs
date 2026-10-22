use crate::{
    BackendError, DeviceAllocationView, DeviceAllocationViewMut, DeviceMemoryBackend,
    NumericalGeometryFailure, NumericalPrimitive,
    numerical::{head_features, invalid},
};
#[derive(Clone, Copy, Debug)]
pub struct RotaryParameters {
    heads: u64,
    head_dimension: u64,
    rotary_dimensions: u64,
    base: f32,
    position: u64,
    features: u64,
}
impl RotaryParameters {
    pub fn new(
        heads: u64,
        head_dimension: u64,
        rotary_dimensions: u64,
        base: f32,
        position: u64,
    ) -> Result<Self, BackendError> {
        let primitive = NumericalPrimitive::Rotary;
        let features = match head_features(heads, head_dimension, primitive) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        if rotary_dimensions == 0
            || !rotary_dimensions.is_multiple_of(2)
            || rotary_dimensions > head_dimension
        {
            return Err(invalid(
                primitive,
                NumericalGeometryFailure::RotaryDimensions,
            ));
        }
        if !base.is_finite() || base <= 1. {
            return Err(invalid(primitive, NumericalGeometryFailure::RotaryBase));
        }
        if position > 16_777_216 {
            return Err(invalid(primitive, NumericalGeometryFailure::Position));
        }
        Ok(Self {
            heads,
            head_dimension,
            rotary_dimensions,
            base,
            position,
            features,
        })
    }
    #[must_use]
    pub const fn heads(self) -> u64 {
        self.heads
    }
    #[must_use]
    pub const fn head_dimension(self) -> u64 {
        self.head_dimension
    }
    #[must_use]
    pub const fn rotary_dimensions(self) -> u64 {
        self.rotary_dimensions
    }
    #[must_use]
    pub const fn base(self) -> f32 {
        self.base
    }
    #[must_use]
    pub const fn position(self) -> u64 {
        self.position
    }
    #[must_use]
    pub const fn features(self) -> u64 {
        self.features
    }
}
pub trait RotaryExecutionBackend: DeviceMemoryBackend {
    fn execute_rotary(
        &mut self,
        input: DeviceAllocationView<'_, Self::Allocation>,
        parameters: RotaryParameters,
        output: DeviceAllocationViewMut<'_, Self::Allocation>,
    ) -> Result<(), BackendError>;
    fn synchronize_rotary(&mut self) -> Result<(), BackendError>;
}
pub(crate) fn validate<A: crate::DeviceAllocation>(
    device: crate::DeviceId,
    input: &DeviceAllocationView<'_, A>,
    parameters: RotaryParameters,
    output: &DeviceAllocationViewMut<'_, A>,
) -> Result<u64, BackendError> {
    let bytes = match crate::numerical::f32_bytes(parameters.features(), NumericalPrimitive::Rotary)
    {
        Ok(v) => v,
        Err(e) => return Err(e),
    };
    match crate::numerical::check_read(device, input, bytes, 4, crate::NumericalOperand::Input) {
        Ok(()) => {}
        Err(e) => return Err(e),
    }
    match crate::numerical::check_write(device, output, bytes) {
        Ok(()) => Ok(bytes),
        Err(e) => Err(e),
    }
}
