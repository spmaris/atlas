use super::*;
use atlas_backend::implementer::{expert, numerical};

impl PackedF4ExecutionBackend for ReferenceDeviceMemory {
    fn execute_packed_f4_to_f32(
        &mut self,
        input: DeviceAllocationView<'_, Self::Allocation>,
        weights: DeviceAllocationView<'_, Self::Allocation>,
        scales: DeviceAllocationView<'_, Self::Allocation>,
        g: PackedF4Geometry,
        mut output: DeviceAllocationViewMut<'_, Self::Allocation>,
    ) -> Result<(), BackendError> {
        match g.validate(self.device.id(), &input, &weights, &scales, &output) {
            Ok(()) => {}
            Err(e) => return Err(e),
        };
        self.packed_f4_to_f32(&input, None, &weights, &scales, g, &mut output)
    }
    fn execute_packed_f4_with_activation_scales_to_f32(
        &mut self,
        input: DeviceAllocationView<'_, Self::Allocation>,
        activation_scales: DeviceAllocationView<'_, Self::Allocation>,
        activation_block: u64,
        weights: DeviceAllocationView<'_, Self::Allocation>,
        scales: DeviceAllocationView<'_, Self::Allocation>,
        g: PackedF4Geometry,
        mut output: DeviceAllocationViewMut<'_, Self::Allocation>,
    ) -> Result<(), BackendError> {
        match g.validate_with_activation_scales(
            self.device.id(),
            &input,
            &activation_scales,
            activation_block,
            &weights,
            &scales,
            &output,
        ) {
            Ok(()) => {}
            Err(e) => return Err(e),
        };
        self.packed_f4_to_f32(
            &input,
            Some((&activation_scales, activation_block)),
            &weights,
            &scales,
            g,
            &mut output,
        )
    }
}

impl BlockScaledFp8LinearBackend for ReferenceDeviceMemory {
    fn execute_block_scaled_fp8_linear_to_f32(
        &mut self,
        input: DeviceAllocationView<'_, Self::Allocation>,
        weights: DeviceAllocationView<'_, Self::Allocation>,
        scales: DeviceAllocationView<'_, Self::Allocation>,
        g: BlockScaledFp8Geometry,
        mut output: DeviceAllocationViewMut<'_, Self::Allocation>,
    ) -> Result<(), BackendError> {
        match g.validate(self.device.id(), &input, &weights, &scales, &output) {
            Ok(()) => {}
            Err(e) => return Err(e),
        };
        self.block_scaled_fp8_to_f32(&input, None, &weights, &scales, g, &mut output)
    }
    fn execute_block_scaled_fp8_linear_with_activation_scales_to_f32(
        &mut self,
        input: DeviceAllocationView<'_, Self::Allocation>,
        activation_scales: DeviceAllocationView<'_, Self::Allocation>,
        weights: DeviceAllocationView<'_, Self::Allocation>,
        scales: DeviceAllocationView<'_, Self::Allocation>,
        g: BlockScaledFp8Geometry,
        mut output: DeviceAllocationViewMut<'_, Self::Allocation>,
    ) -> Result<(), BackendError> {
        match g.validate_with_activation_scales(
            self.device.id(),
            &input,
            &activation_scales,
            &weights,
            &scales,
            &output,
        ) {
            Ok(()) => {}
            Err(e) => return Err(e),
        };
        self.block_scaled_fp8_to_f32(
            &input,
            Some(&activation_scales),
            &weights,
            &scales,
            g,
            &mut output,
        )
    }
}

impl SiluExecutionBackend for ReferenceDeviceMemory {
    fn execute_silu(
        &mut self,
        input: DeviceAllocationView<'_, Self::Allocation>,
        features: u64,
        scalar: f32,
        mut output: DeviceAllocationViewMut<'_, Self::Allocation>,
    ) -> Result<(), BackendError> {
        let bytes = match expert::validate(
            self.device.id(),
            &input,
            features,
            scalar,
            Primitive::Silu,
            &output,
        ) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };

        let x = match source(&input) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };

        let n = match device_length_to_usize(features) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let offset = output.offset();
        let serial = output.allocation_mut().serial;
        match self.numerical_begin(Primitive::Silu, Stage::Execute, Some(serial), offset, bytes) {
            Ok(()) => {}
            Err(e) => return Err(e),
        };
        let y = match destination(&mut output) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        for i in 0..n {
            let value = {
                let v = if scalar > 0. && f32_at(x, i) > scalar {
                    scalar
                } else {
                    f32_at(x, i)
                };
                v / (1. + (-v).exp())
            };
            put(y, i, value);
        }
        self.numerical_finish(Primitive::Silu, Stage::Execute, Some(serial), offset, bytes)
    }
}

impl MultiplyExecutionBackend for ReferenceDeviceMemory {
    fn execute_multiply(
        &mut self,
        input: DeviceAllocationView<'_, Self::Allocation>,
        right: DeviceAllocationView<'_, Self::Allocation>,
        features: u64,
        scalar: f32,
        mut output: DeviceAllocationViewMut<'_, Self::Allocation>,
    ) -> Result<(), BackendError> {
        let bytes = match expert::validate(
            self.device.id(),
            &input,
            features,
            scalar,
            Primitive::Multiply,
            &output,
        ) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        match numerical::check_read(self.device.id(), &right, bytes, 4, NumericalOperand::Right) {
            Ok(()) => {}
            Err(e) => return Err(e),
        };
        let x = match source(&input) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let r = match source(&right) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let n = match device_length_to_usize(features) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let offset = output.offset();
        let serial = output.allocation_mut().serial;
        match self.numerical_begin(
            Primitive::Multiply,
            Stage::Execute,
            Some(serial),
            offset,
            bytes,
        ) {
            Ok(()) => {}
            Err(e) => return Err(e),
        };
        let y = match destination(&mut output) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        for i in 0..n {
            let value = {
                let v = f32_at(r, i);
                let v = if scalar > 0. {
                    v.clamp(-scalar, scalar)
                } else {
                    v
                };
                f32_at(x, i) * v
            };
            put(y, i, value);
        }
        self.numerical_finish(
            Primitive::Multiply,
            Stage::Execute,
            Some(serial),
            offset,
            bytes,
        )
    }
}

impl ScaleExecutionBackend for ReferenceDeviceMemory {
    fn execute_scale(
        &mut self,
        input: DeviceAllocationView<'_, Self::Allocation>,
        features: u64,
        scalar: f32,
        mut output: DeviceAllocationViewMut<'_, Self::Allocation>,
    ) -> Result<(), BackendError> {
        let bytes = match expert::validate(
            self.device.id(),
            &input,
            features,
            scalar,
            Primitive::Scale,
            &output,
        ) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };

        let x = match source(&input) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };

        let n = match device_length_to_usize(features) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let offset = output.offset();
        let serial = output.allocation_mut().serial;
        match self.numerical_begin(
            Primitive::Scale,
            Stage::Execute,
            Some(serial),
            offset,
            bytes,
        ) {
            Ok(()) => {}
            Err(e) => return Err(e),
        };
        let y = match destination(&mut output) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        for i in 0..n {
            let value = { f32_at(x, i) * scalar };
            put(y, i, value);
        }
        self.numerical_finish(
            Primitive::Scale,
            Stage::Execute,
            Some(serial),
            offset,
            bytes,
        )
    }
}
