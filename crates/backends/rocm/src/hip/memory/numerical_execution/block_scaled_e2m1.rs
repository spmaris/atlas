use super::*;

impl BlockScaledE2m1LinearBackend for RocmDeviceMemory {
    fn execute_block_scaled_e2m1_linear(
        &mut self,
        input: DeviceAllocationView<'_, Self::Allocation>,
        codes: DeviceAllocationView<'_, Self::Allocation>,
        block_scales: DeviceAllocationView<'_, Self::Allocation>,
        tensor_scale: DeviceAllocationView<'_, Self::Allocation>,
        input_features: u64,
        output_features: u64,
        precision: atlas_core::ActivationPrecision,
        mut output: DeviceAllocationViewMut<'_, Self::Allocation>,
    ) -> Result<(), BackendError> {
        match atlas_backend::implementer::qwen4::validate_block_scaled_e2m1_linear(
            self.device.id(),
            &input,
            &codes,
            &block_scales,
            &tensor_scale,
            input_features,
            output_features,
            &output,
        ) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        let (x, c, s, t) = match (
            source(&input),
            source(&codes),
            source(&block_scales),
            source(&tensor_scale),
        ) {
            (Ok(x), Ok(c), Ok(s), Ok(t)) => (x, c, s, t),
            (Err(e), ..) | (_, Err(e), ..) | (_, _, Err(e), _) | (.., Err(e)) => return Err(e),
        };
        let offset = output.offset();
        let y = match destination(&mut output) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        match bind_device(self.ordinal) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        // SAFETY: validated geometry proves the F32 input, the code and scale byte
        // spans, the one-element tensor scale and the F32 output span on the bound
        // device; the output is a unique exclusive borrow and every owner survives
        // launch and sync.
        let value = unsafe {
            ffi::atlas_hip_block_scaled_e2m1_linear_v1(
                x,
                input.offset(),
                c,
                codes.offset(),
                s,
                block_scales.offset(),
                t,
                tensor_scale.offset(),
                input_features,
                output_features,
                u32::from(numerical::rounds_to_bf16(precision)),
                y,
                offset,
            )
        };
        status(Primitive::BlockScaledE2m1Linear, Stage::Execute, value)
    }
}
