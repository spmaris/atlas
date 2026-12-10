use super::*;
use crate::qwen4::e2m1_matvec;

impl BlockScaledE2m1LinearBackend for ReferenceDeviceMemory {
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
        match qwen4::validate_block_scaled_e2m1_linear(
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
        let x = match read_f32(&input) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let ts = match read_f32(&tensor_scale) {
            Ok(v) => v[0],
            Err(e) => return Err(e),
        };
        let (code_bytes, scale_bytes) = match (source(&codes), source(&block_scales)) {
            (Ok(c), Ok(s)) => (c, s),
            (Err(e), _) | (_, Err(e)) => return Err(e),
        };
        let (rows, cols) = match (usize_of(output_features), usize_of(input_features)) {
            (Ok(r), Ok(c)) => (r, c),
            (Err(e), _) | (_, Err(e)) => return Err(e),
        };
        let serial = output.allocation_mut().serial;
        let offset = output.offset();
        let bytes = output_features * 4;
        match self.numerical_begin(
            Primitive::BlockScaledE2m1Linear,
            Stage::Execute,
            Some(serial),
            offset,
            bytes,
        ) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        let y = e2m1_matvec(
            code_bytes,
            scale_bytes,
            ts,
            &x,
            rows,
            cols,
            rounding(precision),
        );
        match write_f32(&mut output, &y) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        self.numerical_finish(
            Primitive::BlockScaledE2m1Linear,
            Stage::Execute,
            Some(serial),
            offset,
            bytes,
        )
    }
}
