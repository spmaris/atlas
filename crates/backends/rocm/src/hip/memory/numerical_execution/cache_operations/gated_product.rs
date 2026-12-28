use super::super::*;

impl GatedProductExecutionBackend for RocmDeviceMemory {
    fn execute_gated_product(
        &mut self,
        gate: DeviceAllocationView<'_, Self::Allocation>,
        up: DeviceAllocationView<'_, Self::Allocation>,
        features: u64,
        limit: f32,
        scale: Option<f32>,
        mut output: DeviceAllocationViewMut<'_, Self::Allocation>,
    ) -> Result<(), BackendError> {
        match expert::validate_gated_product(
            self.device.id(),
            &gate,
            &up,
            features,
            limit,
            scale,
            &output,
        ) {
            Ok(_) => {}
            Err(e) => return Err(e),
        };
        let x = match source(&gate) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let r = match source(&up) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let offset = output.offset();
        let y = match destination(&mut output) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        match bind_device(self.ordinal) {
            Ok(()) => {}
            Err(e) => return Err(e),
        };
        // SAFETY: exact aligned same-device spans and live borrowed allocations bound
        // every native access; output is uniquely borrowed. Runtime synchronizes before
        // publication/release. An absent scale is passed as a flag with a zero value.
        let value = unsafe {
            ffi::atlas_hip_expert_gated_product_v1(
                x,
                gate.offset(),
                r,
                up.offset(),
                features,
                limit,
                u32::from(scale.is_some()),
                scale.unwrap_or(0.),
                y,
                offset,
            )
        };
        status(Primitive::GatedProduct, Stage::Execute, value)
    }
    fn execute_gated_product_rows(
        &mut self,
        gate: DeviceAllocationView<'_, Self::Allocation>,
        up: DeviceAllocationView<'_, Self::Allocation>,
        features: u64,
        limit: f32,
        scales: &[f32],
        output: DeviceAllocationViewMut<'_, Self::Allocation>,
    ) -> Result<(), BackendError> {
        self.gated_product_rows(&gate, &up, features, limit, scales, output)
    }
}
