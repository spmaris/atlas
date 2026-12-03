use super::super::*;

impl GatedProductExecutionBackend for ReferenceDeviceMemory {
    fn execute_gated_product(
        &mut self,
        gate: DeviceAllocationView<'_, Self::Allocation>,
        up: DeviceAllocationView<'_, Self::Allocation>,
        features: u64,
        limit: f32,
        scale: Option<f32>,
        mut output: DeviceAllocationViewMut<'_, Self::Allocation>,
    ) -> Result<(), BackendError> {
        let bytes = match expert::validate_gated_product(
            self.device.id(),
            &gate,
            &up,
            features,
            limit,
            scale,
            &output,
        ) {
            Ok(v) => v,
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
        let n = match device_length_to_usize(features) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let offset = output.offset();
        let serial = output.allocation_mut().serial;
        match self.numerical_begin(
            Primitive::GatedProduct,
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
        // The expressions of the silu, multiply and scale loops, each result bound
        // to an `f32` so every step is one rounded operation, as when staged.
        for i in 0..n {
            let silu: f32 = {
                let v = if limit > 0. && f32_at(x, i) > limit {
                    limit
                } else {
                    f32_at(x, i)
                };
                v / (1. + (-v).exp())
            };
            let product: f32 = {
                let v = f32_at(r, i);
                let v = if limit > 0. {
                    v.clamp(-limit, limit)
                } else {
                    v
                };
                silu * v
            };
            let value = match scale {
                Some(s) => product * s,
                None => product,
            };
            put(y, i, value);
        }
        self.numerical_finish(
            Primitive::GatedProduct,
            Stage::Execute,
            Some(serial),
            offset,
            bytes,
        )
    }
    fn synchronize_gated_product(&mut self) -> Result<(), BackendError> {
        self.numerical_sync(Primitive::GatedProduct)
    }
}
