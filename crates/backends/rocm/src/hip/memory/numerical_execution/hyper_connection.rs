use super::*;
impl HyperConnectionExecutionBackend for RocmDeviceMemory {
    fn execute_hyper_connection_coefficients(
        &mut self,
        streams: DeviceAllocationView<'_, Self::Allocation>,
        hc_fn: DeviceAllocationView<'_, Self::Allocation>,
        hc_base: DeviceAllocationView<'_, Self::Allocation>,
        hc_scale: DeviceAllocationView<'_, Self::Allocation>,
        g: HyperConnectionGeometry,
        mut coefficients: DeviceAllocationViewMut<'_, Self::Allocation>,
    ) -> Result<(), BackendError> {
        match g.validate_coefficients(
            self.device.id(),
            &streams,
            &hc_fn,
            &hc_base,
            &hc_scale,
            &coefficients,
        ) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        let x = match source(&streams) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let w = match source(&hc_fn) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let b = match source(&hc_base) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let s = match source(&hc_scale) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let coefficient_offset = coefficients.offset();
        let c = match destination(&mut coefficients) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        match bind_device(self.ordinal) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        // SAFETY: checked geometry proves every operand span has exactly the
        // F32 element count the kernel reads or writes; the output is a unique
        // exclusive borrow. Owners survive launch and explicit sync.
        let value = unsafe {
            ffi::atlas_hip_hyper_connection_coefficients_v1(
                x,
                streams.offset(),
                w,
                hc_fn.offset(),
                b,
                hc_base.offset(),
                s,
                hc_scale.offset(),
                g.streams(),
                g.hidden(),
                g.sinkhorn_iterations(),
                g.norm_eps(),
                g.hc_eps(),
                c,
                coefficient_offset,
            )
        };
        status(
            Primitive::HyperConnectionCoefficients,
            Stage::Execute,
            value,
        )
    }

    fn execute_hyper_connection_mix(
        &mut self,
        streams: DeviceAllocationView<'_, Self::Allocation>,
        coefficients: DeviceAllocationView<'_, Self::Allocation>,
        g: HyperConnectionGeometry,
        mut mixed: DeviceAllocationViewMut<'_, Self::Allocation>,
    ) -> Result<(), BackendError> {
        match g.validate_mix(self.device.id(), &streams, &coefficients, &mixed) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        let x = match source(&streams) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let c = match source(&coefficients) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let offset = mixed.offset();
        let y = match destination(&mut mixed) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        match bind_device(self.ordinal) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        // SAFETY: checked geometry proves exact F32 spans for every operand;
        // the output is a unique exclusive borrow. Owners survive launch and
        // explicit sync.
        let value = unsafe {
            ffi::atlas_hip_hyper_connection_mix_v1(
                x,
                streams.offset(),
                c,
                coefficients.offset(),
                g.streams(),
                g.hidden(),
                y,
                offset,
            )
        };
        status(Primitive::HyperConnectionMix, Stage::Execute, value)
    }

    fn execute_hyper_connection_post(
        &mut self,
        sublayer: DeviceAllocationView<'_, Self::Allocation>,
        residual: DeviceAllocationView<'_, Self::Allocation>,
        coefficients: DeviceAllocationView<'_, Self::Allocation>,
        g: HyperConnectionGeometry,
        mut output: DeviceAllocationViewMut<'_, Self::Allocation>,
    ) -> Result<(), BackendError> {
        match g.validate_post(
            self.device.id(),
            &sublayer,
            &residual,
            &coefficients,
            &output,
        ) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        let x = match source(&sublayer) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let r = match source(&residual) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let c = match source(&coefficients) {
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
        }
        // SAFETY: checked geometry proves exact F32 spans for every operand;
        // the staged output is a unique exclusive borrow. Owners survive launch
        // and explicit sync.
        let value = unsafe {
            ffi::atlas_hip_hyper_connection_post_v1(
                x,
                sublayer.offset(),
                r,
                residual.offset(),
                c,
                coefficients.offset(),
                g.streams(),
                g.hidden(),
                y,
                offset,
            )
        };
        status(Primitive::HyperConnectionPost, Stage::Execute, value)
    }

    fn execute_hyper_connection_head(
        &mut self,
        streams: DeviceAllocationView<'_, Self::Allocation>,
        hc_head_fn: DeviceAllocationView<'_, Self::Allocation>,
        hc_head_base: DeviceAllocationView<'_, Self::Allocation>,
        hc_head_scale: DeviceAllocationView<'_, Self::Allocation>,
        g: StreamCollapseGeometry,
        mut output: DeviceAllocationViewMut<'_, Self::Allocation>,
    ) -> Result<(), BackendError> {
        match g.validate(
            self.device.id(),
            &streams,
            &hc_head_fn,
            &hc_head_base,
            &hc_head_scale,
            &output,
        ) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        let x = match source(&streams) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let w = match source(&hc_head_fn) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let b = match source(&hc_head_base) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let s = match source(&hc_head_scale) {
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
        }
        // SAFETY: checked geometry proves exact F32 spans for every operand;
        // the staged output is a unique exclusive borrow. Owners survive launch
        // and explicit sync.
        let value = unsafe {
            ffi::atlas_hip_hyper_connection_head_v1(
                x,
                streams.offset(),
                w,
                hc_head_fn.offset(),
                b,
                hc_head_base.offset(),
                s,
                hc_head_scale.offset(),
                g.streams(),
                g.hidden(),
                g.norm_eps(),
                g.hc_eps(),
                y,
                offset,
            )
        };
        status(Primitive::HyperConnectionHead, Stage::Execute, value)
    }
}
