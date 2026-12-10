use super::*;

impl HyperConnectionExecutionBackend for ReferenceDeviceMemory {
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
            Ok(v) => f32_vec(v),
            Err(e) => return Err(e),
        };
        let w = match source(&hc_fn) {
            Ok(v) => f32_vec(v),
            Err(e) => return Err(e),
        };
        let b = match source(&hc_base) {
            Ok(v) => f32_vec(v),
            Err(e) => return Err(e),
        };
        let s = match source(&hc_scale) {
            Ok(v) => f32_vec(v),
            Err(e) => return Err(e),
        };
        let serial = coefficients.allocation_mut().serial;
        let offset = coefficients.offset();
        match self.numerical_begin(
            Primitive::HyperConnectionCoefficients,
            Stage::Execute,
            Some(serial),
            offset,
            g.coefficient_bytes(),
        ) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        let c = crate::hyper_connection::reference_coefficients(g, &x, &w, &b, &s);
        match destination(&mut coefficients) {
            Ok(bytes) => put_all(bytes, &c),
            Err(e) => return Err(e),
        }
        self.numerical_finish(
            Primitive::HyperConnectionCoefficients,
            Stage::Execute,
            Some(serial),
            offset,
            g.coefficient_bytes(),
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
            Ok(v) => f32_vec(v),
            Err(e) => return Err(e),
        };
        let c = match source(&coefficients) {
            Ok(v) => f32_vec(v),
            Err(e) => return Err(e),
        };
        let serial = mixed.allocation_mut().serial;
        let offset = mixed.offset();
        match self.numerical_begin(
            Primitive::HyperConnectionMix,
            Stage::Execute,
            Some(serial),
            offset,
            g.hidden_bytes(),
        ) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        let y = crate::hyper_connection::reference_mix(g, &x, &c);
        match destination(&mut mixed) {
            Ok(bytes) => put_all(bytes, &y),
            Err(e) => return Err(e),
        }
        self.numerical_finish(
            Primitive::HyperConnectionMix,
            Stage::Execute,
            Some(serial),
            offset,
            g.hidden_bytes(),
        )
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
            Ok(v) => f32_vec(v),
            Err(e) => return Err(e),
        };
        let old = match source(&residual) {
            Ok(v) => f32_vec(v),
            Err(e) => return Err(e),
        };
        let c = match source(&coefficients) {
            Ok(v) => f32_vec(v),
            Err(e) => return Err(e),
        };
        let serial = output.allocation_mut().serial;
        let offset = output.offset();
        match self.numerical_begin(
            Primitive::HyperConnectionPost,
            Stage::Execute,
            Some(serial),
            offset,
            g.stream_bytes(),
        ) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        let y = crate::hyper_connection::reference_post(g, &x, &old, &c);
        match destination(&mut output) {
            Ok(bytes) => put_all(bytes, &y),
            Err(e) => return Err(e),
        }
        self.numerical_finish(
            Primitive::HyperConnectionPost,
            Stage::Execute,
            Some(serial),
            offset,
            g.stream_bytes(),
        )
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
            Ok(v) => f32_vec(v),
            Err(e) => return Err(e),
        };
        let w = match source(&hc_head_fn) {
            Ok(v) => f32_vec(v),
            Err(e) => return Err(e),
        };
        let b = match source(&hc_head_base) {
            Ok(v) => f32_vec(v),
            Err(e) => return Err(e),
        };
        let s = match source(&hc_head_scale) {
            Ok(v) => f32_vec(v),
            Err(e) => return Err(e),
        };
        let serial = output.allocation_mut().serial;
        let offset = output.offset();
        match self.numerical_begin(
            Primitive::HyperConnectionHead,
            Stage::Execute,
            Some(serial),
            offset,
            g.output_bytes(),
        ) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        let y = crate::hyper_connection::reference_head(g, &x, &w, &b, &s);
        match destination(&mut output) {
            Ok(bytes) => put_all(bytes, &y),
            Err(e) => return Err(e),
        }
        self.numerical_finish(
            Primitive::HyperConnectionHead,
            Stage::Execute,
            Some(serial),
            offset,
            g.output_bytes(),
        )
    }
}
