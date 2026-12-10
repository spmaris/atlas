use super::*;
use crate::qwen4::{gated_add, glu, weighted_accumulate};

impl RoundedElementwiseExecutionBackend for ReferenceDeviceMemory {
    fn execute_rounded_glu(
        &mut self,
        gate: DeviceAllocationView<'_, Self::Allocation>,
        up: DeviceAllocationView<'_, Self::Allocation>,
        features: u64,
        precision: atlas_core::ActivationPrecision,
        mut output: DeviceAllocationViewMut<'_, Self::Allocation>,
    ) -> Result<(), BackendError> {
        let bytes = match qwen4::validate_binary(self.device.id(), &gate, &up, features, &output) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let (g, u) = match (read_f32(&gate), read_f32(&up)) {
            (Ok(g), Ok(u)) => (g, u),
            (Err(e), _) | (_, Err(e)) => return Err(e),
        };
        let values = glu(&g, &u, rounding(precision));
        self.finish_elementwise(&mut output, &values, bytes)
    }

    fn execute_rounded_add(
        &mut self,
        left: DeviceAllocationView<'_, Self::Allocation>,
        right: DeviceAllocationView<'_, Self::Allocation>,
        features: u64,
        precision: atlas_core::ActivationPrecision,
        mut output: DeviceAllocationViewMut<'_, Self::Allocation>,
    ) -> Result<(), BackendError> {
        let bytes = match qwen4::validate_binary(self.device.id(), &left, &right, features, &output)
        {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let (a, b) = match (read_f32(&left), read_f32(&right)) {
            (Ok(a), Ok(b)) => (a, b),
            (Err(e), _) | (_, Err(e)) => return Err(e),
        };
        let r = rounding(precision);
        let values: Vec<f32> = a.iter().zip(&b).map(|(x, y)| r.r(x + y)).collect();
        self.finish_elementwise(&mut output, &values, bytes)
    }

    fn execute_rounded_weighted_accumulate(
        &mut self,
        contribution: DeviceAllocationView<'_, Self::Allocation>,
        weight: f32,
        features: u64,
        precision: atlas_core::ActivationPrecision,
        mut accumulator: DeviceAllocationViewMut<'_, Self::Allocation>,
    ) -> Result<(), BackendError> {
        let bytes = match qwen4::validate_weighted_accumulate(
            self.device.id(),
            &contribution,
            weight,
            features,
            &accumulator,
        ) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let (current, add) = match (read_mut_f32(&mut accumulator), read_f32(&contribution)) {
            (Ok(a), Ok(c)) => (a, c),
            (Err(e), _) | (_, Err(e)) => return Err(e),
        };
        let values = weighted_accumulate(&current, &add, weight, rounding(precision));
        self.finish_elementwise(&mut accumulator, &values, bytes)
    }

    fn execute_rounded_gated_add(
        &mut self,
        base: DeviceAllocationView<'_, Self::Allocation>,
        gated: DeviceAllocationView<'_, Self::Allocation>,
        gate_logit: DeviceAllocationView<'_, Self::Allocation>,
        features: u64,
        precision: atlas_core::ActivationPrecision,
        mut output: DeviceAllocationViewMut<'_, Self::Allocation>,
    ) -> Result<(), BackendError> {
        let bytes = match qwen4::validate_gated_add(
            self.device.id(),
            &base,
            &gated,
            &gate_logit,
            features,
            &output,
        ) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let (b, g, logit) = match (read_f32(&base), read_f32(&gated), read_f32(&gate_logit)) {
            (Ok(b), Ok(g), Ok(l)) => (b, g, l),
            (Err(e), ..) | (_, Err(e), _) | (_, _, Err(e)) => return Err(e),
        };
        let values = gated_add(&b, &g, logit[0], rounding(precision));
        self.finish_elementwise(&mut output, &values, bytes)
    }
}

impl ReferenceDeviceMemory {
    pub(super) fn finish_elementwise(
        &mut self,
        output: &mut DeviceAllocationViewMut<'_, ReferenceAllocation>,
        values: &[f32],
        bytes: u64,
    ) -> Result<(), BackendError> {
        let serial = output.allocation_mut().serial;
        let offset = output.offset();
        let primitive = Primitive::RoundedElementwise;
        match self.numerical_begin(primitive, Stage::Execute, Some(serial), offset, bytes) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        match write_f32(output, values) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        self.numerical_finish(primitive, Stage::Execute, Some(serial), offset, bytes)
    }
}
