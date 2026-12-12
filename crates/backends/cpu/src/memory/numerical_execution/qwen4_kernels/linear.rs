use super::*;
use crate::qwen4::{gated_add, glu, matvec};

impl SequentialLinearExecutionBackend for ReferenceDeviceMemory {
    fn execute_sequential_linear(
        &mut self,
        input: DeviceAllocationView<'_, Self::Allocation>,
        weights: DeviceAllocationView<'_, Self::Allocation>,
        row_scales: Option<DeviceAllocationView<'_, Self::Allocation>>,
        input_features: u64,
        output_features: u64,
        stored_weight_dtype: StoredDType,
        precision: atlas_core::ActivationPrecision,
        mut output: DeviceAllocationViewMut<'_, Self::Allocation>,
    ) -> Result<(), BackendError> {
        let geometry = match qwen4::validate_sequential_linear(
            self.device.id(),
            &input,
            &weights,
            row_scales.as_ref(),
            input_features,
            output_features,
            stored_weight_dtype,
            &output,
        ) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let x = match read_f32(&input) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let w = match read_matrix(&weights, row_scales.as_ref(), stored_weight_dtype) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let (rows, cols) = match (usize_of(output_features), usize_of(input_features)) {
            (Ok(r), Ok(c)) => (r, c),
            (Err(e), _) | (_, Err(e)) => return Err(e),
        };
        let serial = output.allocation_mut().serial;
        let offset = output.offset();
        let bytes = geometry.output_bytes();
        match self.numerical_begin(
            Primitive::SequentialLinear,
            Stage::Execute,
            Some(serial),
            offset,
            bytes,
        ) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        let y = matvec(w, 0, rows, cols, &x, rounding(precision), self.summation);
        match write_f32(&mut output, &y) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        self.numerical_finish(
            Primitive::SequentialLinear,
            Stage::Execute,
            Some(serial),
            offset,
            bytes,
        )
    }
}

impl SequentialLinearGroupBackend for ReferenceDeviceMemory {
    fn execute_sequential_linear_group(
        &mut self,
        input: DeviceAllocationView<'_, Self::Allocation>,
        segments: &mut [SequentialLinearSegment<'_, Self::Allocation>],
        input_features: u64,
        stored_weight_dtype: StoredDType,
        precision: atlas_core::ActivationPrecision,
    ) -> Result<(), BackendError> {
        match qwen4::validate_sequential_linear_group(
            self.device.id(),
            &input,
            segments,
            input_features,
            stored_weight_dtype,
        ) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        execute_segments_individually(
            self,
            &input,
            segments,
            input_features,
            stored_weight_dtype,
            precision,
        )
    }
}

impl GluLinearGatedAddBackend for ReferenceDeviceMemory {
    fn execute_glu_linear_gated_add(
        &mut self,
        gate: DeviceAllocationView<'_, Self::Allocation>,
        up: DeviceAllocationView<'_, Self::Allocation>,
        weights: DeviceAllocationView<'_, Self::Allocation>,
        row_scales: Option<DeviceAllocationView<'_, Self::Allocation>>,
        input_features: u64,
        output_features: u64,
        stored_weight_dtype: StoredDType,
        precision: atlas_core::ActivationPrecision,
        base: DeviceAllocationView<'_, Self::Allocation>,
        logit: DeviceAllocationView<'_, Self::Allocation>,
        mut output: DeviceAllocationViewMut<'_, Self::Allocation>,
    ) -> Result<(), BackendError> {
        match qwen4::validate_glu_linear_gated_add(
            self.device.id(),
            &gate,
            &up,
            &weights,
            row_scales.as_ref(),
            input_features,
            output_features,
            stored_weight_dtype,
            &base,
            &logit,
            &output,
        ) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        let (g, u, b, l) = match (
            read_f32(&gate),
            read_f32(&up),
            read_f32(&base),
            read_f32(&logit),
        ) {
            (Ok(g), Ok(u), Ok(b), Ok(l)) => (g, u, b, l),
            (Err(e), ..) | (_, Err(e), ..) | (_, _, Err(e), _) | (.., Err(e)) => return Err(e),
        };
        let w = match read_matrix(&weights, row_scales.as_ref(), stored_weight_dtype) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let (rows, cols) = match (usize_of(output_features), usize_of(input_features)) {
            (Ok(r), Ok(c)) => (r, c),
            (Err(e), _) | (_, Err(e)) => return Err(e),
        };
        let r = rounding(precision);
        let activation = glu(&g, &u, r);
        let projected = matvec(w, 0, rows, cols, &activation, r, self.summation);
        let values = gated_add(&b, &projected, l[0], r);
        self.finish_elementwise(&mut output, &values, output_features * 4)
    }
}
