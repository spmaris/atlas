//! One expert over the prompt rows that chose it (`native/atlas_expert_rows.hip`).
use super::*;
use atlas_backend::implementer::expert_rows::validate_gated_product_rows;

impl RocmDeviceMemory {
    pub(super) fn packed_f4_rows(
        &mut self,
        input: &PackedF4RowInput<'_, RocmAllocation>,
        weights: &DeviceAllocationView<'_, RocmAllocation>,
        scales: &DeviceAllocationView<'_, RocmAllocation>,
        geometry: PackedF4RowsGeometry,
        mut output: DeviceAllocationViewMut<'_, RocmAllocation>,
    ) -> Result<(), BackendError> {
        match geometry.validate(self.device.id(), input, weights, scales, &output) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        let x = match source(&input.values) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let (a, activation_offset, activation_block) = match &input.activation {
            Some(activation) => match source(&activation.scales) {
                Ok(v) => (v, activation.scales.offset(), activation.block),
                Err(e) => return Err(e),
            },
            None => (std::ptr::null(), 0, 0),
        };
        let w = match source(weights) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let s = match source(scales) {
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
        let product = geometry.product();
        // SAFETY: the geometry check proves the exact live spans of all operands on
        // the bound device, 1 to 64 row numbers and that each lies inside the input
        // block; the native side copies the numbers before it returns. The output is
        // the only mutable borrow, so it overlaps no input, and all owners outlive
        // the explicit synchronization.
        let value = unsafe {
            ffi::atlas_hip_packed_f4_rows_v1(
                x,
                input.values.offset(),
                a,
                activation_offset,
                activation_block,
                w,
                weights.offset(),
                s,
                scales.offset(),
                product.columns(),
                product.rows(),
                geometry.input_rows(),
                input.rows.as_ptr(),
                input.rows.len() as u32,
                y,
                offset,
            )
        };
        status(Primitive::PackedF4, Stage::Execute, value)
    }

    pub(super) fn gated_product_rows(
        &mut self,
        gate: &DeviceAllocationView<'_, RocmAllocation>,
        up: &DeviceAllocationView<'_, RocmAllocation>,
        features: u64,
        limit: f32,
        scales: &[f32],
        mut output: DeviceAllocationViewMut<'_, RocmAllocation>,
    ) -> Result<(), BackendError> {
        let device = self.device.id();
        match validate_gated_product_rows(device, gate, up, features, limit, scales, &output) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        let x = match source(gate) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let r = match source(up) {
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
        // SAFETY: the check above proves 1 to 64 finite scales and exact live F32
        // spans of that many rows on the bound device; the native side copies the
        // scales before it returns. The output is uniquely borrowed and all owners
        // outlive the explicit synchronization.
        let value = unsafe {
            ffi::atlas_hip_gated_product_rows_v1(
                x,
                gate.offset(),
                r,
                up.offset(),
                features,
                scales.as_ptr(),
                scales.len() as u32,
                limit,
                y,
                offset,
            )
        };
        status(Primitive::GatedProduct, Stage::Execute, value)
    }
}

impl RowAccumulationExecutionBackend for RocmDeviceMemory {
    fn execute_row_accumulation(
        &mut self,
        contributions: DeviceAllocationView<'_, Self::Allocation>,
        rows: &[RowContribution],
        geometry: RowAccumulationGeometry,
        mut sums: DeviceAllocationViewMut<'_, Self::Allocation>,
    ) -> Result<(), BackendError> {
        match geometry.validate(self.device.id(), &contributions, rows, &sums) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        let mut targets = [0_u32; MAX_EXPERT_ROWS];
        let mut first = 0_u64;
        for (position, (target, row)) in targets.iter_mut().zip(rows).enumerate() {
            *target = row.row();
            if matches!(row, RowContribution::First { .. }) {
                first |= 1 << position;
            }
        }
        let c = match source(&contributions) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let offset = sums.offset();
        let y = match destination(&mut sums) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        match bind_device(self.ordinal) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        // SAFETY: the geometry check proves the exact live F32 spans on the bound
        // device and 1 to 64 distinct target rows inside the sums, so no two threads
        // write one value; the native side copies the targets before it returns. The
        // sums are uniquely borrowed and all owners outlive the synchronization.
        let value = unsafe {
            ffi::atlas_hip_accumulate_rows_v1(
                c,
                contributions.offset(),
                geometry.features(),
                targets.as_ptr(),
                first,
                rows.len() as u32,
                y,
                offset,
                geometry.sum_rows(),
            )
        };
        status(Primitive::Residual, Stage::Execute, value)
    }
}
