use super::*;

impl RowAccumulationExecutionBackend for ReferenceDeviceMemory {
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
        let c = match source(&contributions) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let n = match device_length_to_usize(geometry.features()) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let offset = sums.offset();
        let bytes = geometry.sum_bytes();
        let serial = sums.allocation_mut().serial;
        match self.numerical_begin(
            Primitive::Residual,
            Stage::Execute,
            Some(serial),
            offset,
            bytes,
        ) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        let y = match destination(&mut sums) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        for (k, contribution) in rows.iter().enumerate() {
            let target = contribution.row() as usize * n;
            for i in 0..n {
                let value = f32_at(c, k * n + i);
                match contribution {
                    RowContribution::First { .. } => put(y, target + i, value),
                    RowContribution::Next { .. } => {
                        put(y, target + i, f32_at(y, target + i) + value);
                    }
                }
            }
        }
        self.numerical_finish(
            Primitive::Residual,
            Stage::Execute,
            Some(serial),
            offset,
            bytes,
        )
    }
}
