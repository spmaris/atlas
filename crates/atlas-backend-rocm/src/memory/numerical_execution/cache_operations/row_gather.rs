use super::super::*;

impl RowGatherExecutionBackend for RocmDeviceMemory {
    fn execute_row_gather(
        &mut self,
        from: DeviceAllocationView<'_, Self::Allocation>,
        indices: &[u32],
        g: RowGatherGeometry,
        mut to: DeviceAllocationViewMut<'_, Self::Allocation>,
    ) -> Result<(), BackendError> {
        match g.validate(self.device.id(), &from, indices, &to) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        let origin = match source(&from) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let offset = to.offset();
        let target = match destination(&mut to) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        match bind_device(self.ordinal) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        // SAFETY: validated spans hold exactly `source_rows` and `count` rows in
        // two distinct live allocations (a shared and a unique borrow) on the
        // bound device; `indices` holds `count` entries, each below
        // `source_rows`, and the bridge copies them into the launch arguments
        // before returning. Owners survive the launch and its synchronization.
        let value = unsafe {
            ffi::atlas_hip_row_gather_v1(
                origin,
                from.offset(),
                g.source_rows(),
                indices.as_ptr(),
                g.count(),
                g.row_bytes(),
                target,
                offset,
            )
        };
        status(Primitive::RowGather, Stage::Execute, value)
    }
    fn synchronize_row_gather(&mut self) -> Result<(), BackendError> {
        self.synchronize_numerical(Primitive::RowGather)
    }
}
