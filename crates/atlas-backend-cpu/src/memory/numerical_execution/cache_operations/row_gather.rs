use super::super::*;

impl RowGatherExecutionBackend for ReferenceDeviceMemory {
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
        let row = match device_length_to_usize(g.row_bytes()) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let mut staged: Vec<u8> = Vec::with_capacity(indices.len() * row);
        match source(&from) {
            Ok(bytes) => {
                for index in indices {
                    let start = match device_length_to_usize(u64::from(*index)) {
                        Ok(v) => v * row,
                        Err(e) => return Err(e),
                    };
                    staged.extend_from_slice(&bytes[start..start + row]);
                }
            }
            Err(e) => return Err(e),
        }
        let serial = to.allocation_mut().serial;
        let offset = to.offset();
        match self.numerical_begin(
            Primitive::RowGather,
            Stage::Execute,
            Some(serial),
            offset,
            g.destination_bytes(),
        ) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        match destination(&mut to) {
            Ok(bytes) => bytes.copy_from_slice(&staged),
            Err(e) => return Err(e),
        }
        self.numerical_finish(
            Primitive::RowGather,
            Stage::Execute,
            Some(serial),
            offset,
            g.destination_bytes(),
        )
    }
    fn synchronize_row_gather(&mut self) -> Result<(), BackendError> {
        self.numerical_sync(Primitive::RowGather)
    }
}
