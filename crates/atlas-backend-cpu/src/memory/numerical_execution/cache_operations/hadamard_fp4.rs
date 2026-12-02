use super::super::*;

impl HadamardFp4ExecutionBackend for ReferenceDeviceMemory {
    fn execute_hadamard_fp4(
        &mut self,
        mut rows: DeviceAllocationViewMut<'_, Self::Allocation>,
        g: HadamardFp4Geometry,
    ) -> Result<(), BackendError> {
        match g.validate(self.device.id(), &rows) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        let row_len = match device_length_to_usize(g.row_len()) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let serial = rows.allocation_mut().serial;
        let offset = rows.offset();
        match self.numerical_begin(
            Primitive::HadamardFp4,
            Stage::Execute,
            Some(serial),
            offset,
            g.bytes(),
        ) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        match destination(&mut rows) {
            Ok(bytes) => {
                let mut x = f32_vec(bytes);
                crate::indexer::reference_hadamard_fp4(&mut x, row_len, g.scale(), g.numerics());
                put_all(bytes, &x);
            }
            Err(e) => return Err(e),
        }
        self.numerical_finish(
            Primitive::HadamardFp4,
            Stage::Execute,
            Some(serial),
            offset,
            g.bytes(),
        )
    }
    fn synchronize_hadamard_fp4(&mut self) -> Result<(), BackendError> {
        self.numerical_sync(Primitive::HadamardFp4)
    }
}
