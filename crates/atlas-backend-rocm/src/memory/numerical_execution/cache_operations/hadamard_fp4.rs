use super::super::*;

impl HadamardFp4ExecutionBackend for RocmDeviceMemory {
    fn execute_hadamard_fp4(
        &mut self,
        mut rows: DeviceAllocationViewMut<'_, Self::Allocation>,
        g: HadamardFp4Geometry,
    ) -> Result<(), BackendError> {
        match g.validate(self.device.id(), &rows) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        let offset = rows.offset();
        let span = match destination(&mut rows) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        match bind_device(self.ordinal) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        let qat = u32::from(g.numerics() == IndexerNumerics::UpstreamQat);
        // SAFETY: checked geometry proves an aligned span of exactly
        // `rows * row_len` F32 inside a live allocation on the bound device,
        // held as a unique borrow; the owner survives launch and sync.
        let value = unsafe {
            ffi::atlas_hip_hadamard_fp4_v1(span, offset, g.rows(), g.row_len(), g.scale(), qat)
        };
        status(Primitive::HadamardFp4, Stage::Execute, value)
    }
    fn synchronize_hadamard_fp4(&mut self) -> Result<(), BackendError> {
        self.synchronize_numerical(Primitive::HadamardFp4)
    }
}
