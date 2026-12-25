use super::super::*;

impl CompressorPoolExecutionBackend for RocmDeviceMemory {
    fn execute_compressor_pool(
        &mut self,
        values: DeviceAllocationView<'_, Self::Allocation>,
        scores: DeviceAllocationView<'_, Self::Allocation>,
        position_bias: Option<DeviceAllocationView<'_, Self::Allocation>>,
        g: CompressorPoolGeometry,
        mut output: DeviceAllocationViewMut<'_, Self::Allocation>,
    ) -> Result<(), BackendError> {
        match g.validate(
            self.device.id(),
            &values,
            &scores,
            position_bias.as_ref(),
            &output,
        ) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        let v = match source(&values) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let s = match source(&scores) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        // A null bias makes the kernel pool by the scores alone.
        let (b, bias_offset) = match &position_bias {
            Some(bias) => match source(bias) {
                Ok(v) => (v, bias.offset()),
                Err(e) => return Err(e),
            },
            None => (std::ptr::null(), 0),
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
        let bias_bf16 = u32::from(g.bias_dtype() == Some(StoredDType::Bf16));
        // SAFETY: checked geometry proves exact aligned spans for the two F32
        // planes, the bias plane in its dtype (null if there is none) and the one-row output on the bound
        // device; the output is a unique exclusive borrow. Owners survive launch
        // and sync.
        let value = unsafe {
            ffi::atlas_hip_compressor_pool_v1(
                v,
                values.offset(),
                s,
                scores.offset(),
                b,
                bias_offset,
                bias_bf16,
                g.ratio(),
                g.width(),
                y,
                offset,
            )
        };
        status(Primitive::CompressorPool, Stage::Execute, value)
    }
}
