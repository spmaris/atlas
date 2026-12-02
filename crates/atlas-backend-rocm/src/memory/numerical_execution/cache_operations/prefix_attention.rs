use super::super::*;

impl PrefixAttentionExecutionBackend for RocmDeviceMemory {
    fn execute_prefix_attention(
        &mut self,
        query: DeviceAllocationView<'_, Self::Allocation>,
        keys: DeviceAllocationView<'_, Self::Allocation>,
        values: DeviceAllocationView<'_, Self::Allocation>,
        g: PrefixAttentionGeometry,
        mut output: DeviceAllocationViewMut<'_, Self::Allocation>,
    ) -> Result<(), BackendError> {
        match g.validate(self.device.id(), &query, &keys, &values, &output) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        let q = match source(&query) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let k = match source(&keys) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let v = match source(&values) {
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
        // SAFETY: checked geometry proves exact aligned spans for the query, both
        // `keys`-row planes and the one-row output on the bound device; the staged
        // output is a unique exclusive borrow. Owners survive launch and sync.
        let value = unsafe {
            ffi::atlas_hip_prefix_attention_v1(
                q,
                query.offset(),
                k,
                keys.offset(),
                v,
                values.offset(),
                g.heads(),
                g.head_dimension(),
                g.keys(),
                y,
                offset,
            )
        };
        status(Primitive::PrefixAttention, Stage::Execute, value)
    }
    fn synchronize_prefix_attention(&mut self) -> Result<(), BackendError> {
        self.synchronize_numerical(Primitive::PrefixAttention)
    }
}
