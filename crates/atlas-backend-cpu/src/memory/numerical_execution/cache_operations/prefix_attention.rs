use super::super::*;

impl PrefixAttentionExecutionBackend for ReferenceDeviceMemory {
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
            Ok(v) => f32_vec(v),
            Err(e) => return Err(e),
        };
        let k = match source(&keys) {
            Ok(v) => f32_vec(v),
            Err(e) => return Err(e),
        };
        let v = match source(&values) {
            Ok(v) => f32_vec(v),
            Err(e) => return Err(e),
        };
        let serial = output.allocation_mut().serial;
        let offset = output.offset();
        match self.numerical_begin(
            Primitive::PrefixAttention,
            Stage::Execute,
            Some(serial),
            offset,
            g.query_bytes(),
        ) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        let y = crate::prefix_attention::reference_prefix_attention(g, &q, &k, &v);
        match destination(&mut output) {
            Ok(bytes) => put_all(bytes, &y),
            Err(e) => return Err(e),
        }
        self.numerical_finish(
            Primitive::PrefixAttention,
            Stage::Execute,
            Some(serial),
            offset,
            g.query_bytes(),
        )
    }
    fn synchronize_prefix_attention(&mut self) -> Result<(), BackendError> {
        self.numerical_sync(Primitive::PrefixAttention)
    }
}
