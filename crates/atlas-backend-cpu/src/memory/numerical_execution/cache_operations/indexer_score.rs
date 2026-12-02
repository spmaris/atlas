use super::super::*;

impl IndexerScoreExecutionBackend for ReferenceDeviceMemory {
    fn execute_indexer_score(
        &mut self,
        query: DeviceAllocationView<'_, Self::Allocation>,
        head_weights: DeviceAllocationView<'_, Self::Allocation>,
        index_rows: DeviceAllocationView<'_, Self::Allocation>,
        g: IndexerScoreGeometry,
        mut output: DeviceAllocationViewMut<'_, Self::Allocation>,
    ) -> Result<(), BackendError> {
        match g.validate(
            self.device.id(),
            &query,
            &head_weights,
            &index_rows,
            &output,
        ) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        let head_dim = match device_length_to_usize(g.head_dim()) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let q = match source(&query) {
            Ok(bytes) => f32_vec(bytes),
            Err(e) => return Err(e),
        };
        let w = match source(&head_weights) {
            Ok(bytes) => f32_vec(bytes),
            Err(e) => return Err(e),
        };
        let rows = match source(&index_rows) {
            Ok(bytes) => f32_vec(bytes),
            Err(e) => return Err(e),
        };
        let serial = output.allocation_mut().serial;
        let offset = output.offset();
        match self.numerical_begin(
            Primitive::IndexerScore,
            Stage::Execute,
            Some(serial),
            offset,
            g.output_bytes(),
        ) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        let y = crate::indexer::reference_indexer_score(head_dim, g.numerics(), &q, &w, &rows);
        match destination(&mut output) {
            Ok(bytes) => put_all(bytes, &y),
            Err(e) => return Err(e),
        }
        self.numerical_finish(
            Primitive::IndexerScore,
            Stage::Execute,
            Some(serial),
            offset,
            g.output_bytes(),
        )
    }
    fn synchronize_indexer_score(&mut self) -> Result<(), BackendError> {
        self.numerical_sync(Primitive::IndexerScore)
    }
}
