use super::super::*;

impl IndexerScoreExecutionBackend for RocmDeviceMemory {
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
        let q = match source(&query) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let w = match source(&head_weights) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let r = match source(&index_rows) {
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
        let qat = u32::from(g.numerics() == IndexerNumerics::UpstreamQat);
        // SAFETY: checked geometry proves exact aligned F32 spans for the query,
        // head weights, index rows and the one-score-per-row output on the bound
        // device; the output is a unique exclusive borrow. Owners survive
        // launch and sync.
        let value = unsafe {
            ffi::atlas_hip_indexer_score_v1(
                q,
                query.offset(),
                w,
                head_weights.offset(),
                r,
                index_rows.offset(),
                g.heads(),
                g.head_dim(),
                g.rows(),
                qat,
                y,
                offset,
            )
        };
        status(Primitive::IndexerScore, Stage::Execute, value)
    }
    fn synchronize_indexer_score(&mut self) -> Result<(), BackendError> {
        self.synchronize_numerical(Primitive::IndexerScore)
    }
}
