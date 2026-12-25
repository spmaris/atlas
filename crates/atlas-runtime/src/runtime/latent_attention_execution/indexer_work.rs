//! The keys of an indexed layer's attention: the window rows, then the main
//! compressed rows the indexer selects, in selection order.
//!
//! Order: head weights, scores of every visible indexer compressed row, the
//! bounded score readback, the host top-k, then one device copy of the window
//! rows and one row gather of the selected rows into one contiguous key
//! activation. The visible rows are `0..(position + 1) / ratio`, including the
//! pending row of a group this step completes.

use super::compressor_work::row_view;
use super::*;

#[cfg(test)]
pub(super) struct CapturedSelection {
    pub(super) position: u64,
    pub(super) scores: Vec<f32>,
    pub(super) selected: Vec<u32>,
}

#[cfg(test)]
thread_local! {
    pub(super) static CAPTURED: std::cell::RefCell<Vec<CapturedSelection>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

pub(super) fn executed(
    measurements: &mut crate::observability::ExecutionMeasurements,
    started: Instant,
    result: Result<(), BackendError>,
    operation: usize,
) -> Result<(), RuntimeError> {
    add_execution(measurements, started);
    match result {
        Ok(()) => Ok(()),
        Err(e) => Err(backend(operation, NumericalExecutionOperation::Execute, e)),
    }
}

pub(super) fn synchronized(
    measurements: &mut crate::observability::ExecutionMeasurements,
    started: Instant,
    result: Result<(), BackendError>,
    operation: usize,
) -> Result<(), RuntimeError> {
    crate::observability::add_time(
        &mut measurements.synchronization_nanoseconds,
        started.elapsed().as_nanos(),
        &mut measurements.measurement_saturated,
    );
    match result {
        Ok(()) => Ok(()),
        Err(e) => Err(backend(
            operation,
            NumericalExecutionOperation::Synchronize,
            e,
        )),
    }
}

impl CompressorRun {
    pub(super) fn visible_rows(self) -> u64 {
        self.committed_compressed + u64::from(self.group_first.is_some())
    }
}

/// The rows of a compressed cache a step sees: the committed rows plus the
/// pending row when this step completes a group.
pub(super) fn visible_rows_view<A: DeviceAllocation>(
    store: &KvCacheStore<A>,
    cache: KvCacheId,
    (completes, visible): (bool, u64),
    operation: usize,
) -> Result<DeviceAllocationView<'_, A>, RuntimeError> {
    if completes {
        return match store.pending_key_value_rows_view(cache, 0) {
            Ok(v) => Ok(v),
            Err(e) => Err(kv_view_error(operation, cache, e)),
        };
    }
    // A cache another layer fills may already hold rows of later positions.
    match store.committed_key_value_rows_view(cache, visible) {
        Ok(v) => Ok(v),
        Err(e) => Err(kv_view_error(operation, cache, e)),
    }
}

impl<B> Runtime<B>
where
    B: ModelBackend,
{
    pub(super) fn build_indexed_keys(
        &mut self,
        operation: usize,
        execution: ExecutionContext,
        c: &CheckedLatentAttention,
        run: CompressorRun,
        slots: &mut [Option<ActivationId>; SLOTS],
        measurements: &mut crate::observability::ExecutionMeasurements,
    ) -> Result<ActivationId, RuntimeError> {
        let (indexer, main, (main_cache, index_cache)) = match (
            &c.indexer,
            &c.compressor,
            (run.compressed, run.indexer.and_then(|i| i.compressed)),
        ) {
            (Some(i), Some(m), (Some(a), Some(b))) => (i, m, (a, b)),
            _ => return Err(contract(operation)),
        };
        let q = &indexer.query;
        let visible = run.visible_rows();
        let completes = run.group_first.is_some();
        let keys = (index_cache, completes, visible);
        let host = match self.index_scores(operation, execution, c, keys, slots, measurements) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let k = match usize::try_from(q.top_k) {
            Ok(v) => v,
            Err(_) => return Err(contract(operation)),
        };
        let selected = match super::indexer_select::select_top_k(&host, k) {
            Some(v) => v,
            None => {
                return Err(kv_error(KvAttentionError::IndexerScoreUnordered {
                    operation,
                    position: execution.token_position().value(),
                }));
            }
        };
        #[cfg(test)]
        CAPTURED.with(|captured| {
            captured.borrow_mut().push(CapturedSelection {
                position: execution.token_position().value(),
                scores: host.clone(),
                selected: selected.clone(),
            });
        });
        let width = match main.keys.checked_mul(c.plan.head_dimension()) {
            Some(v) => v,
            None => return Err(contract(operation)),
        };
        let pending = match self.stage_activation(operation, execution, width, |this, staged| {
            let output = match staged.allocation_mut(0) {
                Some(v) => v,
                None => return Err(contract(operation)),
            };
            this.gather_selected(
                operation,
                (run, main_cache, visible),
                &selected,
                output,
                c,
                measurements,
            )
        }) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let id = match self.publish_attention(operation, execution, pending) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        slots[GATHERED_SLOT] = Some(id);
        Ok(id)
    }

    /// The scores of the first `visible` index rows of `cache` for this
    /// position's query, read back to the host. `completes` tells that the last
    /// of them is still pending.
    pub(super) fn index_scores(
        &mut self,
        operation: usize,
        execution: ExecutionContext,
        c: &CheckedLatentAttention,
        (index_cache, completes, visible): (KvCacheId, bool, u64),
        slots: &mut [Option<ActivationId>; SLOTS],
        measurements: &mut crate::observability::ExecutionMeasurements,
    ) -> Result<Vec<f32>, RuntimeError> {
        let q = match c.index_query() {
            Some(v) => v,
            None => return Err(contract(operation)),
        };
        match self.build_head_weights(operation, execution, c, slots, measurements) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        let (query, weights) = match (slots[INDEXER_QUERY_SLOT], slots[INDEXER_WEIGHTS_SLOT]) {
            (Some(a), Some(b)) => (a, b),
            _ => return Err(contract(operation)),
        };
        let scores = match self.indexer_intermediate(
            operation,
            execution,
            visible,
            slots,
            INDEXER_SCORES_SLOT,
            |this, output| {
                let at = (this.device_memory.device().id(), operation);
                let geometry =
                    match IndexerScoreGeometry::new(q.heads, q.head_dim, visible, q.numerics) {
                        Ok(v) => v,
                        Err(e) => {
                            return Err(backend(
                                operation,
                                NumericalExecutionOperation::Execute,
                                e,
                            ));
                        }
                    };
                let qv = match row_view(&this.activation_store, query, q.heads * q.head_dim, at) {
                    Ok(v) => v,
                    Err(e) => return Err(e),
                };
                let wv = match row_view(&this.activation_store, weights, q.heads, at) {
                    Ok(v) => v,
                    Err(e) => return Err(e),
                };
                let out = match DeviceAllocationViewMut::new(&mut *output, 0, visible * 4) {
                    Ok(v) => v,
                    Err(e) => {
                        return Err(backend(operation, NumericalExecutionOperation::Execute, e));
                    }
                };
                let rows = match visible_rows_view(
                    &this.kv_cache_store,
                    index_cache,
                    (completes, visible),
                    operation,
                ) {
                    Ok(v) => v,
                    Err(e) => return Err(e),
                };
                let started = Instant::now();
                let ran = this
                    .device_memory
                    .execute_indexer_score(qv, wv, rows, geometry, out);
                match executed(measurements, started, ran, operation) {
                    Ok(()) => {}
                    Err(e) => return Err(e),
                }
                let started = Instant::now();
                let synced = wait_unless_deferred(measurements.defer, || this.device_memory.wait());
                synchronized(measurements, started, synced, operation)
            },
        ) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        for slot in [INDEXER_QUERY_SLOT, INDEXER_WEIGHTS_SLOT] {
            match self.retire_attention(slots, slot) {
                Ok(()) => {}
                Err(e) => return Err(e),
            }
        }
        let count = match usize::try_from(visible) {
            Ok(v) => v,
            Err(_) => return Err(contract(operation)),
        };
        let mut host = vec![0.0_f32; count];
        let device = self.device_memory.device().id();
        let source = match row_view(&self.activation_store, scores, visible, (device, operation)) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let started = Instant::now();
        let read = self.device_memory.read_f32_slice(source, &mut host);
        match executed(measurements, started, read, operation) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        let started = Instant::now();
        let synced = self.device_memory.wait();
        match synchronized(measurements, started, synced, operation) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        // The readback wait doubles as the barrier of a token window.
        match self.release_after_wait() {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        match self.retire_attention(slots, INDEXER_SCORES_SLOT) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        Ok(host)
    }

    fn gather_selected(
        &mut self,
        operation: usize,
        (run, cache, visible): (CompressorRun, KvCacheId, u64),
        selected: &[u32],
        output: &mut B::Allocation,
        c: &CheckedLatentAttention,
        measurements: &mut crate::observability::ExecutionMeasurements,
    ) -> Result<(), RuntimeError> {
        let row_bytes = match c.plan.head_dimension().checked_mul(4) {
            Some(v) => v,
            None => return Err(contract(operation)),
        };
        let completes = run.group_first.is_some();
        let source =
            match visible_rows_view(&self.kv_cache_store, cache, (completes, visible), operation) {
                Ok(v) => v,
                Err(e) => return Err(e),
            };
        let window = match self
            .kv_cache_store
            .pending_key_value_rows_view(run.window, run.first_row)
        {
            Ok(v) => v,
            Err(e) => return Err(kv_view_error(operation, run.window, e)),
        };
        let window_bytes = window.length();
        let count = match u64::try_from(selected.len()) {
            Ok(v) => v,
            Err(_) => return Err(contract(operation)),
        };
        let total = match count
            .checked_mul(row_bytes)
            .and_then(|v| v.checked_add(window_bytes))
        {
            Some(v) => v,
            None => return Err(contract(operation)),
        };
        if source.length() != visible * row_bytes
            || Some(total) != c.compressor.as_ref().map(|m| m.keys * row_bytes)
        {
            return Err(contract(operation));
        }
        let geometry = match RowGatherGeometry::new(row_bytes, visible, count) {
            Ok(v) => v,
            Err(e) => return Err(backend(operation, NumericalExecutionOperation::Execute, e)),
        };
        let copy_to = match DeviceAllocationViewMut::new(&mut *output, 0, window_bytes) {
            Ok(v) => v,
            Err(e) => return Err(backend(operation, NumericalExecutionOperation::Execute, e)),
        };
        let started = Instant::now();
        let ran = self.device_memory.execute_device_copy(window, copy_to);
        match executed(measurements, started, ran, operation) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        let started = Instant::now();
        let synced = wait_unless_deferred(measurements.defer, || self.device_memory.wait());
        match synchronized(measurements, started, synced, operation) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        let gather_to =
            match DeviceAllocationViewMut::new(&mut *output, window_bytes, count * row_bytes) {
                Ok(v) => v,
                Err(e) => {
                    return Err(backend(operation, NumericalExecutionOperation::Execute, e));
                }
            };
        let started = Instant::now();
        let ran = self
            .device_memory
            .execute_row_gather(source, selected, geometry, gather_to);
        match executed(measurements, started, ran, operation) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        let started = Instant::now();
        let synced = wait_unless_deferred(measurements.defer, || self.device_memory.wait());
        synchronized(measurements, started, synced, operation)
    }
}
