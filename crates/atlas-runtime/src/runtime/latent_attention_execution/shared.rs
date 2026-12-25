//! Latent attention over the window and compressed rows that this or an earlier
//! layer made, of which this or an earlier layer chose some.
//!
//! Order within a step, as in the reference: the window row; in the owner of the
//! rows, the row and index key of the group this position completes; the choice
//! of rows, by scoring every visible key or by taking over an earlier layer's
//! choice; the attention over the window rows, oldest first, and the chosen
//! rows in ascending order. The top-k and the candidate blocks are decided on
//! the host from the scores a backend computed.

use atlas_core::SelectionSource;

use super::compressor_work::{float_view, row_view};
use super::indexer_select::{candidate_rows, select_rows};
use super::indexer_work::{executed, synchronized, visible_rows_view};
use super::shared_checks::SharedRun;
use super::shared_rows::At;
use super::*;
use crate::LayerSelection;
use crate::observability::ExecutionMeasurements;

impl<B> Runtime<B>
where
    B: ModelBackend,
{
    pub(in crate::runtime) fn execute_shared_attention(
        &mut self,
        operation: usize,
        input: OperationInput,
        selections: &mut PositionSelections,
        m: &mut ExecutionMeasurements,
    ) -> Result<SchedulerActionOutcome, RuntimeError> {
        let checked = match self.validate_latent_attention(operation, input) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let (window, rows) = match input {
            OperationInput::ActivationWithSharedRows { window, rows, .. } => (window, rows),
            _ => return Err(contract(operation)),
        };
        let execution = input.execution();
        let caches = (window, rows);
        let run = match self.validate_shared_caches(operation, &checked, caches, execution) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let owned = checked.shared.as_ref().and_then(|s| s.owned.as_ref());
        let extended = run.extended(owned);
        self.execute_extending_attention(
            (operation, execution),
            &checked,
            (window, &extended),
            LatentKeys::Shared(run, selections),
            m,
        )
    }

    /// Everything between the rotated queries `run.1` and the attention output.
    pub(super) fn attend_shared_rows(
        &mut self,
        (operation, execution): At,
        c: &CheckedLatentAttention,
        (run, query): (SharedRun, ActivationId),
        selections: &mut PositionSelections,
        slots: &mut [Option<ActivationId>; SLOTS],
        m: &mut ExecutionMeasurements,
    ) -> Result<ActivationId, RuntimeError> {
        let shared = match &c.shared {
            Some(v) => v,
            None => return Err(contract(operation)),
        };
        let normalized = match slots[6] {
            Some(v) => v,
            None => return Err(contract(operation)),
        };
        let row = (run.window, c.key_value_rotary, Side::Main);
        match self.write_key_value_row(operation, c, row, normalized, m) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        match self.retire_attention(slots, 6) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        let at = (operation, execution);
        if let Some(owned) = &shared.owned {
            match self.make_shared_rows(at, c, (owned, run), slots, m) {
                Ok(()) => {}
                Err(e) => return Err(e),
            }
        }
        let chosen_by = match shared.selection {
            SelectionSource::Layer(layer) => layer,
            SelectionSource::Own { .. } => {
                match self.choose_rows(at, c, run, selections, slots, m) {
                    Ok(selection) => selections.insert(run.layer, selection),
                    Err(e) => return Err(e),
                }
                run.layer
            }
        };
        let rows = match selections.layer(chosen_by) {
            Some(selection) => selection.rows.as_slice(),
            None => {
                return Err(kv_error(KvAttentionError::SelectionMissing {
                    operation,
                    position: execution.token_position().value(),
                    source_layer: chosen_by,
                }));
            }
        };
        let (gathered, keys) = match self.gather_shared_rows(at, c, (run, rows), slots, m) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        self.attend_gathered(at, c, (query, gathered, keys), slots, m)
    }

    /// This layer's own choice among the visible rows.
    fn choose_rows(
        &mut self,
        (operation, execution): At,
        c: &CheckedLatentAttention,
        run: SharedRun,
        selections: &PositionSelections,
        slots: &mut [Option<ActivationId>; SLOTS],
        m: &mut ExecutionMeasurements,
    ) -> Result<LayerSelection, RuntimeError> {
        let position = execution.token_position().value();
        let (shared, top_k) = match (&c.shared, c.index_query()) {
            (Some(shared), Some(query)) => (shared, query.top_k),
            _ => return Err(contract(operation)),
        };
        let candidates = match shared.restricted_by() {
            None => None,
            Some(source_layer) => match selections.layer(source_layer) {
                Some(LayerSelection {
                    candidates: Some(candidates),
                    ..
                }) => Some(candidates.as_slice()),
                _ => {
                    return Err(kv_error(KvAttentionError::SelectionMissing {
                        operation,
                        position,
                        source_layer,
                    }));
                }
            },
        };
        let scores = if run.visible == 0 {
            Vec::new()
        } else {
            let keys = match run.caches.index_keys {
                Some(cache) => (cache, run.completes(), run.visible),
                None => return Err(contract(operation)),
            };
            match self.index_scores(operation, execution, c, keys, slots, m) {
                Ok(v) => v,
                Err(e) => return Err(e),
            }
        };
        let k = match usize::try_from(top_k) {
            Ok(v) => v,
            Err(_) => return Err(contract(operation)),
        };
        let kept = match shared.produces() {
            Some((blocks, block)) => candidate_rows(&scores, blocks, block).map(Some),
            None => Some(None),
        };
        match (select_rows(&scores, candidates, k), kept) {
            (Some(rows), Some(candidates)) => Ok(LayerSelection { rows, candidates }),
            _ => Err(kv_error(KvAttentionError::IndexerScoreUnordered {
                operation,
                position,
            })),
        }
    }

    /// Copies the window rows and then the chosen rows into one activation;
    /// returns it with its number of rows.
    fn gather_shared_rows(
        &mut self,
        (operation, execution): At,
        c: &CheckedLatentAttention,
        (run, chosen): (SharedRun, &[u32]),
        slots: &mut [Option<ActivationId>; SLOTS],
        m: &mut ExecutionMeasurements,
    ) -> Result<(ActivationId, u64), RuntimeError> {
        let width = c.plan.head_dimension();
        let failed = |e: BackendError| backend(operation, NumericalExecutionOperation::Execute, e);
        let windowed = execution.token_position().value() + 1 - run.first_row;
        let keys = windowed + chosen.len() as u64;
        let elements = match keys.checked_mul(width) {
            Some(v) => v,
            None => return Err(contract(operation)),
        };
        let fill = |this: &mut Self, output: &mut B::Allocation| {
            let store = &this.kv_cache_store;
            let window = match store.pending_key_value_rows_view(run.window, run.first_row) {
                Ok(v) => v,
                Err(e) => return Err(kv_view_error(operation, run.window, e)),
            };
            let window_bytes = window.length();
            if window_bytes != windowed * width * 4 {
                return Err(contract(operation));
            }
            let out = match DeviceAllocationViewMut::new(&mut *output, 0, window_bytes) {
                Ok(v) => v,
                Err(e) => return Err(failed(e)),
            };
            let started = Instant::now();
            let ran = this.device_memory.execute_device_copy(window, out);
            match executed(m, started, ran, operation) {
                Ok(()) => {}
                Err(e) => return Err(e),
            }
            if !chosen.is_empty() {
                let cache = match run.caches.rows {
                    Some(v) => v,
                    None => return Err(contract(operation)),
                };
                let seen = (run.completes(), run.visible);
                let source = match visible_rows_view(store, cache, seen, operation) {
                    Ok(v) => v,
                    Err(e) => return Err(e),
                };
                let count = chosen.len() as u64;
                let geometry = match RowGatherGeometry::new(width * 4, run.visible, count) {
                    Ok(v) => v,
                    Err(e) => return Err(failed(e)),
                };
                let bytes = count * width * 4;
                let out = match DeviceAllocationViewMut::new(&mut *output, window_bytes, bytes) {
                    Ok(v) => v,
                    Err(e) => return Err(failed(e)),
                };
                let started = Instant::now();
                let ran = (this.device_memory).execute_row_gather(source, chosen, geometry, out);
                match executed(m, started, ran, operation) {
                    Ok(()) => {}
                    Err(e) => return Err(e),
                }
            }
            let started = Instant::now();
            let waited = wait_unless_deferred(m.defer, || this.device_memory.wait());
            synchronized(m, started, waited, operation)
        };
        let gathered =
            self.indexer_intermediate(operation, execution, elements, slots, GATHERED_SLOT, fill);
        match gathered {
            Ok(id) => Ok((id, keys)),
            Err(e) => Err(e),
        }
    }

    fn attend_gathered(
        &mut self,
        (operation, execution): At,
        c: &CheckedLatentAttention,
        (query, gathered, keys): (ActivationId, ActivationId, u64),
        slots: &mut [Option<ActivationId>; SLOTS],
        m: &mut ExecutionMeasurements,
    ) -> Result<ActivationId, RuntimeError> {
        let plan = c.plan;
        let failed = |e: BackendError| backend(operation, NumericalExecutionOperation::Execute, e);
        let geometry = match SinkAttentionGeometry::new(
            plan.heads(),
            plan.head_dimension(),
            keys,
            c.sink.dtype,
        ) {
            Ok(v) if c.attention.bf16_rounding() => v.with_bf16_rounding(),
            Ok(v) => v,
            Err(e) => return Err(failed(e)),
        };
        let width = plan.query_width();
        let fill = |this: &mut Self, output: &mut B::Allocation| {
            let at = (this.device_memory.device().id(), operation);
            let q = match row_view(&this.activation_store, query, width, at) {
                Ok(v) => v,
                Err(e) => return Err(e),
            };
            let elements = keys * plan.head_dimension();
            let k = match row_view(&this.activation_store, gathered, elements, at) {
                Ok(v) => v,
                Err(e) => return Err(e),
            };
            let weights = &this.weights.device_store;
            let sinks = match float_view(weights, c.group, &c.sink, plan.heads(), at) {
                Ok(v) => v,
                Err(e) => return Err(e),
            };
            let out = match DeviceAllocationViewMut::new(&mut *output, 0, width * 4) {
                Ok(v) => v,
                Err(e) => return Err(failed(e)),
            };
            let started = Instant::now();
            let ran = (this.device_memory).execute_sink_attention(q, k, sinks, geometry, out);
            match executed(m, started, ran, operation) {
                Ok(()) => {}
                Err(e) => return Err(e),
            }
            let started = Instant::now();
            let waited = wait_unless_deferred(m.defer, || this.device_memory.wait());
            synchronized(m, started, waited, operation)
        };
        self.indexer_intermediate(operation, execution, width, slots, 8, fill)
    }
}
