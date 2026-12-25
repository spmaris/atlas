//! How the owner of compressed rows makes one: pool the group (or take its only
//! token), normalize, derive the index key from that latent while it is
//! unrotated, then rotate and quantize the row itself.

use super::compressor_work::{float_view, row_view};
use super::indexer_work::{executed, synchronized};
use super::shared_checks::{CheckedOwnedRows, SharedRun};
use super::*;
use crate::kv_cache_store::KvPlane;
use crate::observability::ExecutionMeasurements;

/// The token of one step.
pub(super) type At = (usize, ExecutionContext);

fn failed(operation: usize, source: BackendError) -> RuntimeError {
    backend(operation, NumericalExecutionOperation::Execute, source)
}

impl<B> Runtime<B>
where
    B: ModelBackend,
{
    /// Adds this position to its group and, if that completes it, writes the
    /// pending compressed row and index key.
    pub(super) fn make_shared_rows(
        &mut self,
        (operation, execution): At,
        c: &CheckedLatentAttention,
        (owned, run): (&CheckedOwnedRows, SharedRun),
        slots: &mut [Option<ActivationId>; SLOTS],
        m: &mut ExecutionMeasurements,
    ) -> Result<(), RuntimeError> {
        let at = (operation, execution);
        let (width, hidden) = (c.plan.head_dimension(), c.plan.hidden_size());
        if let (Some((gate, _)), Some(members)) = (&owned.pool, run.caches.members) {
            let planes = [(&owned.key_value, KvPlane::Key), (gate, KvPlane::Value)];
            match self.write_member_planes(operation, c, (members, width), planes, m) {
                Ok(()) => {}
                Err(e) => return Err(e),
            }
        }
        let first = match run.group_first {
            Some(value) => value,
            None => return Ok(()),
        };
        let pooled = match (&owned.pool, run.caches.members) {
            (Some((_, pool)), Some(members)) => {
                self.pool_members(at, c, (members, first, *pool), slots, m)
            }
            (None, None) => {
                let tensor = (&owned.key_value, hidden, width);
                self.project_row(at, c, tensor, (c.input, POOLED_SLOT), slots, m)
            }
            _ => Err(contract(operation)),
        };
        let pooled = match pooled {
            Ok(id) => id,
            Err(e) => return Err(e),
        };
        let norm = (&owned.norm, width);
        let latent = match self.normalize_row(at, c, norm, (pooled, POOLED_NORM_SLOT), slots, m) {
            Ok(id) => id,
            Err(e) => return Err(e),
        };
        match self.retire_attention(slots, POOLED_SLOT) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        if let Some(key) = &owned.index_key {
            let cache = match run.caches.index_keys {
                Some(cache) => cache,
                None => return Err(contract(operation)),
            };
            let tensor = (&key.weight, width, key.width);
            let projected =
                match self.project_row(at, c, tensor, (latent, INDEXER_TEMP_SLOT), slots, m) {
                    Ok(id) => id,
                    Err(e) => return Err(e),
                };
            let norm = (&key.norm, key.width);
            let normalized =
                match self.normalize_row(at, c, norm, (projected, POOLED_SLOT), slots, m) {
                    Ok(id) => id,
                    Err(e) => return Err(e),
                };
            let row = (key.rotary, key.width, key.fake);
            match self.write_rotated_row(operation, c, (cache, normalized), row, m) {
                Ok(()) => {}
                Err(e) => return Err(e),
            }
            for slot in [INDEXER_TEMP_SLOT, POOLED_SLOT] {
                match self.retire_attention(slots, slot) {
                    Ok(()) => {}
                    Err(e) => return Err(e),
                }
            }
        }
        let cache = match run.caches.rows {
            Some(cache) => cache,
            None => return Err(contract(operation)),
        };
        let row = (owned.rotary, width, owned.fake);
        match self.write_rotated_row(operation, c, (cache, latent), row, m) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        self.retire_attention(slots, POOLED_NORM_SLOT)
    }

    fn pool_members(
        &mut self,
        (operation, execution): At,
        c: &CheckedLatentAttention,
        (members, first, pool): (KvCacheId, u64, CompressorPoolGeometry),
        slots: &mut [Option<ActivationId>; SLOTS],
        m: &mut ExecutionMeasurements,
    ) -> Result<ActivationId, RuntimeError> {
        let width = pool.width();
        let fill = |this: &mut Self, output: &mut B::Allocation| {
            let store = &this.kv_cache_store;
            let plane = |plane| match store.pending_plane_range_view(members, plane, first) {
                Ok(view) => Ok(view),
                Err(e) => Err(kv_view_error(operation, members, e)),
            };
            let (values, scores) = match (plane(KvPlane::Key), plane(KvPlane::Value)) {
                (Ok(values), Ok(scores)) => (values, scores),
                (Err(e), _) | (_, Err(e)) => return Err(e),
            };
            let out = match DeviceAllocationViewMut::new(&mut *output, 0, width * 4) {
                Ok(view) => view,
                Err(e) => return Err(failed(operation, e)),
            };
            let started = Instant::now();
            let ran = (this.device_memory).execute_compressor_pool(values, scores, None, pool, out);
            match executed(m, started, ran, operation) {
                Ok(()) => this.settle_row(operation, c, (output, 0, width), m),
                Err(e) => Err(e),
            }
        };
        self.indexer_intermediate(operation, execution, width, slots, POOLED_SLOT, fill)
    }

    /// One dense product into `slot`, rounded like every stored activation.
    fn project_row(
        &mut self,
        (operation, execution): At,
        c: &CheckedLatentAttention,
        (tensor, columns, rows): (&Located, u64, u64),
        (input, slot): (ActivationId, usize),
        slots: &mut [Option<ActivationId>; SLOTS],
        m: &mut ExecutionMeasurements,
    ) -> Result<ActivationId, RuntimeError> {
        let fill = |this: &mut Self, output: &mut B::Allocation| {
            let at = (this.device_memory.device().id(), operation);
            let elements = match columns.checked_mul(rows) {
                Some(value) => value,
                None => return Err(contract(operation)),
            };
            let x = match row_view(&this.activation_store, input, columns, at) {
                Ok(view) => view,
                Err(e) => return Err(e),
            };
            let weights = &this.weights.device_store;
            let w = match float_view(weights, c.group, tensor, elements, at) {
                Ok(view) => view,
                Err(e) => return Err(e),
            };
            let out = match DeviceAllocationViewMut::new(&mut *output, 0, rows * 4) {
                Ok(view) => view,
                Err(e) => return Err(failed(operation, e)),
            };
            let started = Instant::now();
            let ran =
                (this.device_memory).execute_linear_to_f32(x, w, columns, rows, tensor.dtype, out);
            match executed(m, started, ran, operation) {
                Ok(()) => this.settle_row(operation, c, (output, 0, rows), m),
                Err(e) => Err(e),
            }
        };
        self.indexer_intermediate(operation, execution, rows, slots, slot, fill)
    }

    fn normalize_row(
        &mut self,
        (operation, execution): At,
        c: &CheckedLatentAttention,
        (norm, width): (&Located, u64),
        (input, slot): (ActivationId, usize),
        slots: &mut [Option<ActivationId>; SLOTS],
        m: &mut ExecutionMeasurements,
    ) -> Result<ActivationId, RuntimeError> {
        let epsilon = c.plan.epsilon();
        let fill = |this: &mut Self, output: &mut B::Allocation| {
            let at = (this.device_memory.device().id(), operation);
            let x = match row_view(&this.activation_store, input, width, at) {
                Ok(view) => view,
                Err(e) => return Err(e),
            };
            let w = match float_view(&this.weights.device_store, c.group, norm, width, at) {
                Ok(view) => view,
                Err(e) => return Err(e),
            };
            let out = match DeviceAllocationViewMut::new(&mut *output, 0, width * 4) {
                Ok(view) => view,
                Err(e) => return Err(failed(operation, e)),
            };
            let started = Instant::now();
            let ran = (this.device_memory)
                .execute_rms_normalization(x, w, width, norm.dtype, epsilon, out);
            match executed(m, started, ran, operation) {
                Ok(()) => this.settle_row(operation, c, (output, 0, width), m),
                Err(e) => Err(e),
            }
        };
        self.indexer_intermediate(operation, execution, width, slots, slot, fill)
    }

    /// Rotates `source` into the pending row of `cache` and quantizes it there.
    fn write_rotated_row(
        &mut self,
        operation: usize,
        c: &CheckedLatentAttention,
        (cache, source): (KvCacheId, ActivationId),
        (rotary, width, fake): (TailRotaryGeometry, u64, Option<KvFakeQuantizationGeometry>),
        m: &mut ExecutionMeasurements,
    ) -> Result<(), RuntimeError> {
        let at = (self.device_memory.device().id(), operation);
        let x = match row_view(&self.activation_store, source, width, at) {
            Ok(view) => view,
            Err(e) => return Err(e),
        };
        let (allocation, offset) = match self.kv_cache_store.pending_key_value_row_mut(cache) {
            Ok(value) => value,
            Err(e) => return Err(kv_view_error(operation, cache, e)),
        };
        let out = match DeviceAllocationViewMut::new(&mut *allocation, offset, width * 4) {
            Ok(view) => view,
            Err(e) => return Err(failed(operation, e)),
        };
        let started = Instant::now();
        let ran = self.device_memory.execute_tail_rotary(x, rotary, out);
        match executed(m, started, ran, operation) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        let rounds = c.qat.is_some_and(|qat| qat.bf16);
        settle(
            &mut self.device_memory,
            operation,
            (allocation, offset, width),
            (rounds, fake),
            m,
        )
    }

    fn settle_row(
        &mut self,
        operation: usize,
        c: &CheckedLatentAttention,
        row: (&mut B::Allocation, u64, u64),
        m: &mut ExecutionMeasurements,
    ) -> Result<(), RuntimeError> {
        let rounds = c.qat.is_some_and(|qat| qat.bf16);
        settle(&mut self.device_memory, operation, row, (rounds, None), m)
    }
}

/// Finishes a row a kernel just wrote: the wait, the BF16 rounding of the
/// reference's stored tensors, and the fake quantization, in place.
fn settle<B: ModelBackend>(
    memory: &mut B,
    operation: usize,
    (allocation, offset, elements): (&mut B::Allocation, u64, u64),
    (rounds, fake): (bool, Option<KvFakeQuantizationGeometry>),
    m: &mut ExecutionMeasurements,
) -> Result<(), RuntimeError> {
    let started = Instant::now();
    let waited = wait_unless_deferred(m.defer, || memory.wait());
    match synchronized(m, started, waited, operation) {
        Ok(()) => {}
        Err(e) => return Err(e),
    }
    if rounds {
        let mut timing = Timing {
            execution: &mut m.execution_nanoseconds,
            synchronization: &mut m.synchronization_nanoseconds,
            saturated: &mut m.measurement_saturated,
            defer: m.defer,
        };
        match round_bf16_in_place(memory, allocation, offset, elements, &mut timing) {
            Ok(()) => {}
            Err(failure) => {
                let (phase, source) = failure.into_parts();
                return Err(backend(operation, phase, source));
            }
        }
    }
    let geometry = match fake {
        Some(value) => value,
        None => return Ok(()),
    };
    let span = match DeviceAllocationViewMut::new(allocation, offset, geometry.bytes()) {
        Ok(view) => view,
        Err(e) => return Err(failed(operation, e)),
    };
    let started = Instant::now();
    let ran = memory.execute_kv_fake_quantization(span, geometry);
    match executed(m, started, ran, operation) {
        Ok(()) => {}
        Err(e) => return Err(e),
    }
    let started = Instant::now();
    let waited = wait_unless_deferred(m.defer, || memory.wait());
    synchronized(m, started, waited, operation)
}
