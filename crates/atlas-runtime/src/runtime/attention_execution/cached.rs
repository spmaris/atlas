//! Dense attention over an explicit two-plane KV cache.
//!
//! Order: validate, open the one-row extension, build the output (writing this
//! token's key and value rows into the pending row), publish the output
//! activation, commit the extension last. Any failure before the commit
//! cancels the extension; the cache never holds a row of a failed token.

use super::*;
use crate::kv_cache_store::KvPlane;
use crate::{KvCacheRole, KvCacheStoreError};

impl<B> Runtime<B>
where
    B: LinearExecutionBackend
        + RmsNormalizationExecutionBackend
        + RotaryExecutionBackend
        + SingleTokenAttentionExecutionBackend
        + PrefixAttentionExecutionBackend
        + ResidualExecutionBackend
        + BlockScaledFp8LinearBackend
        + UnweightedRmsNormalizationExecutionBackend
        + TailRotaryExecutionBackend
        + SinkAttentionExecutionBackend
        + ActivationQuantizationExecutionBackend
        + KvFakeQuantizationExecutionBackend
        + Bf16RoundingExecutionBackend
        + LinearExecutionBackend
        + CompressorPoolExecutionBackend
        + DeviceCopyExecutionBackend
        + atlas_backend::OverlappedCompressorPoolExecutionBackend
        + atlas_backend::HadamardFp4ExecutionBackend
        + atlas_backend::IndexerScoreExecutionBackend
        + atlas_backend::RowGatherExecutionBackend
        + atlas_backend::ScaleExecutionBackend
        + atlas_backend::BoundedF32ReadbackBackend,
{
    pub(super) fn execute_cached_attention(
        &mut self,
        operation: usize,
        input: OperationInput,
        kv: KvCacheId,
        measurements: &mut crate::observability::ExecutionMeasurements,
    ) -> Result<SchedulerActionOutcome, RuntimeError> {
        let checked = match self.validate_attention(operation, input) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let execution = input.execution();
        match self.validate_kv_cache(operation, &checked, kv, execution) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        let rows = match execution.token_position().value().checked_add(1) {
            Some(v) => v,
            None => {
                return Err(kv_error(KvAttentionError::Extension {
                    operation,
                    cache: kv,
                    source: KvCacheStoreError::AccountingOverflow,
                }));
            }
        };
        match self.kv_cache_store.begin_extension(kv, 1) {
            Ok(_) => {}
            Err(source) => {
                return Err(kv_error(KvAttentionError::Extension {
                    operation,
                    cache: kv,
                    source,
                }));
            }
        }
        let mut slots = [None; 8];
        let result = self.build_cached_attention(
            operation,
            execution,
            &checked,
            (kv, rows),
            &mut slots,
            measurements,
        );
        let pending = match result {
            Ok(v) => v,
            Err(primary) => {
                let primary = match self.drain_attention(&mut slots, Some(primary)) {
                    Some(e) => e,
                    None => contract(operation),
                };
                return Err(self.cancel_kv_extension(operation, kv, primary));
            }
        };
        if let Some(primary) = self.drain_attention(&mut slots, None) {
            let primary = self.discard_attention(operation, execution, pending, primary);
            return Err(self.cancel_kv_extension(operation, kv, primary));
        }
        let id = match self.publish_attention(operation, execution, pending) {
            Ok(v) => v,
            Err(primary) => return Err(self.cancel_kv_extension(operation, kv, primary)),
        };
        if let Err(source) = self.kv_cache_store.commit_extension(kv) {
            let mut primary = kv_error(KvAttentionError::Commit {
                operation,
                cache: kv,
                source,
            });
            if let Err(secondary) = self.evict_activation(id) {
                primary = RuntimeError::AttentionCleanup {
                    primary: Box::new(primary),
                    secondary: Box::new(secondary),
                };
            }
            return Err(self.cancel_kv_extension(operation, kv, primary));
        }
        Ok(SchedulerActionOutcome::Executed {
            operation_index: operation,
            activation: id,
            logical_dtype: StoredDType::F32,
            shape: [1, checked.plan.hidden_size()],
            byte_len: checked.plan.hidden_size() * 4,
        })
    }

    fn validate_kv_cache(
        &self,
        operation: usize,
        c: &CheckedAttention,
        kv: KvCacheId,
        execution: ExecutionContext,
    ) -> Result<(), RuntimeError> {
        let cache = match self.kv_cache_store.cache(kv) {
            Some(v) => v,
            None => {
                return Err(kv_error(KvAttentionError::UnknownCache {
                    operation,
                    cache: kv,
                }));
            }
        };
        let layer = match self.plan.operations().get(operation).map(|o| o.kind()) {
            Some(OperationKind::Attention { layer }) => *layer,
            _ => return Err(contract(operation)),
        };
        let geometry = cache.geometry();
        let device = self.device_memory.device().id();
        let position = execution.token_position().value();
        let refusal = if geometry.layer() != layer {
            KvAttentionError::LayerMismatch {
                operation,
                cache: kv,
                operation_layer: layer,
                cache_layer: geometry.layer(),
            }
        } else if geometry.role() != KvCacheRole::KeyAndValuePlanes {
            KvAttentionError::RoleMismatch {
                operation,
                cache: kv,
                role: geometry.role(),
            }
        } else if geometry.heads() != c.plan.heads()
            || geometry.head_dim() != c.plan.head_dimension()
        {
            KvAttentionError::ShapeMismatch {
                operation,
                cache: kv,
                plan_heads: c.plan.heads(),
                plan_head_dim: c.plan.head_dimension(),
                cache_heads: geometry.heads(),
                cache_head_dim: geometry.head_dim(),
            }
        } else if geometry.logical_dtype() != StoredDType::F32 {
            // Defensive: reserving a two-plane cache refuses non-F32 dtypes,
            // so no constructible cache reaches this arm.
            KvAttentionError::DTypeMismatch {
                operation,
                cache: kv,
                actual: geometry.logical_dtype(),
            }
        } else if cache.device_id() != device {
            KvAttentionError::DeviceMismatch {
                operation,
                cache: kv,
                expected: device,
                actual: cache.device_id(),
            }
        } else if position != cache.committed_rows() {
            KvAttentionError::PositionMismatch {
                operation,
                cache: kv,
                token_position: position,
                committed_rows: cache.committed_rows(),
            }
        } else if cache.committed_rows() >= geometry.sequence_capacity_rows() {
            KvAttentionError::CapacityExhausted {
                operation,
                cache: kv,
                capacity: geometry.sequence_capacity_rows(),
            }
        } else {
            return Ok(());
        };
        Err(kv_error(refusal))
    }

    fn build_cached_attention(
        &mut self,
        operation: usize,
        execution: ExecutionContext,
        c: &CheckedAttention,
        (kv, rows): (KvCacheId, u64),
        slots: &mut [Option<ActivationId>; 8],
        measurements: &mut crate::observability::ExecutionMeasurements,
    ) -> Result<Pending<B::Allocation>, RuntimeError> {
        // Slots: 0 norm, 1 q, 2 rotated q, 3 k, 4 context, 5 projection.
        let norm = match self.attention_intermediate(
            operation,
            execution,
            c,
            Work::Normalize(c.input),
            slots,
            0,
            measurements,
        ) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let q = match self.attention_intermediate(
            operation,
            execution,
            c,
            Work::Project(norm, 1),
            slots,
            1,
            measurements,
        ) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let rq = match self.attention_intermediate(
            operation,
            execution,
            c,
            Work::Rotate(q),
            slots,
            2,
            measurements,
        ) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let k = match self.attention_intermediate(
            operation,
            execution,
            c,
            Work::Project(norm, 2),
            slots,
            3,
            measurements,
        ) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        match self.write_kv_row(operation, c, kv, (KvPlane::Key, k), measurements) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        match self.write_kv_row(operation, c, kv, (KvPlane::Value, norm), measurements) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        for index in [0, 1, 3] {
            match self.retire_attention(slots, index) {
                Ok(()) => {}
                Err(e) => return Err(e),
            }
        }
        let context = match self.attention_intermediate(
            operation,
            execution,
            c,
            Work::AttendPrefix(rq, kv, rows),
            slots,
            4,
            measurements,
        ) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        match self.retire_attention(slots, 2) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        let projection = match self.attention_intermediate(
            operation,
            execution,
            c,
            Work::Project(context, 4),
            slots,
            5,
            measurements,
        ) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        match self.retire_attention(slots, 4) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        self.stage_attention(
            operation,
            execution,
            c,
            Work::Residual(c.input, projection),
            measurements,
        )
    }

    fn write_kv_row(
        &mut self,
        operation: usize,
        c: &CheckedAttention,
        kv: KvCacheId,
        (plane, source): (KvPlane, ActivationId),
        measurements: &mut crate::observability::ExecutionMeasurements,
    ) -> Result<(), RuntimeError> {
        let device = self.device_memory.device().id();
        let width = c.plan.hidden_size();
        let x = match activation_view(&self.activation_store, source, width, device, operation) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let output = match self.kv_cache_store.pending_row_view_mut(kv, plane) {
            Ok(v) => v,
            Err(e) => return Err(kv_view_error(operation, kv, e)),
        };
        let started = Instant::now();
        let result = match plane {
            KvPlane::Key => self.device_memory.execute_rotary(x, c.rotary, output),
            KvPlane::Value => {
                let w = match weight_view(&self.device_store, c.group, c.weights[3].0, operation) {
                    Ok(v) => v,
                    Err(e) => return Err(e),
                };
                self.device_memory
                    .execute_linear_to_f32(x, w, width, width, c.weights[3].1, output)
            }
        };
        crate::observability::add_time(
            &mut measurements.execution_nanoseconds,
            started.elapsed().as_nanos(),
            &mut measurements.measurement_saturated,
        );
        match result {
            Ok(()) => {}
            Err(e) => return Err(backend(operation, NumericalExecutionOperation::Execute, e)),
        }
        let synchronization_started = Instant::now();
        let sync = wait_unless_deferred(measurements.defer, || match plane {
            KvPlane::Key => self.device_memory.synchronize_rotary(),
            KvPlane::Value => self.device_memory.synchronize_linear_execution(),
        });
        crate::observability::add_time(
            &mut measurements.synchronization_nanoseconds,
            synchronization_started.elapsed().as_nanos(),
            &mut measurements.measurement_saturated,
        );
        match sync {
            Ok(()) => Ok(()),
            Err(e) => Err(backend(
                operation,
                NumericalExecutionOperation::Synchronize,
                e,
            )),
        }
    }
}

impl<B: DeviceMemoryBackend> Runtime<B> {
    pub(in crate::runtime) fn cancel_kv_extension(
        &mut self,
        operation: usize,
        kv: KvCacheId,
        primary: RuntimeError,
    ) -> RuntimeError {
        match self.kv_cache_store.cancel_extension(kv) {
            Ok(()) => primary,
            Err(source) => RuntimeError::AttentionCleanup {
                primary: Box::new(primary),
                secondary: Box::new(kv_error(KvAttentionError::Cancel {
                    operation,
                    cache: kv,
                    source,
                })),
            },
        }
    }
}

#[cfg(test)]
mod latent_tests;
#[cfg(test)]
mod tests;
