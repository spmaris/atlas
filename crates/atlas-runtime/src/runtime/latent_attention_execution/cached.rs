//! Window-only latent attention over a shared key-value cache.
//!
//! Order: validate, open the one-row extension, build the output (step 7
//! writes this position's rotated key row into the pending cache row and step 8
//! reads the window rows `[first, pending]`), publish the output activation,
//! commit the extension last. Any failure before the commit cancels the
//! extension; the cache never holds a row of a failed token.

use super::*;
use crate::{KvAttentionError, KvCacheRole};
use atlas_core::KvCacheId;

impl<B> Runtime<B>
where
    B: BlockScaledFp8LinearBackend
        + RmsNormalizationExecutionBackend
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
    pub(super) fn finish_latent_output(
        backend_memory: &mut B,
        operation: usize,
        (c, work): (&CheckedLatentAttention, LatentWork),
        (output, offset): (&mut B::Allocation, u64),
        measurements: &mut crate::observability::ExecutionMeasurements,
    ) -> Result<(), RuntimeError> {
        let execution_error =
            |e: BackendError| backend(operation, NumericalExecutionOperation::Execute, e);
        let qat = match c.qat {
            Some(qat) => qat,
            None => return Ok(()),
        };
        // The reference returns BF16 from every projection, norm and rotation here; the
        // weightless head RMS and the sink attention round inside their own kernels.
        let rounds = qat.bf16
            && !matches!(
                work,
                LatentWork::Quantize(..)
                    | LatentWork::HeadNorm(_)
                    | LatentWork::Attend(..)
                    | LatentWork::AttendWindow(..)
                    | LatentWork::Compressed(
                        CompressorWork::Gather(_) | CompressorWork::Attend(..)
                    )
            );
        if rounds {
            let mut timing = Timing {
                execution: &mut measurements.execution_nanoseconds,
                synchronization: &mut measurements.synchronization_nanoseconds,
                saturated: &mut measurements.measurement_saturated,
                defer: measurements.defer,
            };
            match round_bf16_in_place(
                backend_memory,
                output,
                offset,
                c.output_width(work),
                &mut timing,
            ) {
                Ok(()) => {}
                Err(failure) => {
                    let (phase, source) = failure.into_parts();
                    return Err(backend(operation, phase, source));
                }
            }
        }
        // `kv[..., :-rope_dim]` is fake-quantized after the rotation and its rounding.
        if let (LatentWork::KeyValueRotary(_), Some(geometry)) = (work, c.kv_fake) {
            let span = match DeviceAllocationViewMut::new(output, offset, geometry.bytes()) {
                Ok(v) => v,
                Err(e) => return Err(execution_error(e)),
            };
            let started = Instant::now();
            let executed = backend_memory.execute_kv_fake_quantization(span, geometry);
            add_execution(measurements, started);
            match executed {
                Ok(()) => {}
                Err(e) => return Err(execution_error(e)),
            }
            let started = Instant::now();
            let synchronized = wait_unless_deferred(measurements.defer, || {
                backend_memory.synchronize_kv_fake_quantization()
            });
            crate::observability::add_time(
                &mut measurements.synchronization_nanoseconds,
                started.elapsed().as_nanos(),
                &mut measurements.measurement_saturated,
            );
            match synchronized {
                Ok(()) => {}
                Err(e) => {
                    return Err(backend(
                        operation,
                        NumericalExecutionOperation::Synchronize,
                        e,
                    ));
                }
            }
        }
        Ok(())
    }

    pub(super) fn write_key_value_row(
        &mut self,
        operation: usize,
        c: &CheckedLatentAttention,
        (kv, rotary, side): (KvCacheId, TailRotaryGeometry, Side),
        source: ActivationId,
        measurements: &mut crate::observability::ExecutionMeasurements,
    ) -> Result<(), RuntimeError> {
        let device = self.device_memory.device().id();
        let width = match side {
            Side::Main => c.plan.head_dimension(),
            Side::Indexer => match c.side(side) {
                Some(v) => v.row,
                None => return Err(contract(operation)),
            },
        };
        let bytes = match width.checked_mul(4) {
            Some(v) => v,
            None => return Err(contract(operation)),
        };
        let x = match row_span(&self.activation_store, source, width, device, operation) {
            Ok(s) => match view(s, 0, bytes, operation) {
                Ok(v) => v,
                Err(e) => return Err(e),
            },
            Err(e) => return Err(e),
        };
        let (allocation, offset) = match self.kv_cache_store.pending_key_value_row_mut(kv) {
            Ok(v) => v,
            Err(e) => return Err(kv_view_error(operation, kv, e)),
        };
        let out = match DeviceAllocationViewMut::new(&mut *allocation, offset, bytes) {
            Ok(v) => v,
            Err(e) => return Err(backend(operation, NumericalExecutionOperation::Execute, e)),
        };
        let started = Instant::now();
        let executed = self.device_memory.execute_tail_rotary(x, rotary, out);
        add_execution(measurements, started);
        match executed {
            Ok(()) => {}
            Err(e) => return Err(backend(operation, NumericalExecutionOperation::Execute, e)),
        }
        let started = Instant::now();
        let synchronized = wait_unless_deferred(measurements.defer, || {
            self.device_memory.synchronize_tail_rotary()
        });
        crate::observability::add_time(
            &mut measurements.synchronization_nanoseconds,
            started.elapsed().as_nanos(),
            &mut measurements.measurement_saturated,
        );
        match synchronized {
            Ok(()) => {}
            Err(e) => {
                return Err(backend(
                    operation,
                    NumericalExecutionOperation::Synchronize,
                    e,
                ));
            }
        }
        match side {
            Side::Main => Self::finish_latent_output(
                &mut self.device_memory,
                operation,
                (c, LatentWork::KeyValueRotary(source)),
                (allocation, offset),
                measurements,
            ),
            Side::Indexer => Self::finish_indexer_row(
                &mut self.device_memory,
                operation,
                c,
                (allocation, offset),
                measurements,
            ),
        }
    }

    pub(in crate::runtime) fn execute_cached_latent_attention(
        &mut self,
        operation: usize,
        input: OperationInput,
        kv: KvCacheId,
        measurements: &mut crate::observability::ExecutionMeasurements,
    ) -> Result<SchedulerActionOutcome, RuntimeError> {
        let checked = match self.validate_latent_attention(operation, input) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let execution = input.execution();
        let first_row = match self.validate_latent_kv_cache(operation, &checked, kv, execution) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let hidden = checked.plan.hidden_size();
        let byte_len = match hidden.checked_mul(4) {
            Some(v) => v,
            None => return Err(contract(operation)),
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
        let mut slots = [None; SLOTS];
        let result = self.build_latent_attention(
            operation,
            execution,
            &checked,
            LatentKeys::Window(kv, first_row),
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
            shape: [1, hidden],
            byte_len,
        })
    }

    pub(super) fn validate_latent_kv_cache(
        &self,
        operation: usize,
        c: &CheckedLatentAttention,
        kv: KvCacheId,
        execution: ExecutionContext,
    ) -> Result<u64, RuntimeError> {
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
        } else if geometry.role() != KvCacheRole::KeyValue {
            KvAttentionError::KeyValueRoleMismatch {
                operation,
                cache: kv,
                role: geometry.role(),
            }
        } else if geometry.heads() != 1 || geometry.head_dim() != c.plan.head_dimension() {
            KvAttentionError::ShapeMismatch {
                operation,
                cache: kv,
                plan_heads: 1,
                plan_head_dim: c.plan.head_dimension(),
                cache_heads: geometry.heads(),
                cache_head_dim: geometry.head_dim(),
            }
        } else if geometry.logical_dtype() != StoredDType::F32 {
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
            // The window holds `window` rows ending at this position, or all
            // earlier rows while fewer exist.
            return match c.plan.window().checked_sub(1) {
                Some(before) => Ok(position.saturating_sub(before)),
                None => Err(contract(operation)),
            };
        };
        Err(kv_error(refusal))
    }
}
