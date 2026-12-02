use super::*;
use crate::kv_cache_store::KvPlane;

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
    pub(super) fn stage_attention(
        &mut self,
        operation: usize,
        execution: ExecutionContext,
        c: &CheckedAttention,
        work: Work,
        measurements: &mut crate::observability::ExecutionMeasurements,
    ) -> Result<Pending<B::Allocation>, RuntimeError> {
        let bytes = c.plan.hidden_size() * 4;
        let id = match self.activation_store.reserve(bytes) {
            Ok(v) => v,
            Err(ActivationStoreError::CapacityExceeded { .. }) => {
                return Err(RuntimeError::InsufficientActivationCapacity {
                    required: bytes,
                    available: self.activation_store.available_bytes(),
                });
            }
            Err(source) => {
                return Err(RuntimeError::ActivationStore {
                    activation: ActivationId::new(0),
                    source,
                });
            }
        };
        let allocation = match self.device_memory.allocate_device_bytes(bytes) {
            Ok(v) => v,
            Err(source) => {
                return Err(cancel_activation_reservation(
                    &mut self.activation_store,
                    id,
                    RuntimeError::ActivationAllocation {
                        activation: id,
                        source,
                    },
                ));
            }
        };
        let mut staged = StagedDeviceActivation::new(
            id,
            StoredDType::F32,
            vec![1, c.plan.hidden_size()],
            bytes,
            self.device_memory.device().id(),
            DeviceActivationSpan::new(0, 0, bytes),
        );
        staged.push_allocation(allocation, bytes);
        match self.execute_attention_work(operation, c, work, &mut staged, measurements) {
            Ok(()) => Ok(Pending { id, staged }),
            Err(primary) => {
                Err(self.discard_attention(operation, execution, Pending { id, staged }, primary))
            }
        }
    }

    fn execute_attention_work(
        &mut self,
        operation: usize,
        c: &CheckedAttention,
        work: Work,
        staged: &mut StagedDeviceActivation<B::Allocation>,
        measurements: &mut crate::observability::ExecutionMeasurements,
    ) -> Result<(), RuntimeError> {
        let device = self.device_memory.device().id();
        let width = c.plan.hidden_size();
        let view = |id| activation_view(&self.activation_store, id, width, device, operation);
        let weights =
            |index: usize| weight_view(&self.device_store, c.group, c.weights[index].0, operation);
        let output = match staged.allocation_mut(0) {
            Some(v) => v,
            None => return Err(contract(operation)),
        };
        let output = match DeviceAllocationViewMut::new(output, 0, width * 4) {
            Ok(v) => v,
            Err(e) => return Err(backend(operation, NumericalExecutionOperation::Execute, e)),
        };
        let (execution_started, result) = match work {
            Work::Normalize(id) => {
                let x = match view(id) {
                    Ok(v) => v,
                    Err(e) => return Err(e),
                };
                let w = match weights(0) {
                    Ok(v) => v,
                    Err(e) => return Err(e),
                };
                let started = Instant::now();
                (
                    started,
                    self.device_memory.execute_rms_normalization(
                        x,
                        w,
                        width,
                        c.weights[0].1,
                        c.plan.epsilon(),
                        output,
                    ),
                )
            }
            Work::Project(id, index) => {
                let x = match view(id) {
                    Ok(v) => v,
                    Err(e) => return Err(e),
                };
                let w = match weights(index) {
                    Ok(v) => v,
                    Err(e) => return Err(e),
                };
                let started = Instant::now();
                (
                    started,
                    self.device_memory.execute_linear_to_f32(
                        x,
                        w,
                        width,
                        width,
                        c.weights[index].1,
                        output,
                    ),
                )
            }
            Work::Rotate(id) => {
                let x = match view(id) {
                    Ok(v) => v,
                    Err(e) => return Err(e),
                };
                let started = Instant::now();
                (
                    started,
                    self.device_memory.execute_rotary(x, c.rotary, output),
                )
            }
            Work::Attend(q, k, v) => {
                let q = match view(q) {
                    Ok(v) => v,
                    Err(e) => return Err(e),
                };
                let k = match view(k) {
                    Ok(v) => v,
                    Err(e) => return Err(e),
                };
                let v = match view(v) {
                    Ok(v) => v,
                    Err(e) => return Err(e),
                };
                let started = Instant::now();
                (
                    started,
                    self.device_memory.execute_single_token_attention(
                        q,
                        k,
                        v,
                        c.plan.heads(),
                        c.plan.head_dimension(),
                        output,
                    ),
                )
            }
            Work::AttendPrefix(q, kv, rows) => {
                let q = match view(q) {
                    Ok(v) => v,
                    Err(e) => return Err(e),
                };
                let keys = match self
                    .kv_cache_store
                    .pending_plane_rows_view(kv, KvPlane::Key)
                {
                    Ok(v) => v,
                    Err(e) => return Err(kv_view_error(operation, kv, e)),
                };
                let values = match self
                    .kv_cache_store
                    .pending_plane_rows_view(kv, KvPlane::Value)
                {
                    Ok(v) => v,
                    Err(e) => return Err(kv_view_error(operation, kv, e)),
                };
                let geometry = match PrefixAttentionGeometry::new(
                    c.plan.heads(),
                    c.plan.head_dimension(),
                    rows,
                ) {
                    Ok(v) => v,
                    Err(e) => {
                        return Err(backend(operation, NumericalExecutionOperation::Execute, e));
                    }
                };
                let started = Instant::now();
                (
                    started,
                    self.device_memory
                        .execute_prefix_attention(q, keys, values, geometry, output),
                )
            }
            Work::Residual(l, r) => {
                let l = match view(l) {
                    Ok(v) => v,
                    Err(e) => return Err(e),
                };
                let r = match view(r) {
                    Ok(v) => v,
                    Err(e) => return Err(e),
                };
                let started = Instant::now();
                (
                    started,
                    self.device_memory.execute_residual_add(l, r, width, output),
                )
            }
        };
        crate::observability::add_time(
            &mut measurements.execution_nanoseconds,
            execution_started.elapsed().as_nanos(),
            &mut measurements.measurement_saturated,
        );
        match result {
            Ok(()) => {}
            Err(e) => return Err(backend(operation, NumericalExecutionOperation::Execute, e)),
        }
        let synchronization_started = Instant::now();
        let sync = match work {
            Work::Normalize(_) => self.device_memory.synchronize_rms_normalization(),
            Work::Project(..) => self.device_memory.synchronize_linear_execution(),
            Work::Rotate(_) => self.device_memory.synchronize_rotary(),
            Work::Attend(..) => self.device_memory.synchronize_attention(),
            Work::AttendPrefix(..) => self.device_memory.synchronize_prefix_attention(),
            Work::Residual(..) => self.device_memory.synchronize_residual(),
        };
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
