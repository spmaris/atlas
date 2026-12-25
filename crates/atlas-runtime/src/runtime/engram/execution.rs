//! The projection of the looked-up rows and the gated add to the streams.

use std::time::Instant;

use atlas_backend::{
    ActivationQuantizationGeometry, BlockScaledFp8Geometry, DeviceAllocation, DeviceAllocationView,
    DeviceAllocationViewMut, EngramGateGeometry, EngramGateInputs, ModelBackend,
    NumericalExecutionOperation as Phase,
};
use atlas_core::{
    ActivationId, EngramPlan, Fp8BlockEdge, StoredDType, TensorId, TensorRole, WeightGroupId,
};

use crate::runtime::hyper_connection_execution::{stream_rows_view, stream_weight_view};
use crate::runtime::quantization_execution::{
    NumericalFailure, Timing, quantize_activation_unsynchronized, round_bf16_unsynchronized,
};
use crate::runtime::{
    Runtime, cancel_activation_reservation, cleanup_staged_activation, wait_unless_deferred,
};
use crate::{
    DeviceActivationSpan, OperationInput, PreparationMeasurements, RuntimeError,
    SchedulerActionOutcome, StagedDeviceActivation, TokenExecution,
};

struct GateWeights {
    group: WeightGroupId,
    projection: TensorId,
    /// Absent if the projection is one dense matrix.
    projection_scale: Option<TensorId>,
    projection_dtype: StoredDType,
    /// The product of both weights if `key` is absent.
    query: TensorId,
    key: Option<TensorId>,
    gate_dtype: StoredDType,
}

struct Shapes {
    /// Widths of the projection, in either stored form.
    projection: BlockScaledFp8Geometry,
    projection_bytes: u64,
    gate: EngramGateGeometry,
    /// Present if activations are quantized.
    quantized: Option<ActivationQuantizationGeometry>,
}

/// The device buffers of one token. All belong to the output activation, so
/// they are released together, after every launch that uses them.
struct Buffers<A> {
    output: A,
    projected: A,
    quantized: Option<A>,
}

/// The first `bytes` bytes of `allocation` from `offset`.
fn view<A: DeviceAllocation>(
    allocation: &A,
    offset: u64,
    bytes: u64,
) -> Result<DeviceAllocationView<'_, A>, NumericalFailure> {
    DeviceAllocationView::new(allocation, offset, bytes).map_err(NumericalFailure::Execute)
}

impl<B: ModelBackend> Runtime<B> {
    /// Adds the gated Engram value of the token to the residual streams in
    /// `input`; the result is a new activation of the same shape.
    pub(in crate::runtime) fn execute_engram(
        &mut self,
        operation: usize,
        input: OperationInput,
        token: &mut TokenExecution,
    ) -> Result<SchedulerActionOutcome, RuntimeError> {
        let contract = || RuntimeError::StreamContract { operation };
        let (execution, streams) = match input {
            OperationInput::Activation {
                execution,
                activation,
            } => (execution, activation),
            _ => return Err(contract()),
        };
        let Some(plan) = self.engram_plan(operation).cloned() else {
            return Err(contract());
        };
        let weights = match self.engram_weights(operation) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        let shapes = match self.engram_shapes(operation, &plan, &weights) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        let mut measured = PreparationMeasurements::default();
        let ready = self.ensure_engram_rows(operation, execution, &mut measured);
        token.record_preparation(measured);
        match ready {
            Ok(()) => {}
            Err(error) => return Err(error),
        }

        let quantized_bytes = shapes.quantized.map_or(0, |shape| shape.output_bytes());
        let sizes = [
            shapes.gate.stream_bytes(),
            shapes.projection.output_bytes(),
            quantized_bytes,
        ];
        let activation = match self.reserve_activation(operation, sizes.iter().sum()) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        let mut buffers = match self.engram_buffers(activation, sizes) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        let defer = self.defers_wait(operation);
        let mut timing = Timing {
            execution: &mut token.summary.execution_nanoseconds,
            synchronization: &mut token.summary.synchronization_nanoseconds,
            saturated: &mut token.summary.measurement_saturated,
            defer,
        };
        let position = execution.token_position().value();
        let ran = self.run_engram(
            operation,
            (streams, position),
            (&weights, &shapes),
            &mut buffers,
            &mut timing,
        );
        let mut staged = StagedDeviceActivation::new(
            activation,
            StoredDType::F32,
            vec![shapes.gate.streams(), shapes.gate.hidden()],
            sizes[0],
            self.device_memory.device().id(),
            DeviceActivationSpan::new(0, 0, sizes[0]),
        );
        staged.push_allocation(buffers.output, sizes[0]);
        staged.push_allocation(buffers.projected, sizes[1]);
        if let Some(quantized) = buffers.quantized {
            staged.push_allocation(quantized, sizes[2]);
        }
        // The position's rows are read: the last position of an upload frees it.
        let ran = match ran {
            Ok(()) => self.retire_engram_rows(operation, position),
            Err(error) => Err(error),
        };
        if let Err(primary) = ran {
            return Err(cleanup_staged_activation(
                &mut self.activation_store,
                &mut self.device_memory,
                activation,
                staged,
                primary,
                execution,
                operation,
            ));
        }
        match self.commit_stream_activation(operation, execution, activation, staged) {
            Ok(()) => Ok(SchedulerActionOutcome::Executed {
                operation_index: operation,
                activation,
                logical_dtype: StoredDType::F32,
                shape: [shapes.gate.streams(), shapes.gate.hidden()],
                byte_len: sizes[0],
            }),
            Err(error) => Err(error),
        }
    }

    fn retire_engram_rows(&mut self, operation: usize, position: u64) -> Result<(), RuntimeError> {
        let last = self
            .engram
            .uploaded
            .get(&operation)
            .is_some_and(|rows| position + 1 == rows.first + rows.count);
        if !last {
            return Ok(());
        }
        match self.engram.uploaded.remove(&operation) {
            Some(rows) => self.evict_activation(rows.activation).map(|_| ()),
            None => Ok(()),
        }
    }

    fn engram_weights(&self, operation: usize) -> Result<GateWeights, RuntimeError> {
        let contract = || RuntimeError::StreamContract { operation };
        let group = self
            .plan
            .operations()
            .get(operation)
            .and_then(|operation| operation.required_weight_groups().next());
        let Some((group, expected)) =
            group.and_then(|group| Some((group, self.weights.expected_groups.get(&group)?)))
        else {
            return Err(contract());
        };
        let find = |role: TensorRole| {
            let tensor = expected.tensors.iter().find(|tensor| tensor.role == role);
            tensor.map(|tensor| (tensor.id, tensor.stored_dtype))
        };
        let Some((projection, projection_dtype)) = find(TensorRole::EngramKeyValueWeight) else {
            return Err(contract());
        };
        let (query, key, gate_dtype) = match (
            find(TensorRole::EngramGateWeight),
            find(TensorRole::EngramQueryWeight),
            find(TensorRole::EngramKeyWeight),
        ) {
            (Some((product, dtype)), None, None) => (product, None, dtype),
            (None, Some((query, dtype)), Some((key, other))) if dtype == other => {
                (query, Some(key), dtype)
            }
            _ => return Err(contract()),
        };
        Ok(GateWeights {
            group,
            projection,
            projection_scale: find(TensorRole::EngramKeyValueScale).map(|(scale, _)| scale),
            projection_dtype,
            query,
            key,
            gate_dtype,
        })
    }

    fn engram_shapes(
        &self,
        operation: usize,
        plan: &EngramPlan,
        weights: &GateWeights,
    ) -> Result<Shapes, RuntimeError> {
        let streams = u64::from(plan.streams());
        let hidden = plan.hidden_size();
        let contract = || RuntimeError::StreamContract { operation };
        let Some(tensor) = self.plan.tensor(weights.projection) else {
            return Err(contract());
        };
        // A dense matrix has no scale blocks; its inputs are quantized in the
        // groups of the policy.
        let block = match (tensor.quantization(), self.qat_mode()) {
            (Some(quantization), _) => Some(quantization.block_size()),
            (None, Some(mode)) => u32::try_from(mode.activation_block)
                .ok()
                .map(|edge| [edge, edge]),
            (None, None) => Some([Fp8BlockEdge::Edge32.get(); 2]),
        };
        let Some(edge) = block.and_then(Fp8BlockEdge::from_block) else {
            return Err(contract());
        };
        let quantized = match self.qat_mode() {
            Some(mode) => {
                ActivationQuantizationGeometry::new(plan.embed_dim(), mode.activation_block)
                    .map(Some)
            }
            None => Ok(None),
        };
        match (
            BlockScaledFp8Geometry::with_block_edge(plan.embed_dim(), (streams + 1) * hidden, edge),
            EngramGateGeometry::new(streams, hidden, plan.epsilon(), weights.gate_dtype),
            quantized,
        ) {
            (Ok(projection), Ok(gate), Ok(quantized)) => {
                // One FP8 code is one byte, so these are also the elements.
                let elements = projection.weight_bytes();
                match weights.projection_dtype.storage_bits(elements) {
                    Some(bits) => Ok(Shapes {
                        projection,
                        projection_bytes: bits / 8,
                        gate,
                        quantized,
                    }),
                    None => Err(contract()),
                }
            }
            (Err(source), ..) | (_, Err(source), _) | (_, _, Err(source)) => {
                Err(Self::stream_failure(operation, Phase::Execute, source))
            }
        }
    }

    /// Allocates the buffers of `activation`. A failure releases what was
    /// allocated and cancels the reservation.
    fn engram_buffers(
        &mut self,
        activation: ActivationId,
        [output, projected, quantized]: [u64; 3],
    ) -> Result<Buffers<B::Allocation>, RuntimeError> {
        let mut allocated = Vec::with_capacity(3);
        for bytes in [output, projected, quantized] {
            if bytes == 0 {
                continue;
            }
            match self.device_memory.allocate_device_bytes(bytes) {
                Ok(allocation) => allocated.push(allocation),
                Err(source) => {
                    let mut error = RuntimeError::ActivationAllocation { activation, source };
                    for mut allocation in allocated {
                        if let Err(source) = self
                            .device_memory
                            .release_device_allocation(&mut allocation)
                        {
                            error = RuntimeError::ForwardCleanup {
                                primary: Box::new(error),
                                secondary: Box::new(RuntimeError::ActivationAllocation {
                                    activation,
                                    source,
                                }),
                            };
                        }
                    }
                    return Err(cancel_activation_reservation(
                        &mut self.activation_store,
                        activation,
                        error,
                    ));
                }
            }
        }
        let mut allocated = allocated.into_iter();
        match (allocated.next(), allocated.next()) {
            (Some(output), Some(projected)) => Ok(Buffers {
                output,
                projected,
                quantized: allocated.next(),
            }),
            _ => Err(RuntimeError::ForwardContract),
        }
    }

    fn run_engram(
        &mut self,
        operation: usize,
        (streams, position): (ActivationId, u64),
        (weights, shapes): (&GateWeights, &Shapes),
        buffers: &mut Buffers<B::Allocation>,
        timing: &mut Timing<'_>,
    ) -> Result<(), RuntimeError> {
        let device = self.device_memory.device().id();
        let (projection, gate) = (shapes.projection, shapes.gate);
        let store = &self.weights.device_store;
        let weight = |tensor, bytes, alignment| {
            stream_weight_view(
                store,
                device,
                operation,
                weights.group,
                tensor,
                bytes,
                alignment,
            )
        };
        let alignment = gate.weight_bytes() / (gate.streams() * gate.hidden());
        let views = (
            stream_rows_view(
                &self.activation_store,
                operation,
                streams,
                gate.streams(),
                gate.hidden(),
            ),
            weight(weights.projection, shapes.projection_bytes, 1),
            weights
                .projection_scale
                .map(|scale| weight(scale, projection.scale_bytes(), 1))
                .transpose(),
            weight(weights.query, gate.weight_bytes(), alignment),
            weights
                .key
                .map(|key| weight(key, gate.weight_bytes(), alignment))
                .transpose(),
        );
        let (streams, codes, scales, query_weight, key_weight) = match views {
            (Ok(a), Ok(b), Ok(c), Ok(d), Ok(e)) => (a, b, c, d, e),
            (Err(error), ..) | (_, Err(error), ..) | (_, _, Err(error), ..) => return Err(error),
            (_, _, _, Err(error), _) | (_, _, _, _, Err(error)) => return Err(error),
        };
        let Some(uploaded) = self.engram.uploaded.get(&operation) else {
            return Err(RuntimeError::StreamContract { operation });
        };
        let batch = stream_rows_view(
            &self.activation_store,
            operation,
            uploaded.activation,
            uploaded.count,
            projection.in_features(),
        );
        let batch = match batch {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        let row = batch.offset() + (position - uploaded.first) * projection.input_bytes();
        let rows = batch.allocation();

        let rounds = self.rounds_to_bf16();
        let memory = &mut self.device_memory;
        let ran = (|| {
            let input_bytes = projection.input_bytes();
            let quantized = match (&mut buffers.quantized, shapes.quantized) {
                (Some(buffer), Some(shape)) => {
                    let block = projection.in_features() / projection.scale_columns();
                    let input = view(rows, row, input_bytes)?;
                    let features = projection.in_features();
                    quantize_activation_unsynchronized(
                        memory, input, features, block, buffer, timing,
                    )?;
                    let scales = shape.output_bytes() - input_bytes;
                    Some((
                        view(buffer, 0, input_bytes)?,
                        view(buffer, input_bytes, scales)?,
                    ))
                }
                _ => None,
            };
            let started = Instant::now();
            let output =
                DeviceAllocationViewMut::new(&mut buffers.projected, 0, projection.output_bytes())
                    .map_err(NumericalFailure::Execute)?;
            let (columns, rows_out) = (projection.in_features(), projection.out_features());
            let projected = match (quantized, scales) {
                (Some((values, activation_scales)), Some(scales)) => memory
                    .execute_block_scaled_fp8_linear_with_activation_scales_to_f32(
                        values,
                        activation_scales,
                        codes,
                        scales,
                        projection,
                        output,
                    ),
                (None, Some(scales)) => memory.execute_block_scaled_fp8_linear_to_f32(
                    view(rows, row, input_bytes)?,
                    codes,
                    scales,
                    projection,
                    output,
                ),
                (Some((values, activation_scales)), None) => memory
                    .execute_linear_with_activation_scales_to_f32(
                        values,
                        activation_scales,
                        codes,
                        u64::from(projection.block_edge().get()),
                        columns,
                        rows_out,
                        weights.projection_dtype,
                        output,
                    ),
                (None, None) => memory.execute_linear_to_f32(
                    view(rows, row, input_bytes)?,
                    codes,
                    columns,
                    rows_out,
                    weights.projection_dtype,
                    output,
                ),
            };
            timing.execute(started);
            projected.map_err(NumericalFailure::Execute)?;
            if rounds {
                let features = projection.out_features();
                round_bf16_unsynchronized(memory, &mut buffers.projected, 0, features, timing)?;
            }
            let started = Instant::now();
            let output = DeviceAllocationViewMut::new(&mut buffers.output, 0, gate.stream_bytes())
                .map_err(NumericalFailure::Execute)?;
            let inputs = EngramGateInputs {
                streams,
                projected: view(&buffers.projected, 0, gate.projected_bytes())?,
                query_weight,
                key_weight,
            };
            let gated = memory.execute_engram_gate(inputs, gate, output);
            timing.execute(started);
            gated.map_err(NumericalFailure::Execute)?;
            if rounds {
                let features = gate.streams() * gate.hidden();
                round_bf16_unsynchronized(memory, &mut buffers.output, 0, features, timing)?;
            }
            // One wait covers the launches above, which run in order.
            let started = Instant::now();
            let waited = wait_unless_deferred(timing.defer, || memory.wait());
            timing.synchronize(started);
            waited.map_err(NumericalFailure::Synchronize)
        })();
        match ran {
            Ok(()) => Ok(()),
            Err(failure) => {
                let (phase, source) = failure.into_parts();
                Err(Self::stream_failure(operation, phase, source))
            }
        }
    }
}
