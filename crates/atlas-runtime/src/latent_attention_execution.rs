//! Sequence (each step publishes one `[1, width]` F32 activation):
//!
//! ```text
//!  0 qa  = FP8(x, query_down)             [q_rank]
//!  1 qr  = RMS(qa, query_norm)            [q_rank]       retire qa
//!  2 q0  = FP8(qr, query_up)              [heads * head] retire qr
//!  3 q1  = weightless per-head RMS(q0)    [heads * head] retire q0
//!  4 q2  = tail rotary(q1)                [heads * head] retire q1
//!  5 kva = FP8(x, key_value)              [head]
//!  6 kv0 = RMS(kva, key_value_norm)       [head]         retire kva
//!  7 kv1 = tail rotary(kv0)               [head]         retire kv0
//!  8 o0  = sink attention(q2, kv1)        [heads * head] retire q2, kv1
//!  9 o1  = inverse tail rotary(o0)        [heads * head] retire o0
//! 10 lat = grouped FP8(o1, output_down)   [groups * rank] retire o1
//!    out = FP8(lat, output_up)            [hidden]       staged, then lat retires
//! ```
//!
//! The output stays staged (executed and synchronized, not committed) until
//! every intermediate has retired, then it is published. A failure at any point
//! drains every live intermediate, quarantines uncertain releases through the
//! shared cleanup, and never replaces the primary error.
use super::attention_execution::{Pending, backend, contract};
use super::quantization_execution::{QatMode, Timing, quantize_activation, round_bf16_in_place};
use super::*;
use atlas_backends::{
    ActivationQuantizationExecutionBackend, Bf16RoundingExecutionBackend, BlockScaledFp8Geometry,
    BlockScaledFp8LinearBackend, KvFakeQuantizationExecutionBackend, KvFakeQuantizationGeometry,
    NumericalExecutionOperation, RmsNormalizationExecutionBackend, SinkAttentionExecutionBackend,
    SinkAttentionGeometry, TailRotaryExecutionBackend, TailRotaryGeometry, UnweightedRmsGeometry,
    UnweightedRmsNormalizationExecutionBackend, YarnParameters,
};
use atlas_core::{AttentionPlan, ExecutionContext, LatentSinkAttentionPlan};

#[cfg(test)]
#[path = "latent_attention_tests.rs"]
mod tests;

/// One ownership slot per intermediate. A slot is filled right after the
/// activation is published and emptied when the activation is retired. The
/// last slot holds the quantized activation of a quantized-input policy: only
/// one exists at a time, so one slot serves every quantized projection.
const SLOTS: usize = 12;
const QUANTIZED_SLOT: usize = 11;

type ProjectionSpans<'a, A> = ((&'a A, u64), Option<(&'a A, u64)>);

struct Located {
    id: TensorId,
    dtype: StoredDType,
}

/// An FP8 weight and its scales. `geometry` describes one call; `calls` is the
/// number of equal row-blocks of the stored tensors one execution walks (the
/// output-down projection runs one call per output group).
struct Fp8Linear {
    weight: TensorId,
    scale: TensorId,
    geometry: BlockScaledFp8Geometry,
    calls: u64,
}

struct CheckedLatentAttention {
    input: ActivationId,
    group: WeightGroupId,
    plan: LatentSinkAttentionPlan,
    query_down: Fp8Linear,
    query_up: Fp8Linear,
    key_value: Fp8Linear,
    output_down: Fp8Linear,
    output_up: Fp8Linear,
    query_norm: Located,
    key_value_norm: Located,
    sink: Located,
    head_norm: UnweightedRmsGeometry,
    query_rotary: TailRotaryGeometry,
    key_value_rotary: TailRotaryGeometry,
    output_rotary: TailRotaryGeometry,
    attention: SinkAttentionGeometry,
    qat: Option<QatMode>,
    kv_fake: Option<KvFakeQuantizationGeometry>,
}

#[derive(Clone, Copy)]
enum LatentWork {
    Quantize(ActivationId, u64),
    QueryDown(ActivationId),
    QueryNorm(ActivationId),
    QueryUp(ActivationId),
    HeadNorm(ActivationId),
    QueryRotary(ActivationId),
    KeyValueDown(ActivationId),
    KeyValueNorm(ActivationId),
    KeyValueRotary(ActivationId),
    Attend(ActivationId, ActivationId),
    OutputRotary(ActivationId),
    OutputDown(ActivationId),
    OutputUp(ActivationId),
}

impl CheckedLatentAttention {
    fn output_width(&self, work: LatentWork) -> u64 {
        let plan = self.plan;
        match work {
            LatentWork::Quantize(_, width) => match self.qat {
                Some(qat) => width + width / qat.activation_block,
                None => width,
            },
            LatentWork::QueryDown(_) | LatentWork::QueryNorm(_) => plan.query_rank(),
            LatentWork::QueryUp(_)
            | LatentWork::HeadNorm(_)
            | LatentWork::QueryRotary(_)
            | LatentWork::Attend(..)
            | LatentWork::OutputRotary(_) => plan.query_width(),
            LatentWork::KeyValueDown(_)
            | LatentWork::KeyValueNorm(_)
            | LatentWork::KeyValueRotary(_) => plan.head_dimension(),
            LatentWork::OutputDown(_) => plan.latent_width(),
            LatentWork::OutputUp(_) => plan.hidden_size(),
        }
    }
}

fn row_span<A: DeviceAllocation>(
    store: &DeviceActivationStore<A>,
    id: ActivationId,
    width: u64,
    device: atlas_backends::DeviceId,
    operation: usize,
) -> Result<(&A, u64), RuntimeError> {
    let a = match store.activation(id) {
        Some(v) => v,
        None => return Err(contract(operation)),
    };
    if a.logical_dtype() != StoredDType::F32
        || a.shape() != [1, width]
        || a.device_id() != device
        || a.byte_len() != width * 4
        || a.span().length() != width * 4
    {
        return Err(contract(operation));
    }
    let span = a.span();
    let allocation = match a.allocations().get(span.allocation_index()) {
        Some(v) => v,
        None => return Err(contract(operation)),
    };
    if allocation.byte_len() != allocation.allocation().byte_len()
        || !span.offset().is_multiple_of(4)
    {
        return Err(contract(operation));
    }
    Ok((allocation.allocation(), span.offset()))
}

fn weight_span<A: DeviceAllocation>(
    store: &DeviceStore<A>,
    group: WeightGroupId,
    tensor: TensorId,
    byte_len: u64,
    device: atlas_backends::DeviceId,
    operation: usize,
) -> Result<(&A, u64), RuntimeError> {
    let stored_group = match store.group(group) {
        Some(v) => v,
        None => return Err(contract(operation)),
    };
    let stored = match stored_group.tensor(tensor) {
        Some(v) => v,
        None => return Err(contract(operation)),
    };
    if stored.device_id() != device || stored.byte_len() != byte_len {
        return Err(contract(operation));
    }
    let span = stored.span();
    let allocation = match stored_group.allocations().get(span.allocation_index()) {
        Some(v) => v,
        None => return Err(contract(operation)),
    };
    if span.length() != byte_len || allocation.byte_len() != allocation.allocation().byte_len() {
        return Err(contract(operation));
    }
    Ok((allocation.allocation(), span.offset()))
}

fn view<A: DeviceAllocation>(
    span: (&A, u64),
    extra: u64,
    length: u64,
    operation: usize,
) -> Result<DeviceAllocationView<'_, A>, RuntimeError> {
    let offset = match span.1.checked_add(extra) {
        Some(v) => v,
        None => return Err(contract(operation)),
    };
    match DeviceAllocationView::new(span.0, offset, length) {
        Ok(v) => Ok(v),
        Err(e) => Err(backend(operation, NumericalExecutionOperation::Execute, e)),
    }
}

fn add_execution(measurements: &mut crate::observability::ExecutionMeasurements, started: Instant) {
    crate::observability::add_time(
        &mut measurements.execution_nanoseconds,
        started.elapsed().as_nanos(),
        &mut measurements.measurement_saturated,
    );
}

/// Runs `linear.calls` block-scaled FP8 products over consecutive row blocks
/// of the stored weight and scales. Call `i` reads weight bytes
/// `[i * weight_bytes, (i + 1) * weight_bytes)`, the scale rows that start at
/// `i * scale_bytes` (aligned because every block holds a whole number of
/// 128-row scale blocks), input bytes `[i * input_bytes, (i + 1) * input_bytes)`
/// and writes `out_features` F32 values at output offset `i * output_bytes`.
/// Each call is timed on its own; the caller synchronizes once afterwards.
#[allow(
    clippy::too_many_arguments,
    reason = "explicit borrowed stores keep the backend borrow disjoint from the views"
)]
fn fp8_calls<B: BlockScaledFp8LinearBackend>(
    memory: &mut B,
    weights: &DeviceStore<B::Allocation>,
    group: WeightGroupId,
    device: atlas_backends::DeviceId,
    linear: &Fp8Linear,
    input: (&B::Allocation, u64),
    activation_scales: Option<(&B::Allocation, u64)>,
    output: &mut B::Allocation,
    operation: usize,
    measurements: &mut crate::observability::ExecutionMeasurements,
) -> Result<(), RuntimeError> {
    let g = linear.geometry;
    let (weight_total, scale_total) = match (
        g.weight_bytes().checked_mul(linear.calls),
        g.scale_bytes().checked_mul(linear.calls),
    ) {
        (Some(w), Some(s)) => (w, s),
        _ => return Err(contract(operation)),
    };
    let weight = match weight_span(
        weights,
        group,
        linear.weight,
        weight_total,
        device,
        operation,
    ) {
        Ok(v) => v,
        Err(e) => return Err(e),
    };
    let scale = match weight_span(weights, group, linear.scale, scale_total, device, operation) {
        Ok(v) => v,
        Err(e) => return Err(e),
    };
    for call in 0..linear.calls {
        let x = match view(input, call * g.input_bytes(), g.input_bytes(), operation) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let w = match view(weight, call * g.weight_bytes(), g.weight_bytes(), operation) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let s = match view(scale, call * g.scale_bytes(), g.scale_bytes(), operation) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let out = match DeviceAllocationViewMut::new(
            &mut *output,
            call * g.output_bytes(),
            g.output_bytes(),
        ) {
            Ok(v) => v,
            Err(e) => return Err(backend(operation, NumericalExecutionOperation::Execute, e)),
        };
        let started = Instant::now();
        let result = match activation_scales {
            Some(scales) => {
                let a = match view(
                    scales,
                    call * g.activation_scale_bytes(),
                    g.activation_scale_bytes(),
                    operation,
                ) {
                    Ok(v) => v,
                    Err(e) => return Err(e),
                };
                memory.execute_block_scaled_fp8_linear_with_activation_scales_to_f32(
                    x, a, w, s, g, out,
                )
            }
            None => memory.execute_block_scaled_fp8_linear_to_f32(x, w, s, g, out),
        };
        add_execution(measurements, started);
        match result {
            Ok(()) => {}
            Err(e) => return Err(backend(operation, NumericalExecutionOperation::Execute, e)),
        }
    }
    Ok(())
}

impl<B: DeviceMemoryBackend> Runtime<B> {
    fn validate_latent_attention(
        &self,
        operation: usize,
        input: OperationInput,
    ) -> Result<CheckedLatentAttention, RuntimeError> {
        let op = match self.plan.operations().get(operation) {
            Some(v) => v,
            None => {
                return Err(RuntimeError::Scheduler(
                    crate::SchedulerError::UnknownOperation {
                        operation_index: operation,
                    },
                ));
            }
        };
        let plan = match (op.kind(), op.attention()) {
            (OperationKind::Attention { .. }, Some(AttentionPlan::LatentSink(v))) => v,
            _ => return Err(contract(operation)),
        };
        let execution = input.execution();
        let position = execution.token_position().value();
        if position > 0 {
            return Err(RuntimeError::PositionRequiresSequenceState {
                operation,
                position,
            });
        }
        let activation = match input {
            OperationInput::Activation { activation, .. } => activation,
            _ => return Err(contract(operation)),
        };
        let mut groups = op.required_weight_groups();
        let group = match groups.next() {
            Some(v) if groups.next().is_none() && op.routed_weight_groups().is_none() => v,
            _ => return Err(contract(operation)),
        };
        let expected = match self.expected_groups.get(&group) {
            Some(v) => v,
            None => return Err(contract(operation)),
        };
        let state = match self.residency.state(group) {
            Some(v) => v,
            None => return Err(RuntimeError::UnknownWeightGroup { group }),
        };
        if state.device() != TierState::Resident {
            return Err(RuntimeError::DeviceStateNotReady {
                group,
                device: state.device(),
            });
        }
        match self.device_store.validate_complete_group(
            group,
            &expected.tensor_ids,
            expected.byte_len,
        ) {
            Ok(()) => {}
            Err(source) => {
                return Err(RuntimeError::DeviceStoreContentsMismatch {
                    group,
                    device: state.device(),
                    source,
                });
            }
        }
        let stored = match self.device_store.group(group) {
            Some(v) => v,
            None => return Err(contract(operation)),
        };
        let device = self.device_memory.device().id();
        let geometry_error =
            |e: BackendError| backend(operation, NumericalExecutionOperation::Execute, e);
        let locate = |role: TensorRole, bytes: u64| -> Result<Located, RuntimeError> {
            let t = match expected.tensors.iter().find(|t| t.role == role) {
                Some(v) => v,
                None => return Err(contract(operation)),
            };
            let s = match stored.tensor(t.id) {
                Some(v) => v,
                None => return Err(contract(operation)),
            };
            if s.role() != role
                || s.shape() != t.shape
                || s.stored_dtype() != t.stored_dtype
                || s.byte_len() != t.byte_len
                || t.byte_len != bytes
                || s.device_id() != device
            {
                return Err(contract(operation));
            }
            Ok(Located {
                id: t.id,
                dtype: t.stored_dtype,
            })
        };
        let float_width = |role: TensorRole, features: u64| -> Result<Located, RuntimeError> {
            let width = match expected.tensors.iter().find(|t| t.role == role) {
                Some(t) if t.stored_dtype == StoredDType::Bf16 => 2,
                Some(t) if t.stored_dtype == StoredDType::F32 => 4,
                _ => return Err(contract(operation)),
            };
            match features.checked_mul(width) {
                Some(bytes) => locate(role, bytes),
                None => Err(contract(operation)),
            }
        };
        let fp8 = |weight: TensorRole,
                   scale: TensorRole,
                   in_features: u64,
                   out_features: u64,
                   calls: u64|
         -> Result<Fp8Linear, RuntimeError> {
            let call = match BlockScaledFp8Geometry::new(in_features, out_features / calls) {
                Ok(v) => v,
                Err(e) => return Err(geometry_error(e)),
            };
            let (weight_bytes, scale_bytes) = match (
                call.weight_bytes().checked_mul(calls),
                call.scale_bytes().checked_mul(calls),
            ) {
                (Some(w), Some(s)) => (w, s),
                _ => return Err(contract(operation)),
            };
            let weight = match locate(weight, weight_bytes) {
                Ok(v) => v,
                Err(e) => return Err(e),
            };
            let scale = match locate(scale, scale_bytes) {
                Ok(v) => v,
                Err(e) => return Err(e),
            };
            Ok(Fp8Linear {
                weight: weight.id,
                scale: scale.id,
                geometry: call,
                calls,
            })
        };
        let hidden = plan.hidden_size();
        let query = plan.query_width();
        let groups_count = plan.output_groups();
        // Grouped output-down rows align with scale rows only when the rank is
        // a whole number of 128-wide blocks. The plan guarantees it; the runtime
        // refuses to rely on that silently.
        if !plan.output_rank().is_multiple_of(128) {
            return Err(contract(operation));
        }
        let query_down = match fp8(
            TensorRole::QueryDownWeight,
            TensorRole::QueryDownScale,
            hidden,
            plan.query_rank(),
            1,
        ) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let query_up = match fp8(
            TensorRole::QueryUpWeight,
            TensorRole::QueryUpScale,
            plan.query_rank(),
            query,
            1,
        ) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let key_value = match fp8(
            TensorRole::KeyValueWeight,
            TensorRole::KeyValueScale,
            hidden,
            plan.head_dimension(),
            1,
        ) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let output_down = match fp8(
            TensorRole::OutputDownWeight,
            TensorRole::OutputDownScale,
            plan.group_width(),
            plan.latent_width(),
            groups_count,
        ) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let output_up = match fp8(
            TensorRole::OutputUpWeight,
            TensorRole::OutputUpScale,
            plan.latent_width(),
            hidden,
            1,
        ) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let query_norm = match float_width(TensorRole::QueryNormalization, plan.query_rank()) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let key_value_norm =
            match float_width(TensorRole::KeyValueNormalization, plan.head_dimension()) {
                Ok(v) => v,
                Err(e) => return Err(e),
            };
        let sink = match float_width(TensorRole::AttentionSink, plan.heads()) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let qat = QatMode::from_plan(&self.plan);
        let rounds = qat.is_some_and(|mode| mode.bf16);
        let head_norm =
            match UnweightedRmsGeometry::new(plan.heads(), plan.head_dimension(), plan.epsilon()) {
                Ok(v) if rounds => v.with_bf16_rounding(),
                Ok(v) => v,
                Err(e) => return Err(geometry_error(e)),
            };
        let yarn = match plan.rope().yarn() {
            Some(y) => match YarnParameters::new(
                y.factor(),
                y.original_sequence_length(),
                y.beta_fast(),
                y.beta_slow(),
            ) {
                Ok(v) => Some(v),
                Err(e) => return Err(geometry_error(e)),
            },
            None => None,
        };
        let rotary = |rows: u64, inverse: bool| -> Result<TailRotaryGeometry, RuntimeError> {
            match TailRotaryGeometry::new(
                rows,
                plan.head_dimension(),
                plan.rotary_dimensions(),
                plan.rope().base(),
                yarn,
                position,
                inverse,
            ) {
                Ok(v) => Ok(v),
                Err(e) => Err(geometry_error(e)),
            }
        };
        let query_rotary = match rotary(plan.heads(), false) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let key_value_rotary = match rotary(1, false) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let output_rotary = match rotary(plan.heads(), true) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let attention =
            match SinkAttentionGeometry::new(plan.heads(), plan.head_dimension(), 1, sink.dtype) {
                Ok(v) if rounds => v.with_bf16_rounding(),
                Ok(v) => v,
                Err(e) => return Err(geometry_error(e)),
            };
        // The reference fake-quantizes the non-RoPE features of the key/value row.
        let kv_fake = match qat {
            Some(mode) => match KvFakeQuantizationGeometry::new(
                plan.head_dimension() - plan.rotary_dimensions(),
                mode.kv_block,
            ) {
                Ok(v) => Some(v),
                Err(e) => return Err(geometry_error(e)),
            },
            None => None,
        };
        match row_span(
            &self.activation_store,
            activation,
            hidden,
            device,
            operation,
        ) {
            Ok(_) => {}
            Err(e) => return Err(e),
        }
        Ok(CheckedLatentAttention {
            input: activation,
            group,
            plan,
            query_down,
            query_up,
            key_value,
            output_down,
            output_up,
            query_norm,
            key_value_norm,
            sink,
            head_norm,
            query_rotary,
            key_value_rotary,
            output_rotary,
            attention,
            qat,
            kv_fake,
        })
    }
}

impl<B> Runtime<B>
where
    B: BlockScaledFp8LinearBackend
        + RmsNormalizationExecutionBackend
        + UnweightedRmsNormalizationExecutionBackend
        + TailRotaryExecutionBackend
        + SinkAttentionExecutionBackend
        + ActivationQuantizationExecutionBackend
        + KvFakeQuantizationExecutionBackend
        + Bf16RoundingExecutionBackend,
{
    #[allow(
        clippy::too_many_arguments,
        reason = "Explicit bounded output ownership and caller-owned numerical measurements are separate contracts"
    )]
    fn latent_intermediate(
        &mut self,
        operation: usize,
        execution: ExecutionContext,
        c: &CheckedLatentAttention,
        work: LatentWork,
        slots: &mut [Option<ActivationId>],
        index: usize,
        measurements: &mut crate::observability::ExecutionMeasurements,
    ) -> Result<ActivationId, RuntimeError> {
        let pending = match self.stage_latent(operation, execution, c, work, measurements) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let id = match self.publish_attention(operation, execution, pending) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        slots[index] = Some(id);
        Ok(id)
    }

    fn stage_latent(
        &mut self,
        operation: usize,
        execution: ExecutionContext,
        c: &CheckedLatentAttention,
        work: LatentWork,
        measurements: &mut crate::observability::ExecutionMeasurements,
    ) -> Result<Pending<B::Allocation>, RuntimeError> {
        let width = c.output_width(work);
        let bytes = match width.checked_mul(4) {
            Some(v) => v,
            None => return Err(contract(operation)),
        };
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
            vec![1, width],
            bytes,
            self.device_memory.device().id(),
            DeviceActivationSpan::new(0, 0, bytes),
        );
        staged.push_allocation(allocation, bytes);
        match self.execute_latent_work(operation, c, work, &mut staged, measurements) {
            Ok(()) => Ok(Pending { id, staged }),
            Err(primary) => {
                Err(self.discard_attention(operation, execution, Pending { id, staged }, primary))
            }
        }
    }

    fn build_latent_attention(
        &mut self,
        operation: usize,
        execution: ExecutionContext,
        c: &CheckedLatentAttention,
        slots: &mut [Option<ActivationId>; SLOTS],
        measurements: &mut crate::observability::ExecutionMeasurements,
    ) -> Result<Pending<B::Allocation>, RuntimeError> {
        macro_rules! step {
            ($work:expr, $slot:expr) => {
                match self.latent_intermediate(
                    operation,
                    execution,
                    c,
                    $work,
                    slots,
                    $slot,
                    measurements,
                ) {
                    Ok(id) => id,
                    Err(e) => return Err(e),
                }
            };
        }
        macro_rules! retire {
            ($($slot:expr),+) => {
                $(match self.retire_attention(slots, $slot) {
                    Ok(()) => {}
                    Err(e) => return Err(e),
                })+
            };
        }
        // A quantized-input policy quantizes the input of a projection into the one
        // quantized slot, which retires right after the projection that reads it.
        let hidden = c.plan.hidden_size();
        let quantized = c.qat.is_some();
        let qa_input = if quantized {
            step!(LatentWork::Quantize(c.input, hidden), QUANTIZED_SLOT)
        } else {
            c.input
        };
        let qa = step!(LatentWork::QueryDown(qa_input), 0);
        retire!(QUANTIZED_SLOT);
        let qr = step!(LatentWork::QueryNorm(qa), 1);
        retire!(0);
        let q0_input = if quantized {
            step!(
                LatentWork::Quantize(qr, c.plan.query_rank()),
                QUANTIZED_SLOT
            )
        } else {
            qr
        };
        let q0 = step!(LatentWork::QueryUp(q0_input), 2);
        retire!(QUANTIZED_SLOT, 1);
        let q1 = step!(LatentWork::HeadNorm(q0), 3);
        retire!(2);
        let q2 = step!(LatentWork::QueryRotary(q1), 4);
        retire!(3);
        let kva_input = if quantized {
            step!(LatentWork::Quantize(c.input, hidden), QUANTIZED_SLOT)
        } else {
            c.input
        };
        let kva = step!(LatentWork::KeyValueDown(kva_input), 5);
        retire!(QUANTIZED_SLOT);
        let kv0 = step!(LatentWork::KeyValueNorm(kva), 6);
        retire!(5);
        let kv1 = step!(LatentWork::KeyValueRotary(kv0), 7);
        retire!(6);
        let o0 = step!(LatentWork::Attend(q2, kv1), 8);
        retire!(4, 7);
        let o1 = step!(LatentWork::OutputRotary(o0), 9);
        retire!(8);
        let latent = step!(LatentWork::OutputDown(o1), 10);
        retire!(9);
        // The output projection quantizes the latent. Both the latent and its quantized
        // copy stay owned by their slots until the staged output is published.
        let up_input = if quantized {
            step!(
                LatentWork::Quantize(latent, c.plan.latent_width()),
                QUANTIZED_SLOT
            )
        } else {
            latent
        };
        self.stage_latent(
            operation,
            execution,
            c,
            LatentWork::OutputUp(up_input),
            measurements,
        )
    }

    fn execute_latent_work(
        &mut self,
        operation: usize,
        c: &CheckedLatentAttention,
        work: LatentWork,
        staged: &mut StagedDeviceActivation<B::Allocation>,
        measurements: &mut crate::observability::ExecutionMeasurements,
    ) -> Result<(), RuntimeError> {
        let device = self.device_memory.device().id();
        let plan = c.plan;
        let group = c.group;
        // Disjoint field borrows: the stores are read while the backend runs.
        let activations = &self.activation_store;
        let weights = &self.device_store;
        let backend_memory = &mut self.device_memory;
        let output = match staged.allocation_mut(0) {
            Some(v) => v,
            None => return Err(contract(operation)),
        };
        let span =
            |id: ActivationId, width: u64| row_span(activations, id, width, device, operation);
        let row = |id: ActivationId,
                   width: u64|
         -> Result<DeviceAllocationView<'_, B::Allocation>, RuntimeError> {
            match span(id, width) {
                Ok(s) => view(s, 0, width * 4, operation),
                Err(e) => Err(e),
            }
        };
        // The input of a quantized projection: under a quantized-input policy the
        // activation is the `[width + width / block]` quantized row, whose scales follow
        // the values; otherwise it is the plain `[width]` row.
        let projection_input =
            |id: ActivationId,
             width: u64|
             -> Result<ProjectionSpans<'_, B::Allocation>, RuntimeError> {
                match c.qat {
                    Some(qat) => {
                        let s = match span(id, width + width / qat.activation_block) {
                            Ok(v) => v,
                            Err(e) => return Err(e),
                        };
                        Ok((s, Some((s.0, s.1 + width * 4))))
                    }
                    None => match span(id, width) {
                        Ok(s) => Ok((s, None)),
                        Err(e) => Err(e),
                    },
                }
            };
        let float_weight =
            |tensor: &Located,
             features: u64|
             -> Result<DeviceAllocationView<'_, B::Allocation>, RuntimeError> {
                let element = if tensor.dtype == StoredDType::Bf16 {
                    2
                } else {
                    4
                };
                let bytes = features * element;
                match weight_span(weights, group, tensor.id, bytes, device, operation) {
                    Ok(s) => view(s, 0, bytes, operation),
                    Err(e) => Err(e),
                }
            };
        let execution_error =
            |e: BackendError| backend(operation, NumericalExecutionOperation::Execute, e);
        let result = match work {
            LatentWork::Quantize(id, width) => {
                let block = match c.qat {
                    Some(qat) => qat.activation_block,
                    None => return Err(contract(operation)),
                };
                let x = match row(id, width) {
                    Ok(v) => v,
                    Err(e) => return Err(e),
                };
                // Quantization synchronizes for itself: nothing else runs for this step.
                let mut timing = Timing {
                    execution: &mut measurements.execution_nanoseconds,
                    synchronization: &mut measurements.synchronization_nanoseconds,
                    saturated: &mut measurements.measurement_saturated,
                };
                return match quantize_activation(
                    backend_memory,
                    x,
                    width,
                    block,
                    output,
                    &mut timing,
                ) {
                    Ok(()) => Ok(()),
                    Err(failure) => {
                        let (phase, source) = failure.into_parts();
                        Err(backend(operation, phase, source))
                    }
                };
            }
            LatentWork::QueryDown(id) | LatentWork::KeyValueDown(id) => {
                let linear = match work {
                    LatentWork::QueryDown(_) => &c.query_down,
                    _ => &c.key_value,
                };
                let (input, scales) = match projection_input(id, plan.hidden_size()) {
                    Ok(v) => v,
                    Err(e) => return Err(e),
                };
                fp8_calls(
                    backend_memory,
                    weights,
                    group,
                    device,
                    linear,
                    input,
                    scales,
                    output,
                    operation,
                    measurements,
                )
            }
            LatentWork::QueryUp(id) => {
                let (input, scales) = match projection_input(id, plan.query_rank()) {
                    Ok(v) => v,
                    Err(e) => return Err(e),
                };
                fp8_calls(
                    backend_memory,
                    weights,
                    group,
                    device,
                    &c.query_up,
                    input,
                    scales,
                    output,
                    operation,
                    measurements,
                )
            }
            LatentWork::OutputDown(id) => {
                // The reference einsum has no activation quantization, in either mode.
                let input = match span(id, plan.query_width()) {
                    Ok(v) => v,
                    Err(e) => return Err(e),
                };
                fp8_calls(
                    backend_memory,
                    weights,
                    group,
                    device,
                    &c.output_down,
                    input,
                    None,
                    output,
                    operation,
                    measurements,
                )
            }
            LatentWork::OutputUp(id) => {
                let (input, scales) = match projection_input(id, plan.latent_width()) {
                    Ok(v) => v,
                    Err(e) => return Err(e),
                };
                fp8_calls(
                    backend_memory,
                    weights,
                    group,
                    device,
                    &c.output_up,
                    input,
                    scales,
                    output,
                    operation,
                    measurements,
                )
            }
            LatentWork::QueryNorm(id) | LatentWork::KeyValueNorm(id) => {
                let (features, norm) = match work {
                    LatentWork::QueryNorm(_) => (plan.query_rank(), &c.query_norm),
                    _ => (plan.head_dimension(), &c.key_value_norm),
                };
                let x = match row(id, features) {
                    Ok(v) => v,
                    Err(e) => return Err(e),
                };
                let w = match float_weight(norm, features) {
                    Ok(v) => v,
                    Err(e) => return Err(e),
                };
                let out = match DeviceAllocationViewMut::new(&mut *output, 0, features * 4) {
                    Ok(v) => v,
                    Err(e) => return Err(execution_error(e)),
                };
                let started = Instant::now();
                let r = backend_memory.execute_rms_normalization(
                    x,
                    w,
                    features,
                    norm.dtype,
                    plan.epsilon(),
                    out,
                );
                add_execution(measurements, started);
                r.map_err(execution_error)
            }
            LatentWork::HeadNorm(id) => {
                let x = match row(id, plan.query_width()) {
                    Ok(v) => v,
                    Err(e) => return Err(e),
                };
                let out =
                    match DeviceAllocationViewMut::new(&mut *output, 0, plan.query_width() * 4) {
                        Ok(v) => v,
                        Err(e) => return Err(execution_error(e)),
                    };
                let started = Instant::now();
                let r = backend_memory.execute_unweighted_rms_normalization(x, c.head_norm, out);
                add_execution(measurements, started);
                r.map_err(execution_error)
            }
            LatentWork::QueryRotary(id)
            | LatentWork::OutputRotary(id)
            | LatentWork::KeyValueRotary(id) => {
                let (width, geometry) = match work {
                    LatentWork::QueryRotary(_) => (plan.query_width(), c.query_rotary),
                    LatentWork::OutputRotary(_) => (plan.query_width(), c.output_rotary),
                    _ => (plan.head_dimension(), c.key_value_rotary),
                };
                let x = match row(id, width) {
                    Ok(v) => v,
                    Err(e) => return Err(e),
                };
                let out = match DeviceAllocationViewMut::new(&mut *output, 0, width * 4) {
                    Ok(v) => v,
                    Err(e) => return Err(execution_error(e)),
                };
                let started = Instant::now();
                let r = backend_memory.execute_tail_rotary(x, geometry, out);
                add_execution(measurements, started);
                r.map_err(execution_error)
            }
            LatentWork::Attend(q, kv) => {
                let query = match row(q, plan.query_width()) {
                    Ok(v) => v,
                    Err(e) => return Err(e),
                };
                let keys = match row(kv, plan.head_dimension()) {
                    Ok(v) => v,
                    Err(e) => return Err(e),
                };
                let sinks = match float_weight(&c.sink, plan.heads()) {
                    Ok(v) => v,
                    Err(e) => return Err(e),
                };
                let out =
                    match DeviceAllocationViewMut::new(&mut *output, 0, plan.query_width() * 4) {
                        Ok(v) => v,
                        Err(e) => return Err(execution_error(e)),
                    };
                let started = Instant::now();
                let r = backend_memory.execute_sink_attention(query, keys, sinks, c.attention, out);
                add_execution(measurements, started);
                r.map_err(execution_error)
            }
        };
        match result {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        let started = Instant::now();
        let sync = match work {
            LatentWork::Quantize(..) => backend_memory.synchronize_activation_quantization(),
            LatentWork::QueryDown(_)
            | LatentWork::QueryUp(_)
            | LatentWork::KeyValueDown(_)
            | LatentWork::OutputDown(_)
            | LatentWork::OutputUp(_) => backend_memory.synchronize_block_scaled_fp8_linear(),
            LatentWork::QueryNorm(_) | LatentWork::KeyValueNorm(_) => {
                backend_memory.synchronize_rms_normalization()
            }
            LatentWork::HeadNorm(_) => backend_memory.synchronize_unweighted_rms_normalization(),
            LatentWork::QueryRotary(_)
            | LatentWork::OutputRotary(_)
            | LatentWork::KeyValueRotary(_) => backend_memory.synchronize_tail_rotary(),
            LatentWork::Attend(..) => backend_memory.synchronize_sink_attention(),
        };
        crate::observability::add_time(
            &mut measurements.synchronization_nanoseconds,
            started.elapsed().as_nanos(),
            &mut measurements.measurement_saturated,
        );
        match sync {
            Ok(()) => {}
            Err(e) => {
                return Err(backend(
                    operation,
                    NumericalExecutionOperation::Synchronize,
                    e,
                ));
            }
        }
        let qat = match c.qat {
            Some(qat) => qat,
            None => return Ok(()),
        };
        // The reference returns BF16 from every projection, norm and rotation here; the
        // weightless head RMS and the sink attention round inside their own kernels.
        let rounds = qat.bf16
            && !matches!(
                work,
                LatentWork::Quantize(..) | LatentWork::HeadNorm(_) | LatentWork::Attend(..)
            );
        if rounds {
            let mut timing = Timing {
                execution: &mut measurements.execution_nanoseconds,
                synchronization: &mut measurements.synchronization_nanoseconds,
                saturated: &mut measurements.measurement_saturated,
            };
            match round_bf16_in_place(backend_memory, output, 0, c.output_width(work), &mut timing)
            {
                Ok(()) => {}
                Err(failure) => {
                    let (phase, source) = failure.into_parts();
                    return Err(backend(operation, phase, source));
                }
            }
        }
        // `kv[..., :-rope_dim]` is fake-quantized after the rotation and its rounding.
        if let (LatentWork::KeyValueRotary(_), Some(geometry)) = (work, c.kv_fake) {
            let span = match DeviceAllocationViewMut::new(output, 0, geometry.bytes()) {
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
            let synchronized = backend_memory.synchronize_kv_fake_quantization();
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

    pub(super) fn execute_latent_attention(
        &mut self,
        operation: usize,
        input: OperationInput,
        measurements: &mut crate::observability::ExecutionMeasurements,
    ) -> Result<SchedulerActionOutcome, RuntimeError> {
        let checked = match self.validate_latent_attention(operation, input) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let mut slots = [None; SLOTS];
        let execution = input.execution();
        let result =
            self.build_latent_attention(operation, execution, &checked, &mut slots, measurements);
        let pending = match result {
            Ok(v) => v,
            Err(primary) => {
                return Err(match self.drain_attention(&mut slots, Some(primary)) {
                    Some(e) => e,
                    None => contract(operation),
                });
            }
        };
        match self.drain_attention(&mut slots, None) {
            None => {}
            Some(primary) => {
                return Err(self.discard_attention(operation, execution, pending, primary));
            }
        }
        let id = match self.publish_attention(operation, execution, pending) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let hidden = checked.plan.hidden_size();
        Ok(SchedulerActionOutcome::Executed {
            operation_index: operation,
            activation: id,
            logical_dtype: StoredDType::F32,
            shape: [1, hidden],
            byte_len: hidden * 4,
        })
    }
}
