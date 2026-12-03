//! The per-token inputs of an indexed layer's selection: the indexer query rows
//! and the head weights, both computed from the layer's own activations.
//!
//! Query (oracle `Indexer::select`): `linear(qr, wq_b)`, then per head the
//! rotary on the last rotary dimensions at the token position, the Hadamard
//! rotation and, under QAT, the FP4 fake quantization. Head weights:
//! `bf(bf(matvec_dense(x, weights_proj)) * scale)` with `x` the layer's
//! attention input. `bf` is the BF16 round under QAT and the identity in F32
//! mode, exactly `qat.bf16` here.

use super::compressor_work::{float_view, row_view};
use super::indexer_work::{executed, synchronized};
use super::*;
use atlas_core::{IndexerGeometry, TensorRole};

type Fp8Maker<'a> =
    &'a dyn Fn(TensorRole, TensorRole, u64, u64, u64) -> Result<Fp8Linear, RuntimeError>;
type FloatMaker<'a> = &'a dyn Fn(TensorRole, u64) -> Result<Located, RuntimeError>;
type RotaryMaker<'a> = &'a dyn Fn(u64, u64, bool, u64) -> Result<TailRotaryGeometry, RuntimeError>;
type GeometryError<'a> = &'a dyn Fn(BackendError) -> RuntimeError;

pub(super) fn indexer_query_of(
    (operation, plan, index, numerics): (
        usize,
        LatentSinkAttentionPlan,
        IndexerGeometry,
        IndexerNumerics,
    ),
    (fp8, float_width, rotary_wide, geometry_error): (
        Fp8Maker<'_>,
        FloatMaker<'_>,
        RotaryMaker<'_>,
        GeometryError<'_>,
    ),
    position: u64,
) -> Result<IndexerQuery, RuntimeError> {
    let (heads, head_dim) = (index.heads(), index.head_dim());
    let width = match heads.checked_mul(head_dim) {
        Some(v) => v,
        None => return Err(contract(operation)),
    };
    let up = match fp8(
        TensorRole::IndexerQueryUpWeight,
        TensorRole::IndexerQueryUpScale,
        plan.query_rank(),
        width,
        1,
    ) {
        Ok(v) => v,
        Err(e) => return Err(e),
    };
    let elements = match heads.checked_mul(plan.hidden_size()) {
        Some(v) => v,
        None => return Err(contract(operation)),
    };
    let head_weight = match float_width(TensorRole::IndexerHeadWeight, elements) {
        Ok(v) => v,
        Err(e) => return Err(e),
    };
    let rotary = match rotary_wide(head_dim, heads, false, position) {
        Ok(v) => v,
        Err(e) => return Err(e),
    };
    let hadamard = match HadamardFp4Geometry::new(heads, head_dim, numerics) {
        Ok(v) => v,
        Err(e) => return Err(geometry_error(e)),
    };
    Ok(IndexerQuery {
        up,
        head_weight,
        rotary,
        hadamard,
        numerics,
        heads,
        head_dim,
        top_k: u64::from(index.top_k()),
    })
}

fn projection<A: DeviceAllocation>(
    store: &DeviceActivationStore<A>,
    qat: Option<QatMode>,
    id: ActivationId,
    width: u64,
    (device, operation): (atlas_backend::DeviceId, usize),
) -> Result<ProjectionSpans<'_, A>, RuntimeError> {
    match qat {
        Some(qat) => {
            let s = match row_span(
                store,
                id,
                width + width / qat.activation_block,
                device,
                operation,
            ) {
                Ok(v) => v,
                Err(e) => return Err(e),
            };
            Ok((s, Some((s.0, s.1 + width * 4))))
        }
        None => match row_span(store, id, width, device, operation) {
            Ok(s) => Ok((s, None)),
            Err(e) => Err(e),
        },
    }
}

fn round_row<B: Bf16RoundingExecutionBackend>(
    memory: &mut B,
    output: &mut B::Allocation,
    elements: u64,
    measurements: &mut crate::observability::ExecutionMeasurements,
    operation: usize,
) -> Result<(), RuntimeError> {
    let mut timing = Timing {
        execution: &mut measurements.execution_nanoseconds,
        synchronization: &mut measurements.synchronization_nanoseconds,
        saturated: &mut measurements.measurement_saturated,
        defer: measurements.defer,
    };
    match round_bf16_in_place(memory, output, 0, elements, &mut timing) {
        Ok(()) => Ok(()),
        Err(failure) => {
            let (phase, source) = failure.into_parts();
            Err(backend(operation, phase, source))
        }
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
    #[allow(
        clippy::too_many_arguments,
        reason = "explicit slot ownership and caller-owned measurements are separate contracts"
    )]
    pub(super) fn indexer_intermediate(
        &mut self,
        operation: usize,
        execution: ExecutionContext,
        width: u64,
        slots: &mut [Option<ActivationId>],
        slot: usize,
        fill: impl FnOnce(&mut Self, &mut B::Allocation) -> Result<(), RuntimeError>,
    ) -> Result<ActivationId, RuntimeError> {
        let pending = match self.stage_activation(operation, execution, width, |this, staged| {
            match staged.allocation_mut(0) {
                Some(output) => fill(this, output),
                None => Err(contract(operation)),
            }
        }) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let id = match self.publish_attention(operation, execution, pending) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        slots[slot] = Some(id);
        Ok(id)
    }

    pub(super) fn build_indexer_query(
        &mut self,
        operation: usize,
        execution: ExecutionContext,
        c: &CheckedLatentAttention,
        input: ActivationId,
        slots: &mut [Option<ActivationId>; SLOTS],
        measurements: &mut crate::observability::ExecutionMeasurements,
    ) -> Result<(), RuntimeError> {
        let indexer = match &c.indexer {
            Some(v) => v,
            None => return Err(contract(operation)),
        };
        let q = &indexer.query;
        let width = match q.heads.checked_mul(q.head_dim) {
            Some(v) => v,
            None => return Err(contract(operation)),
        };
        let rounds = c.qat.is_some_and(|qat| qat.bf16);
        let projected = match self.indexer_intermediate(
            operation,
            execution,
            width,
            slots,
            INDEXER_TEMP_SLOT,
            |this, output| {
                let device = this.device_memory.device().id();
                let (spans, scales) = match projection(
                    &this.activation_store,
                    c.qat,
                    input,
                    c.plan.query_rank(),
                    (device, operation),
                ) {
                    Ok(v) => v,
                    Err(e) => return Err(e),
                };
                match fp8_calls(
                    &mut this.device_memory,
                    &this.device_store,
                    c.group,
                    device,
                    &q.up,
                    spans,
                    scales,
                    output,
                    operation,
                    measurements,
                ) {
                    Ok(()) => {}
                    Err(e) => return Err(e),
                }
                let started = Instant::now();
                let synced = wait_unless_deferred(measurements.defer, || {
                    this.device_memory.synchronize_block_scaled_fp8_linear()
                });
                match synchronized(measurements, started, synced, operation) {
                    Ok(()) => {}
                    Err(e) => return Err(e),
                }
                if rounds {
                    return round_row(
                        &mut this.device_memory,
                        output,
                        width,
                        measurements,
                        operation,
                    );
                }
                Ok(())
            },
        ) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        match self.indexer_intermediate(
            operation,
            execution,
            width,
            slots,
            INDEXER_QUERY_SLOT,
            |this, output| {
                let device = this.device_memory.device().id();
                let x = match row_view(
                    &this.activation_store,
                    projected,
                    width,
                    (device, operation),
                ) {
                    Ok(v) => v,
                    Err(e) => return Err(e),
                };
                let out = match DeviceAllocationViewMut::new(&mut *output, 0, width * 4) {
                    Ok(v) => v,
                    Err(e) => {
                        return Err(backend(operation, NumericalExecutionOperation::Execute, e));
                    }
                };
                let started = Instant::now();
                let ran = this.device_memory.execute_tail_rotary(x, q.rotary, out);
                match executed(measurements, started, ran, operation) {
                    Ok(()) => {}
                    Err(e) => return Err(e),
                }
                let started = Instant::now();
                let synced = wait_unless_deferred(measurements.defer, || {
                    this.device_memory.synchronize_tail_rotary()
                });
                match synchronized(measurements, started, synced, operation) {
                    Ok(()) => {}
                    Err(e) => return Err(e),
                }
                if rounds {
                    match round_row(
                        &mut this.device_memory,
                        output,
                        width,
                        measurements,
                        operation,
                    ) {
                        Ok(()) => {}
                        Err(e) => return Err(e),
                    }
                }
                let rows = match DeviceAllocationViewMut::new(&mut *output, 0, q.hadamard.bytes()) {
                    Ok(v) => v,
                    Err(e) => {
                        return Err(backend(operation, NumericalExecutionOperation::Execute, e));
                    }
                };
                let started = Instant::now();
                let ran = this.device_memory.execute_hadamard_fp4(rows, q.hadamard);
                match executed(measurements, started, ran, operation) {
                    Ok(()) => {}
                    Err(e) => return Err(e),
                }
                let started = Instant::now();
                let synced = wait_unless_deferred(measurements.defer, || {
                    this.device_memory.synchronize_hadamard_fp4()
                });
                synchronized(measurements, started, synced, operation)
            },
        ) {
            Ok(_) => {}
            Err(e) => return Err(e),
        }
        self.retire_attention(slots, INDEXER_TEMP_SLOT)
    }

    pub(super) fn build_head_weights(
        &mut self,
        operation: usize,
        execution: ExecutionContext,
        c: &CheckedLatentAttention,
        slots: &mut [Option<ActivationId>; SLOTS],
        measurements: &mut crate::observability::ExecutionMeasurements,
    ) -> Result<(), RuntimeError> {
        let indexer = match &c.indexer {
            Some(v) => v,
            None => return Err(contract(operation)),
        };
        let q = &indexer.query;
        let heads = q.heads;
        let hidden = c.plan.hidden_size();
        let rounds = c.qat.is_some_and(|qat| qat.bf16);
        let projected = match self.indexer_intermediate(
            operation,
            execution,
            heads,
            slots,
            INDEXER_TEMP_SLOT,
            |this, output| {
                let device = this.device_memory.device().id();
                let x = match row_view(&this.activation_store, c.input, hidden, (device, operation))
                {
                    Ok(v) => v,
                    Err(e) => return Err(e),
                };
                let elements = hidden * heads;
                let w = match float_view(
                    &this.device_store,
                    c.group,
                    &q.head_weight,
                    elements,
                    (device, operation),
                ) {
                    Ok(v) => v,
                    Err(e) => return Err(e),
                };
                let out = match DeviceAllocationViewMut::new(&mut *output, 0, heads * 4) {
                    Ok(v) => v,
                    Err(e) => {
                        return Err(backend(operation, NumericalExecutionOperation::Execute, e));
                    }
                };
                let started = Instant::now();
                let ran = this.device_memory.execute_linear_to_f32(
                    x,
                    w,
                    hidden,
                    heads,
                    q.head_weight.dtype,
                    out,
                );
                match executed(measurements, started, ran, operation) {
                    Ok(()) => {}
                    Err(e) => return Err(e),
                }
                let started = Instant::now();
                let synced = wait_unless_deferred(measurements.defer, || {
                    this.device_memory.synchronize_linear_execution()
                });
                match synchronized(measurements, started, synced, operation) {
                    Ok(()) => {}
                    Err(e) => return Err(e),
                }
                if rounds {
                    return round_row(
                        &mut this.device_memory,
                        output,
                        heads,
                        measurements,
                        operation,
                    );
                }
                Ok(())
            },
        ) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let scale = ((q.head_dim as f64).powf(-0.5) * (heads as f64).powf(-0.5)) as f32;
        match self.indexer_intermediate(
            operation,
            execution,
            heads,
            slots,
            INDEXER_WEIGHTS_SLOT,
            |this, output| {
                let device = this.device_memory.device().id();
                let x = match row_view(
                    &this.activation_store,
                    projected,
                    heads,
                    (device, operation),
                ) {
                    Ok(v) => v,
                    Err(e) => return Err(e),
                };
                let out = match DeviceAllocationViewMut::new(&mut *output, 0, heads * 4) {
                    Ok(v) => v,
                    Err(e) => {
                        return Err(backend(operation, NumericalExecutionOperation::Execute, e));
                    }
                };
                let started = Instant::now();
                let ran = this.device_memory.execute_scale(x, heads, scale, out);
                match executed(measurements, started, ran, operation) {
                    Ok(()) => {}
                    Err(e) => return Err(e),
                }
                let started = Instant::now();
                let synced = wait_unless_deferred(measurements.defer, || {
                    this.device_memory.synchronize_scale()
                });
                match synchronized(measurements, started, synced, operation) {
                    Ok(()) => {}
                    Err(e) => return Err(e),
                }
                if rounds {
                    return round_row(
                        &mut this.device_memory,
                        output,
                        heads,
                        measurements,
                        operation,
                    );
                }
                Ok(())
            },
        ) {
            Ok(_) => {}
            Err(e) => return Err(e),
        }
        self.retire_attention(slots, INDEXER_TEMP_SLOT)
    }
}
