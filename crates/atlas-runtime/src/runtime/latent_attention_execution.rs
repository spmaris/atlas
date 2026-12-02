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
use super::attention_execution::{Pending, backend, contract, kv_error, kv_view_error};
use super::quantization_execution::{QatMode, Timing, quantize_activation, round_bf16_in_place};
use super::*;
use crate::KvAttentionError;
use atlas_backend::{
    ActivationQuantizationExecutionBackend, Bf16RoundingExecutionBackend, BlockScaledFp8Geometry,
    BlockScaledFp8LinearBackend, CompressorPoolExecutionBackend, CompressorPoolGeometry,
    DeviceCopyExecutionBackend, HadamardFp4Geometry, IndexerNumerics, IndexerScoreGeometry,
    KvFakeQuantizationExecutionBackend, KvFakeQuantizationGeometry, LinearExecutionBackend,
    NumericalExecutionOperation, OverlappedCompressorPoolGeometry, PreviousPoolGroup,
    RmsNormalizationExecutionBackend, RowGatherGeometry, SinkAttentionExecutionBackend,
    SinkAttentionGeometry, TailRotaryExecutionBackend, TailRotaryGeometry, UnweightedRmsGeometry,
    UnweightedRmsNormalizationExecutionBackend, YarnParameters,
};
use atlas_core::{
    AttentionPlan, CompressorGeometry, ExecutionContext, KvCacheId, LatentSinkAttentionPlan,
};
mod cached;
mod compressor;
mod compressor_work;
mod indexed;
mod indexer_query;
mod indexer_select;
mod indexer_work;
mod latent_work;
mod staging;
mod validation;

#[cfg(test)]
mod cached_tests;
#[cfg(test)]
mod compressor_tests;
#[cfg(test)]
mod indexed_attention_tests;
#[cfg(test)]
mod indexed_score_tests;
#[cfg(test)]
mod tests;

/// One ownership slot per intermediate. A slot is filled right after the
/// activation is published and emptied when the activation is retired. The
/// last slot holds the quantized activation of a quantized-input policy: only
/// one exists at a time, so one slot serves every quantized projection.
const SLOTS: usize = 19;
const QUANTIZED_SLOT: usize = 11;
const POOLED_SLOT: usize = 12;
const POOLED_NORM_SLOT: usize = 13;
const GATHERED_SLOT: usize = 14;
const INDEXER_TEMP_SLOT: usize = 15;
const INDEXER_QUERY_SLOT: usize = 16;
const INDEXER_WEIGHTS_SLOT: usize = 17;
const INDEXER_SCORES_SLOT: usize = 18;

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
    compressor: Option<CheckedCompressor>,
    indexer: Option<CheckedIndexer>,
}

#[derive(Clone, Copy)]
enum Pool {
    /// Coefficient 1: one row of `head_dim` channels from `ratio` rows.
    Plain(CompressorPoolGeometry),
    /// Coefficient 2: the previous group's first-half channels overlap this group's.
    Overlapped(OverlappedCompressorPoolGeometry),
}

impl Pool {
    fn ratio(self) -> u64 {
        match self {
            Self::Plain(pool) => pool.ratio(),
            Self::Overlapped(pool) => pool.ratio(),
        }
    }
}

#[derive(Clone, Copy)]
enum Side {
    Main,
    Indexer,
}

struct CheckedIndexer {
    compressor: CheckedCompressor,
    hadamard: HadamardFp4Geometry,
    query: IndexerQuery,
}

struct IndexerQuery {
    up: Fp8Linear,
    head_weight: Located,
    rotary: TailRotaryGeometry,
    hadamard: HadamardFp4Geometry,
    numerics: IndexerNumerics,
    heads: u64,
    head_dim: u64,
    top_k: u64,
}

struct CheckedCompressor {
    width: u64,
    row: u64,
    bias: Located,
    key_value: Located,
    gate: Located,
    norm: Located,
    pool: Pool,
    rotary: TailRotaryGeometry,
    keys: u64,
}

#[derive(Clone, Copy)]
struct CompressorRun {
    window: KvCacheId,
    first_row: u64,
    pre_pool: KvCacheId,
    compressed: Option<KvCacheId>,
    group_first: Option<u64>,
    indexer: Option<IndexerRun>,
    committed_compressed: u64,
}

#[derive(Clone, Copy)]
struct IndexerRun {
    pre_pool: KvCacheId,
    compressed: Option<KvCacheId>,
}

#[derive(Clone, Copy)]
enum LatentKeys {
    Own,
    Window(KvCacheId, u64),
    Compressor(CompressorRun),
}

#[derive(Clone, Copy)]
enum CompressorWork {
    Pool(Side, KvCacheId, u64),
    Norm(Side, ActivationId),
    Gather(CompressorRun),
    Attend(ActivationId, ActivationId),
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
    AttendWindow(ActivationId, KvCacheId, u64),
    OutputRotary(ActivationId),
    OutputDown(ActivationId),
    OutputUp(ActivationId),
    Compressed(CompressorWork),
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
            | LatentWork::AttendWindow(..)
            | LatentWork::OutputRotary(_) => plan.query_width(),
            LatentWork::KeyValueDown(_)
            | LatentWork::KeyValueNorm(_)
            | LatentWork::KeyValueRotary(_) => plan.head_dimension(),
            LatentWork::OutputDown(_) => plan.latent_width(),
            LatentWork::OutputUp(_) => plan.hidden_size(),
            LatentWork::Compressed(work) => self.compressor_output_width(work),
        }
    }
}

fn row_span<A: DeviceAllocation>(
    store: &DeviceActivationStore<A>,
    id: ActivationId,
    width: u64,
    device: atlas_backend::DeviceId,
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
    device: atlas_backend::DeviceId,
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
    device: atlas_backend::DeviceId,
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
