//! Consumes the normalized mixed row and produces the sublayer output; no norm
//! and no residual, the hyper-connection operations own both.
//!
//! Sequence (each step publishes one `[1, width]` F32 activation):
//!
//! ```text
//!  0 qa  = FP8(x, query_down)             [q_rank]
//!  1 qr  = RMS(qa, query_norm)            [q_rank]       retire qa
//!  2 q0  = FP8(qr, query_up)              [heads * head] retire qr
//!  3 q1  = weightless per-head RMS(q0)    [heads * head] retire q0 (only if the
//!                                          plan normalizes the query heads)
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
use crate::{KvAttentionError, PositionSelections};
use atlas_backend::ModelBackend;
use atlas_backend::{
    Bf16RoundingExecutionBackend, BlockScaledFp8Geometry, BlockScaledFp8LinearBackend,
    CompressorPoolGeometry, HadamardFp4Geometry, IndexerNumerics, IndexerScoreGeometry,
    KvFakeQuantizationGeometry, NumericalExecutionOperation, OverlappedCompressorPoolGeometry,
    PreviousPoolGroup, RowGatherGeometry, SinkAttentionGeometry, TailRotaryGeometry,
    UnweightedRmsGeometry, YarnParameters,
};
use atlas_core::{
    AttentionPlan, CompressorGeometry, ExecutionContext, KvCacheId, LatentSinkAttentionPlan,
};
pub(super) use shared_checks::shared_rows_are_quantizable;
use shared_checks::{CheckedSharedRows, SharedRun};
mod cached;
mod compressor;
mod compressor_checks;
mod compressor_work;
mod indexed;
mod indexer_query;
mod indexer_select;
mod indexer_work;
mod latent_work;
mod projection;
mod shared;
mod shared_checks;
mod shared_rows;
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

/// A projection stored as an FP8 weight with its scales, or as one dense matrix
/// (`scale` is `None`) of type `dtype`. `geometry` describes one call, whose
/// weight takes `weight_bytes`; `calls` is the number of equal row-blocks of the
/// stored tensors one execution walks (the output-down projection runs one call
/// per output group).
struct Projection {
    weight: TensorId,
    scale: Option<TensorId>,
    dtype: StoredDType,
    geometry: BlockScaledFp8Geometry,
    weight_bytes: u64,
    calls: u64,
}

struct CheckedLatentAttention {
    input: ActivationId,
    group: WeightGroupId,
    plan: LatentSinkAttentionPlan,
    query_down: Projection,
    query_up: Projection,
    key_value: Projection,
    output_down: Projection,
    output_up: Projection,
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
    output_fake: Option<KvFakeQuantizationGeometry>,
    compressor: Option<CheckedCompressor>,
    indexer: Option<CheckedIndexer>,
    shared: Option<CheckedSharedRows>,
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

/// What happens to the rotated index queries before they are scored.
#[derive(Clone, Copy)]
enum QueryFinish {
    Hadamard(HadamardFp4Geometry),
    Quantized(KvFakeQuantizationGeometry),
    Plain,
}

struct IndexerQuery {
    up: Projection,
    head_weight: Located,
    rotary: TailRotaryGeometry,
    finish: QueryFinish,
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

enum LatentKeys<'a> {
    Own,
    Window(KvCacheId, u64),
    Compressor(CompressorRun),
    Shared(SharedRun, &'a mut PositionSelections),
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
    /// The layer's own index query, whichever compressor owns the keys.
    fn index_query(&self) -> Option<&IndexerQuery> {
        match (&self.indexer, &self.shared) {
            (Some(indexer), _) => Some(&indexer.query),
            (None, Some(shared)) => shared.query.as_ref(),
            (None, None) => None,
        }
    }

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
