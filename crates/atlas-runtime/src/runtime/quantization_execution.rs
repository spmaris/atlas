//! Under `DynamicBlockFp8Ue8m0` a quantized activation is published as one
//! F32 `[1, n + n / block]` activation: the `n` E4M3-decoded values followed by
//! the `n / block` block scales (see `ActivationQuantizationGeometry`).

use std::time::Instant;

use atlas_backend::{
    ActivationQuantizationExecutionBackend, ActivationQuantizationGeometry, BackendError,
    Bf16RoundingExecutionBackend, Bf16RoundingGeometry, DeviceAllocationView,
    DeviceAllocationViewMut, DeviceMemoryBackend, KvFakeQuantizationGeometry,
    NumericalExecutionOperation,
};
use atlas_core::{
    AttentionPlan, DynamicBlockFp8Ue8m0Policy, Fp8BlockEdge, KvQuantizationSpan,
    LatentSinkAttentionPlan, ModelPlan, Operation, OperationKind, OutputRounding,
    QuantizedInputPolicy, StoredDType,
};

use super::Runtime;
use super::latent_attention_execution::shared_rows_are_quantizable;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct QatMode {
    /// Width of the activation quantization blocks (equal to the FP8 weight
    /// scale block, which the activation-scaled FP8 product requires).
    pub(crate) activation_block: u64,
    pub(crate) kv_block: u64,
    pub(crate) kv_span: KvQuantizationSpan,
    /// The input of the grouped output-down projection is quantized too.
    pub(crate) output_down_input: bool,
    pub(crate) bf16: bool,
}

impl QatMode {
    fn new(policy: DynamicBlockFp8Ue8m0Policy) -> Self {
        Self {
            activation_block: u64::from(policy.activation_block()),
            kv_block: u64::from(policy.kv_non_rope_block()),
            kv_span: policy.kv_span(),
            output_down_input: policy.quantizes_output_down_input(),
            bf16: policy.output_rounding() == OutputRounding::Bf16,
        }
    }

    /// How many leading values of a window row are quantized.
    pub(crate) const fn quantized_row_width(self, attention: LatentSinkAttentionPlan) -> u64 {
        match self.kv_span {
            KvQuantizationSpan::NonRotary => attention
                .head_dimension()
                .saturating_sub(attention.rotary_dimensions()),
            KvQuantizationSpan::WholeRow => attention.head_dimension(),
        }
    }

    /// What `mode` quantizes in place: the leading values of a rotated window
    /// row, and the rotated attention output if it feeds a quantized projection.
    pub(crate) fn fake_quantizations(
        mode: Option<Self>,
        attention: LatentSinkAttentionPlan,
    ) -> Result<[Option<KvFakeQuantizationGeometry>; 2], BackendError> {
        let mode = match mode {
            Some(mode) => mode,
            None => return Ok([None, None]),
        };
        let width = mode.quantized_row_width(attention);
        let row = match KvFakeQuantizationGeometry::new(width, mode.kv_block) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        if !mode.output_down_input {
            return Ok([Some(row), None]);
        }
        match KvFakeQuantizationGeometry::new(attention.query_width(), mode.activation_block) {
            Ok(output) => Ok([Some(row), Some(output)]),
            Err(error) => Err(error),
        }
    }

    pub(crate) fn from_plan(plan: &ModelPlan) -> Option<Self> {
        match plan.quantized_input_policy() {
            QuantizedInputPolicy::NoneF32 => None,
            QuantizedInputPolicy::DynamicBlockFp8Ue8m0(policy) => Some(Self::new(policy)),
        }
    }
}

/// Whether the runtime executes `policy` over every operation of `plan`.
///
/// The activation-scaled FP8 product ties the activation block to the edge of
/// the weight scale blocks, so every FP8 matrix must have that edge.
/// Operations whose QAT arithmetic is not defined (the dense single-token
/// attention and the plain residual add) are refused rather than executed
/// unquantized under a quantizing policy. Every quantized width must be a whole
/// number of blocks.
pub(crate) fn policy_is_executable(plan: &ModelPlan, policy: DynamicBlockFp8Ue8m0Policy) -> bool {
    let mode = QatMode::new(policy);
    let edges = [Fp8BlockEdge::Edge32, Fp8BlockEdge::Edge128];
    if !edges
        .iter()
        .any(|edge| edge.get() == policy.activation_block())
        || !scale_blocks_match(plan, policy.activation_block())
    {
        return false;
    }
    let whole = |width: u64, block: u64| width != 0 && width.is_multiple_of(block);
    for operation in plan.operations() {
        match operation.kind() {
            OperationKind::Residual { .. } => return false,
            OperationKind::Attention { .. } => match operation.attention() {
                Some(AttentionPlan::LatentSink(attention)) => {
                    if !shared_rows_are_quantizable(attention)
                        || !whole(attention.hidden_size(), mode.activation_block)
                        || !whole(attention.query_rank(), mode.activation_block)
                        || !whole(attention.latent_width(), mode.activation_block)
                        || !whole(mode.quantized_row_width(attention), mode.kv_block)
                        || (mode.output_down_input
                            && !whole(attention.query_width(), mode.activation_block))
                    {
                        return false;
                    }
                }
                _ => return false,
            },
            OperationKind::SparseExperts { .. } => match operation.expert_execution() {
                Some(experts) => {
                    if !whole(experts.hidden_size(), mode.activation_block)
                        || !whole(experts.intermediate_size(), mode.activation_block)
                    {
                        return false;
                    }
                }
                None => return false,
            },
            OperationKind::NgramEmbedding { .. } => match operation.engram() {
                Some(engram) if !whole(engram.embed_dim(), mode.activation_block) => {
                    return false;
                }
                _ => {}
            },
            _ => {}
        }
    }
    true
}

/// Whether every executed FP8 matrix is scaled in blocks of `edge`.
fn scale_blocks_match(plan: &ModelPlan, edge: u32) -> bool {
    plan.operations()
        .iter()
        .flat_map(Operation::required_weight_groups)
        .filter_map(|group| plan.weight_group(group))
        .flat_map(|group| group.tensors())
        .filter_map(|tensor| plan.tensor(tensor))
        .filter(|tensor| tensor.stored_dtype() == StoredDType::F8E4M3)
        .filter_map(|tensor| tensor.quantization())
        .all(|quantization| quantization.block_size() == [edge, edge])
}

impl<B: DeviceMemoryBackend> Runtime<B> {
    pub(crate) fn qat_mode(&self) -> Option<QatMode> {
        QatMode::from_plan(&self.plan)
    }

    pub(crate) fn rounds_to_bf16(&self) -> bool {
        self.qat_mode().is_some_and(|mode| mode.bf16)
    }
}

#[derive(Debug)]
pub(crate) enum NumericalFailure {
    Execute(BackendError),
    Synchronize(BackendError),
}

impl NumericalFailure {
    pub(crate) fn into_parts(self) -> (NumericalExecutionOperation, BackendError) {
        match self {
            Self::Execute(source) => (NumericalExecutionOperation::Execute, source),
            Self::Synchronize(source) => (NumericalExecutionOperation::Synchronize, source),
        }
    }
}

pub(crate) struct Timing<'a> {
    pub(crate) execution: &'a mut u128,
    pub(crate) synchronization: &'a mut u128,
    pub(crate) saturated: &'a mut bool,
    /// The plain variants skip their wait: the caller owns it (token window).
    pub(crate) defer: bool,
}

impl Timing<'_> {
    pub(crate) fn execute(&mut self, started: Instant) {
        crate::observability::add_time(
            self.execution,
            started.elapsed().as_nanos(),
            self.saturated,
        );
    }

    pub(crate) fn synchronize(&mut self, started: Instant) {
        crate::observability::add_time(
            self.synchronization,
            started.elapsed().as_nanos(),
            self.saturated,
        );
    }
}

pub(crate) fn round_bf16_in_place<B: Bf16RoundingExecutionBackend>(
    memory: &mut B,
    allocation: &mut B::Allocation,
    byte_offset: u64,
    elements: u64,
    timing: &mut Timing<'_>,
) -> Result<(), NumericalFailure> {
    let wait = !timing.defer;
    round_bf16(memory, allocation, byte_offset, elements, timing, wait)
}

pub(crate) fn round_bf16_unsynchronized<B: Bf16RoundingExecutionBackend>(
    memory: &mut B,
    allocation: &mut B::Allocation,
    byte_offset: u64,
    elements: u64,
    timing: &mut Timing<'_>,
) -> Result<(), NumericalFailure> {
    round_bf16(memory, allocation, byte_offset, elements, timing, false)
}

fn round_bf16<B: Bf16RoundingExecutionBackend>(
    memory: &mut B,
    allocation: &mut B::Allocation,
    byte_offset: u64,
    elements: u64,
    timing: &mut Timing<'_>,
    wait: bool,
) -> Result<(), NumericalFailure> {
    let geometry = match Bf16RoundingGeometry::new(elements) {
        Ok(value) => value,
        Err(source) => return Err(NumericalFailure::Execute(source)),
    };
    let span = match DeviceAllocationViewMut::new(allocation, byte_offset, geometry.bytes()) {
        Ok(value) => value,
        Err(source) => return Err(NumericalFailure::Execute(source)),
    };
    let started = Instant::now();
    let executed = memory.execute_bf16_rounding(span, geometry);
    timing.execute(started);
    match executed {
        Ok(()) => {}
        Err(source) => return Err(NumericalFailure::Execute(source)),
    }
    if !wait {
        return Ok(());
    }
    let started = Instant::now();
    let synchronized = memory.wait();
    timing.synchronize(started);
    match synchronized {
        Ok(()) => Ok(()),
        Err(source) => Err(NumericalFailure::Synchronize(source)),
    }
}

pub(crate) fn quantize_activation<B: ActivationQuantizationExecutionBackend>(
    memory: &mut B,
    input: DeviceAllocationView<'_, B::Allocation>,
    elements: u64,
    block: u64,
    output: &mut B::Allocation,
    timing: &mut Timing<'_>,
) -> Result<(), NumericalFailure> {
    let wait = !timing.defer;
    quantize(memory, input, elements, block, output, timing, wait)
}

pub(crate) fn quantize_activation_unsynchronized<B: ActivationQuantizationExecutionBackend>(
    memory: &mut B,
    input: DeviceAllocationView<'_, B::Allocation>,
    elements: u64,
    block: u64,
    output: &mut B::Allocation,
    timing: &mut Timing<'_>,
) -> Result<(), NumericalFailure> {
    quantize(memory, input, elements, block, output, timing, false)
}

fn quantize<B: ActivationQuantizationExecutionBackend>(
    memory: &mut B,
    input: DeviceAllocationView<'_, B::Allocation>,
    elements: u64,
    block: u64,
    output: &mut B::Allocation,
    timing: &mut Timing<'_>,
    wait: bool,
) -> Result<(), NumericalFailure> {
    let geometry = match ActivationQuantizationGeometry::new(elements, block) {
        Ok(value) => value,
        Err(source) => return Err(NumericalFailure::Execute(source)),
    };
    let span = match DeviceAllocationViewMut::new(output, 0, geometry.output_bytes()) {
        Ok(value) => value,
        Err(source) => return Err(NumericalFailure::Execute(source)),
    };
    let started = Instant::now();
    let executed = memory.execute_activation_quantization(input, geometry, span);
    timing.execute(started);
    match executed {
        Ok(()) => {}
        Err(source) => return Err(NumericalFailure::Execute(source)),
    }
    if !wait {
        return Ok(());
    }
    let started = Instant::now();
    let synchronized = memory.wait();
    timing.synchronize(started);
    match synchronized {
        Ok(()) => Ok(()),
        Err(source) => Err(NumericalFailure::Synchronize(source)),
    }
}
