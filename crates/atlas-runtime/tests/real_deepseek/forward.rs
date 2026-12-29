#![allow(
    clippy::question_mark,
    reason = "Atlas requires explicit match-based Result propagation at subsystem boundaries"
)]

use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::fmt;
use std::path::PathBuf;
use std::time::Instant;

use atlas_backend::{
    BackendError, BlockScaledFp8LinearBackend, BoundedF32ReadbackBackend, DeviceId,
    DeviceMemoryBackend, EmbeddingExecutionBackend, HyperConnectionExecutionBackend,
    LinearExecutionBackend, MultiplyExecutionBackend, PackedF4ExecutionBackend,
    ResidualExecutionBackend, RmsNormalizationExecutionBackend, RotaryExecutionBackend,
    RouterScoreReadbackBackend, ScaleExecutionBackend, SiluExecutionBackend,
    SingleTokenAttentionExecutionBackend, SinkAttentionExecutionBackend,
    TailRotaryExecutionBackend, UnweightedRmsNormalizationExecutionBackend,
};
use atlas_backend_cpu::ReferenceDeviceMemory;
use atlas_checkpoint::{CheckpointError, CheckpointIndex, CheckpointSource};
use atlas_core::{
    AttentionPlan, DynamicBlockFp8Ue8m0Policy, ExecutionContext, ExecutionTraceId, ModelPlan,
    NormalizationPlan, Operation, OperationKind, OutputRounding, QuantizedInputPolicy, RoutingPlan,
    TensorRole, TensorSpec, TokenId, TokenPosition, WeightGroupId, WeightGroupKind,
};
use atlas_models::{
    ModelAdapter,
    deepseek_v4::{DeepSeekV4FlashAdapter, DeepSeekV4FlashConfig},
};
use atlas_runtime::{
    ActivationStoreCapacity, DeviceStoreCapacity, HostStoreCapacity, Runtime,
    RuntimeDeviceCapacity, RuntimeError, TokenSummary,
};

mod consistency;
mod generation;
mod stepped;
mod stepped_slots;
#[cfg(feature = "rocm")]
mod warm_profile;

use consistency::{
    assert_cold_accounting, assert_stepped, expected_bytes, routed_bytes, selected_layers,
    stage_asserted,
};
use stepped::run_stepped;

#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) enum ContractGap {
    UnsupportedNumericsPolicy,
    WeightGroupMemberMismatch {
        operation: usize,
        kind: OperationKind,
        expected: usize,
        actual: usize,
    },
    UnsupportedAttention {
        operation: usize,
        layer: u32,
    },
    UnsupportedRouting {
        operation: usize,
        layer: u32,
    },
    UnsupportedNormalization {
        operation: usize,
    },
    UnsupportedOperation {
        operation: usize,
    },
    MissingExpertPlan {
        operation: usize,
        layer: u32,
    },
    UnexecutedSharedExpert {
        operation: usize,
        layer: u32,
    },
    UnconsumedFeedForwardAuxiliary {
        operation: usize,
        layer: u32,
    },
    UnboundCheckpointTensors {
        family: String,
        count: usize,
    },
}

impl ContractGap {
    const fn label(&self) -> &'static str {
        match self {
            Self::UnsupportedNumericsPolicy => "UnsupportedNumericsPolicy",
            Self::WeightGroupMemberMismatch { .. } => "WeightGroupMemberMismatch",
            Self::UnsupportedAttention { .. } => "UnsupportedAttention",
            Self::UnsupportedRouting { .. } => "UnsupportedRouting",
            Self::UnsupportedNormalization { .. } => "UnsupportedNormalization",
            Self::UnsupportedOperation { .. } => "UnsupportedOperation",
            Self::MissingExpertPlan { .. } => "MissingExpertPlan",
            Self::UnexecutedSharedExpert { .. } => "UnexecutedSharedExpert",
            Self::UnconsumedFeedForwardAuxiliary { .. } => "UnconsumedFeedForwardAuxiliary",
            Self::UnboundCheckpointTensors { .. } => "UnboundCheckpointTensors",
        }
    }
}

impl fmt::Display for ContractGap {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnsupportedNumericsPolicy => write!(
                formatter,
                "plan declares a quantized-input numerics policy the runtime cannot execute"
            ),
            Self::WeightGroupMemberMismatch {
                operation,
                kind,
                expected,
                actual,
            } => write!(
                formatter,
                "operation {operation} ({kind:?}) consumes exactly {expected} Weight-role tensor but its required group has {actual} tensors or a non-Weight role"
            ),
            Self::UnsupportedAttention { operation, layer } => write!(
                formatter,
                "operation {operation} (Attention layer {layer}) has no executable attention contract"
            ),
            Self::UnsupportedRouting { operation, layer } => write!(
                formatter,
                "operation {operation} (Routing layer {layer}) has no executable routing contract"
            ),
            Self::UnsupportedNormalization { operation } => write!(
                formatter,
                "operation {operation} (FinalNormalization) has no executable normalization contract"
            ),
            Self::UnsupportedOperation { operation } => write!(
                formatter,
                "operation {operation} is not executable by this harness"
            ),
            Self::MissingExpertPlan { operation, layer } => write!(
                formatter,
                "operation {operation} (SparseExperts layer {layer}) has no expert execution plan"
            ),
            Self::UnexecutedSharedExpert { operation, layer } => write!(
                formatter,
                "operation {operation} (SparseExperts layer {layer}) requires a shared expert the runtime does not execute"
            ),
            Self::UnconsumedFeedForwardAuxiliary { operation, layer } => write!(
                formatter,
                "operation {operation} (SparseExperts layer {layer}) requires a feed-forward auxiliary group the runtime does not consume"
            ),
            Self::UnboundCheckpointTensors { family, count } => write!(
                formatter,
                "{count} checkpoint tensors of family {family} are bound by no plan tensor or exclusion"
            ),
        }
    }
}

#[derive(Debug)]
struct ContractReport {
    gaps: Vec<ContractGap>,
}

const SUMMARY_ENTRIES_PER_KIND: usize = 10;

impl ContractReport {
    fn first(&self) -> Option<&ContractGap> {
        self.gaps.first()
    }

    fn summary(&self) -> String {
        let mut by_label: BTreeMap<&'static str, Vec<&ContractGap>> = BTreeMap::new();
        for gap in &self.gaps {
            by_label.entry(gap.label()).or_default().push(gap);
        }
        let mut text = format!("contract gaps: {} total\n", self.gaps.len());
        for (label, gaps) in &by_label {
            text.push_str(&format!("  {label}: {}\n", gaps.len()));
            let limit = if matches!(
                gaps.first(),
                Some(ContractGap::UnboundCheckpointTensors { .. })
            ) {
                gaps.len()
            } else {
                SUMMARY_ENTRIES_PER_KIND
            };
            for gap in gaps.iter().take(limit) {
                text.push_str(&format!("    - {gap}\n"));
            }
            if gaps.len() > limit {
                text.push_str(&format!("    ... {} more\n", gaps.len() - limit));
            }
        }
        text
    }
}

fn tensor_family(name: &str) -> String {
    let mut family = String::with_capacity(name.len());
    for (index, segment) in name.split('.').enumerate() {
        if index > 0 {
            family.push('.');
        }
        if !segment.is_empty() && segment.bytes().all(|byte| byte.is_ascii_digit()) {
            family.push('N');
        } else {
            family.push_str(segment);
        }
    }
    family
}

fn audit_plan_policy(plan: &ModelPlan, gaps: &mut Vec<ContractGap>) {
    match plan.quantized_input_policy() {
        QuantizedInputPolicy::NoneF32 => {}
        QuantizedInputPolicy::DynamicBlockFp8Ue8m0(policy) => {
            // Mirrors `Runtime::new`: the activation block is tied to the 128-wide FP8
            // weight scale block, and the quantizing policy is defined for the latent-sink
            // attention and the stream operations, not for dense attention or the plain residual.
            let undefined_operation = plan.operations().iter().any(|entry| match entry.kind() {
                OperationKind::Residual { .. } => true,
                OperationKind::Attention { .. } => !matches!(
                    entry.attention(),
                    Some(atlas_core::AttentionPlan::LatentSink(_))
                ),
                _ => false,
            });
            if policy.activation_block() != 128 || undefined_operation {
                gaps.push(ContractGap::UnsupportedNumericsPolicy);
            }
        }
    }
}

fn audit_single_weight_group(
    plan: &ModelPlan,
    operation: usize,
    entry: &Operation,
    gaps: &mut Vec<ContractGap>,
) {
    for group in entry.required_weight_groups() {
        let group = match plan.weight_group(group) {
            Some(value) => value,
            None => continue,
        };
        let roles: Vec<TensorRole> = group.members().map(|member| member.role()).collect();
        if roles != [TensorRole::Weight] {
            gaps.push(ContractGap::WeightGroupMemberMismatch {
                operation,
                kind: entry.kind().clone(),
                expected: 1,
                actual: roles.len(),
            });
        }
    }
}

fn audit_operations(plan: &ModelPlan, gaps: &mut Vec<ContractGap>) {
    for (operation, entry) in plan.operations().iter().enumerate() {
        match *entry.kind() {
            OperationKind::Attention { layer } => {
                if !matches!(
                    entry.attention(),
                    Some(AttentionPlan::DensePrefix(_) | AttentionPlan::LatentSink(_))
                ) {
                    gaps.push(ContractGap::UnsupportedAttention { operation, layer });
                }
            }
            OperationKind::Routing { layer } => {
                if !matches!(
                    entry.routing(),
                    Some(RoutingPlan::Dense(_) | RoutingPlan::Scored(_) | RoutingPlan::Hashed(_))
                ) {
                    gaps.push(ContractGap::UnsupportedRouting { operation, layer });
                }
            }
            OperationKind::SparseExperts { layer } => {
                if entry.expert_execution().is_none() {
                    gaps.push(ContractGap::MissingExpertPlan { operation, layer });
                }
                let executed_shared_expert = entry
                    .expert_execution()
                    .and_then(|expert| expert.shared_group());
                let requires_unexecuted_shared_expert =
                    entry.required_weight_groups().any(|group| {
                        matches!(
                            plan.weight_group(group).map(|value| value.kind()),
                            Some(WeightGroupKind::SharedExpert { .. })
                        ) && executed_shared_expert != Some(group)
                    });
                if requires_unexecuted_shared_expert {
                    gaps.push(ContractGap::UnexecutedSharedExpert { operation, layer });
                }
                let requires_feed_forward_auxiliary = entry.required_weight_groups().any(|group| {
                    matches!(
                        plan.weight_group(group).map(|value| value.kind()),
                        Some(WeightGroupKind::FeedForwardAuxiliary { .. })
                    )
                });
                if requires_feed_forward_auxiliary {
                    gaps.push(ContractGap::UnconsumedFeedForwardAuxiliary { operation, layer });
                }
            }
            OperationKind::FinalNormalization => {
                if !matches!(entry.normalization(), Some(NormalizationPlan::Rms(_))) {
                    gaps.push(ContractGap::UnsupportedNormalization { operation });
                }
            }
            OperationKind::TokenMix { .. }
            | OperationKind::NgramEmbedding { .. }
            | OperationKind::DraftInput => {
                gaps.push(ContractGap::UnsupportedOperation { operation });
            }
            OperationKind::Embedding | OperationKind::LanguageModelHead => {
                audit_single_weight_group(plan, operation, entry, gaps);
            }
            OperationKind::Residual { .. }
            | OperationKind::StreamMix { .. }
            | OperationKind::StreamCombine { .. }
            | OperationKind::StreamCollapse => {}
        }
    }
}

fn audit_unbound_tensors(
    plan: &ModelPlan,
    checkpoint: &CheckpointIndex,
    gaps: &mut Vec<ContractGap>,
) {
    let bound: HashSet<&str> = plan.tensors().map(|tensor| tensor.name()).collect();
    let mut families: BTreeMap<String, usize> = BTreeMap::new();
    for tensor in checkpoint.tensors() {
        let name = tensor.name();
        if bound.contains(name) {
            continue;
        }
        let excluded = plan
            .exclusions()
            .iter()
            .any(|exclusion| name.starts_with(exclusion.namespace_prefix()));
        if excluded {
            continue;
        }
        *families.entry(tensor_family(name)).or_insert(0) += 1;
    }
    for (family, count) in families {
        gaps.push(ContractGap::UnboundCheckpointTensors { family, count });
    }
}

fn audit_contracts(plan: &ModelPlan, checkpoint: &CheckpointIndex) -> ContractReport {
    let mut gaps = Vec::new();
    audit_plan_policy(plan, &mut gaps);
    audit_operations(plan, &mut gaps);
    audit_unbound_tensors(plan, checkpoint, &mut gaps);
    ContractReport { gaps }
}

#[derive(Debug)]
pub(crate) enum HarnessError {
    CheckpointUnavailable { reason: &'static str },
    ConfigUnreadable { kind: std::io::ErrorKind },
    ConfigInvalid { source: serde_json::Error },
    IndexUnavailable { reason: &'static str },
    PlanRejected { source: atlas_models::ModelError },
    ContractGap(ContractGap),
    DeviceUnavailable { source: BackendError },
    RuntimeSetup { reason: &'static str },
    Forward { reason: &'static str },
    PlanGeometry { reason: &'static str },
    CapacityOverflow,
    SystemMemoryUnreadable { reason: &'static str },
    InsufficientSystemMemory { required: u64, available: u64 },
    InsufficientDeviceMemory { required: u64, total: u64 },
    Oracle { source: oracle::error::OracleError },
    OracleDisagreesWithPlan { reason: &'static str },
}

impl fmt::Display for HarnessError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::CheckpointUnavailable { reason } => {
                write!(formatter, "checkpoint unavailable: {reason}")
            }
            Self::ConfigUnreadable { kind } => {
                write!(formatter, "config.json unreadable: {kind:?}")
            }
            Self::ConfigInvalid { source } => write!(formatter, "config.json invalid: {source}"),
            Self::IndexUnavailable { reason } => {
                write!(formatter, "checkpoint index unavailable: {reason}")
            }
            Self::PlanRejected { source } => write!(formatter, "model plan rejected: {source}"),
            Self::ContractGap(gap) => {
                write!(
                    formatter,
                    "real-model contract gap [{}]: {gap}",
                    gap.label()
                )
            }
            Self::DeviceUnavailable { source } => {
                write!(formatter, "device unavailable: {source}")
            }
            Self::RuntimeSetup { reason } => write!(formatter, "runtime setup failed: {reason}"),
            Self::Forward { reason } => write!(formatter, "forward pass failed: {reason}"),
            Self::PlanGeometry { reason } => {
                write!(formatter, "capacity derivation failed: {reason}")
            }
            Self::CapacityOverflow => {
                write!(formatter, "capacity derivation overflowed 64-bit bytes")
            }
            Self::SystemMemoryUnreadable { reason } => {
                write!(formatter, "system memory unreadable: {reason}")
            }
            Self::InsufficientSystemMemory {
                required,
                available,
            } => write!(
                formatter,
                "system memory insufficient: {required} bytes required, {available} available"
            ),
            Self::InsufficientDeviceMemory { required, total } => write!(
                formatter,
                "device memory insufficient: {required} bytes required, {total} total"
            ),
            Self::Oracle { source } => write!(formatter, "oracle failed: {source}"),
            Self::OracleDisagreesWithPlan { reason } => {
                write!(formatter, "oracle disagrees with the plan: {reason}")
            }
        }
    }
}

const HOST_CAPACITY_REASON: &str = "host weight store capacity exhausted";
const DEVICE_CAPACITY_REASON: &str = "device weight store capacity exhausted";
const ACTIVATION_CAPACITY_REASON: &str = "activation capacity exhausted";

fn index_failure_reason(error: &CheckpointError) -> &'static str {
    match error {
        CheckpointError::Io { .. } => "checkpoint read failed",
        CheckpointError::MalformedJson { .. } => "malformed JSON metadata",
        CheckpointError::MissingWeightMap { .. } => "manifest has no weight_map",
        CheckpointError::ShardPathEscape { .. } => "manifest shard path escapes root",
        _ => "checkpoint index rejected the checkpoint",
    }
}

pub(crate) fn runtime_failure_reason(error: &RuntimeError) -> &'static str {
    match error {
        RuntimeError::Checkpoint { .. } => "checkpoint payload staging failed",
        RuntimeError::InsufficientHostCapacity { .. } => HOST_CAPACITY_REASON,
        RuntimeError::InsufficientDeviceCapacity { .. } => DEVICE_CAPACITY_REASON,
        RuntimeError::InsufficientActivationCapacity { .. } => ACTIVATION_CAPACITY_REASON,
        _ => "runtime reported an error (details withheld; may embed paths)",
    }
}

const F32_BYTES: u64 = 4;
/// Headroom rule: `required + required / 50 + 1 MiB` (2 percent plus a fixed
/// MiB). The stores account exactly, so the headroom is slack and never
/// replaces the derivation; the exactness test runs with no headroom.
const HEADROOM_DIVISOR: u64 = 50;
const HEADROOM_FIXED_BYTES: u64 = 1 << 20;

pub(crate) fn checked_add(left: u64, right: u64) -> Result<u64, HarnessError> {
    match left.checked_add(right) {
        Some(value) => Ok(value),
        None => Err(HarnessError::CapacityOverflow),
    }
}

fn checked_mul(left: u64, right: u64) -> Result<u64, HarnessError> {
    match left.checked_mul(right) {
        Some(value) => Ok(value),
        None => Err(HarnessError::CapacityOverflow),
    }
}

fn checked_sum(terms: &[u64]) -> Result<u64, HarnessError> {
    let mut total = 0_u64;
    for term in terms {
        total = match checked_add(total, *term) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
    }
    Ok(total)
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct Capacities {
    pub(crate) host_bytes: u64,
    pub(crate) device_weight_bytes: u64,
    pub(crate) activation_bytes: u64,
}

/// * Host and device weight bytes (identical): the sum over every required
///   (non-routed) weight group of its stored bytes, plus, per `SparseExperts`
///   operation, the `max_active` largest candidate groups. The stores keep every
///   staged group (no eviction) and account exactly the plan's
///   stored bytes: `build_expected_groups` sums `ceil(elements * bits / 8)` per
///   tensor, the device store reserves that same group total, and the runtime
///   allocates one device buffer per tensor of exactly its stored length. The
///   store applies no alignment or padding; whatever the driver pads per
///   allocation is outside the accounting (the device-total check has the
///   headroom for it).
/// * Activation bytes: the largest live activation set of any operation (see
///   `activation_requirement`). The activation store accounts exact bytes.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct CapacityRequirement {
    non_routed_weight_bytes: u64,
    pub(crate) routed_selection_bytes: u64,
    uniform_candidates: bool,
    activation_bytes: u64,
    peak_activation_operation: usize,
}

impl CapacityRequirement {
    pub(crate) fn weight_bytes(self) -> Result<u64, HarnessError> {
        checked_add(self.non_routed_weight_bytes, self.routed_selection_bytes)
    }

    fn exact(self) -> Result<Capacities, HarnessError> {
        let weights = match self.weight_bytes() {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        Ok(Capacities {
            host_bytes: weights,
            device_weight_bytes: weights,
            activation_bytes: self.activation_bytes,
        })
    }

    pub(crate) fn with_headroom(self) -> Result<Capacities, HarnessError> {
        let exact = match self.exact() {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        let add_headroom = |required: u64| -> Result<u64, HarnessError> {
            checked_sum(&[required, required / HEADROOM_DIVISOR, HEADROOM_FIXED_BYTES])
        };
        Ok(Capacities {
            host_bytes: match add_headroom(exact.host_bytes) {
                Ok(value) => value,
                Err(error) => return Err(error),
            },
            device_weight_bytes: match add_headroom(exact.device_weight_bytes) {
                Ok(value) => value,
                Err(error) => return Err(error),
            },
            activation_bytes: match add_headroom(exact.activation_bytes) {
                Ok(value) => value,
                Err(error) => return Err(error),
            },
        })
    }
}

fn tensor_stored_bytes(spec: &TensorSpec) -> Result<u64, HarnessError> {
    let mut elements = 1_u64;
    for dimension in spec.shape() {
        elements = match checked_mul(elements, *dimension) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
    }
    let bits = match checked_mul(elements, u64::from(spec.stored_dtype().bits_per_element())) {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    checked_add(bits / 8, u64::from(bits % 8 != 0))
}

fn group_stored_bytes(plan: &ModelPlan, id: WeightGroupId) -> Result<u64, HarnessError> {
    let group = match plan.weight_group(id) {
        Some(value) => value,
        None => {
            return Err(HarnessError::PlanGeometry {
                reason: "an operation references a weight group the plan lacks",
            });
        }
    };
    let mut total = 0_u64;
    for member in group.members() {
        let spec = match plan.tensor(member.tensor()) {
            Some(value) => value,
            None => {
                return Err(HarnessError::PlanGeometry {
                    reason: "a weight group member references a tensor the plan lacks",
                });
            }
        };
        let bytes = match tensor_stored_bytes(spec) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        total = match checked_add(total, bytes) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
    }
    Ok(total)
}

fn routed_selection_bytes(
    mut sizes: Vec<u64>,
    max_active: usize,
) -> Result<(u64, bool), HarnessError> {
    sizes.sort_unstable_by(|left, right| right.cmp(left));
    let uniform = sizes.windows(2).all(|pair| pair[0] == pair[1]);
    let mut total = 0_u64;
    for size in sizes.iter().take(max_active) {
        total = match checked_add(total, *size) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
    }
    Ok((total, uniform))
}

fn weight_matrix_shape(plan: &ModelPlan, entry: &Operation) -> Result<(u64, u64), HarnessError> {
    let group = match entry
        .required_weight_groups()
        .next()
        .and_then(|id| plan.weight_group(id))
    {
        Some(value) => value,
        None => {
            return Err(HarnessError::PlanGeometry {
                reason: "operation has no weight group",
            });
        }
    };
    for member in group.members() {
        if member.role() != TensorRole::Weight {
            continue;
        }
        if let Some(spec) = plan.tensor(member.tensor())
            && let [rows, columns] = spec.shape()
        {
            return Ok((*rows, *columns));
        }
    }
    Err(HarnessError::PlanGeometry {
        reason: "operation has no two-dimensional weight tensor",
    })
}

fn quantization_block(plan: &ModelPlan) -> Option<u64> {
    match plan.quantized_input_policy() {
        QuantizedInputPolicy::NoneF32 => None,
        QuantizedInputPolicy::DynamicBlockFp8Ue8m0(policy) => {
            Some(u64::from(policy.activation_block()))
        }
    }
}

/// The largest live activation bytes over the forward, and the operation that
/// reaches it. Every activation is F32 and accounted by its exact bytes; a
/// reservation is admitted when `resident + bytes <= capacity`, so the peak is
/// the maximum over reservations of (live set + the new activation). Live sets
/// follow the coordinator's slot model (`forward.rs`): streams `S*D`,
/// coefficients `C`, mixed row `D`, retired at last use.
///
/// * `Embedding`: `S*D`.
/// * `StreamMix`: streams, coefficients, the temporary `y` and the staged mixed
///   row: `S*D + C + 2D`.
/// * `Attention` (latent sink, live set on top of streams, coefficients and the
///   mixed row): the eleven-slot sequence of `latent_attention_execution.rs`,
///   `max(R, 2R, R+Q, 2Q, 2Q, Q+K, Q+2K, Q+2K, 2Q+K, 2Q, Q+L, L+D)`.
/// * `Routing`: the base plus the router row, `E` (released before the experts).
/// * `SparseExperts`: the base plus `max(h + 3n, 2h + n, 3h)` for hidden `h`
///   and expert intermediate `n` (accumulator live; see the arm below).
/// * `StreamCombine`: streams, coefficients, sublayer output and new streams:
///   `2*S*D + C + D`.
/// * `StreamCollapse`: `S*D + D`. `FinalNormalization`: `2D`.
/// * `LanguageModelHead`: the input row plus the logits, `D + vocabulary`.
fn activation_requirement(plan: &ModelPlan) -> Result<(u64, usize), HarnessError> {
    let mut geometry = None;
    for entry in plan.operations() {
        if let Some(connection) = entry.hyper_connection() {
            geometry = Some((
                u64::from(connection.streams()),
                connection.hidden(),
                connection.coefficient_features(),
            ));
            break;
        }
    }
    let (streams, hidden, coefficients) = match geometry {
        Some(value) => value,
        None => {
            return Err(HarnessError::PlanGeometry {
                reason: "plan has no hyper-connection operation",
            });
        }
    };
    let stream_floats = match checked_mul(streams, hidden) {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    let base = match checked_sum(&[stream_floats, coefficients, hidden]) {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    let mut peak_floats = 0_u64;
    let mut peak_operation = 0_usize;
    for (index, entry) in plan.operations().iter().enumerate() {
        let floats = match *entry.kind() {
            OperationKind::Embedding => stream_floats,
            OperationKind::StreamMix { .. } => {
                match checked_sum(&[stream_floats, coefficients, hidden, hidden]) {
                    Ok(value) => value,
                    Err(error) => return Err(error),
                }
            }
            OperationKind::Attention { .. } => match entry.attention() {
                Some(AttentionPlan::LatentSink(latent)) => {
                    if latent.hidden_size() != hidden {
                        return Err(HarnessError::PlanGeometry {
                            reason: "attention hidden size differs from the stream hidden size",
                        });
                    }
                    let rank = latent.query_rank();
                    let query = latent.query_width();
                    let key = latent.head_dimension();
                    let latent_width = latent.latent_width();
                    let steps = [
                        rank,
                        2 * rank,
                        rank + query,
                        2 * query,
                        2 * query,
                        query + key,
                        query + 2 * key,
                        query + 2 * key,
                        2 * query + key,
                        2 * query,
                        query + latent_width,
                        latent_width + hidden,
                    ];
                    let mut widest = steps.iter().copied().max().unwrap_or(0);
                    // Under the quantizing policy a projection input is published as a
                    // quantized row `n + n / block` (values, then scales) next to its source.
                    if let Some(block) = quantization_block(plan) {
                        let quantized = |n: u64| n + n / block;
                        let steps = [
                            quantized(hidden) + rank,
                            rank + quantized(rank) + query,
                            query + quantized(hidden) + key,
                            latent_width + quantized(latent_width) + hidden,
                        ];
                        widest = widest.max(steps.iter().copied().max().unwrap_or(0));
                    }
                    match checked_add(base, widest) {
                        Ok(value) => value,
                        Err(error) => return Err(error),
                    }
                }
                _ => {
                    return Err(HarnessError::PlanGeometry {
                        reason: "attention plan has no activation model",
                    });
                }
            },
            OperationKind::Routing { .. } => {
                let experts = match plan
                    .operations()
                    .get(index + 1)
                    .and_then(|next| next.routed_weight_groups())
                {
                    Some(routed) => routed.candidates().len() as u64,
                    None => {
                        return Err(HarnessError::PlanGeometry {
                            reason: "routing operation is not followed by routed experts",
                        });
                    }
                };
                match checked_add(base, experts) {
                    Ok(value) => value,
                    Err(error) => return Err(error),
                }
            }
            OperationKind::SparseExperts { .. } => {
                let intermediate = match entry.expert_execution() {
                    Some(expert) => expert.intermediate_size(),
                    None => {
                        return Err(HarnessError::PlanGeometry {
                            reason: "sparse experts operation has no expert plan",
                        });
                    }
                };
                // With `h` hidden, `n` intermediate and the accumulator `h` live:
                // gate, up, silu and product `3n` (`h + 3n`); the shared down
                // projection `n + h` (`2h + n`); one accumulator addition
                // `acc + contribution + sum` (`3h`).
                let mut widest = [
                    3 * intermediate + hidden,
                    intermediate + 2 * hidden,
                    3 * hidden,
                ]
                .into_iter()
                .max()
                .unwrap_or(0);
                // Quantizing policy: the quantized input row of the gate and up projections
                // (`h + h / block`) beside gate, up and the accumulator, and the quantized
                // weighted product (`n + n / block`) beside it, the down output and the
                // accumulator.
                if let Some(block) = quantization_block(plan) {
                    let quantized = |n: u64| n + n / block;
                    widest = widest
                        .max(quantized(hidden) + 2 * intermediate + hidden)
                        .max(intermediate + quantized(intermediate) + 2 * hidden);
                }
                match checked_add(base, widest) {
                    Ok(value) => value,
                    Err(error) => return Err(error),
                }
            }
            OperationKind::StreamCombine { .. } => {
                match checked_sum(&[stream_floats, stream_floats, coefficients, hidden]) {
                    Ok(value) => value,
                    Err(error) => return Err(error),
                }
            }
            OperationKind::StreamCollapse => match checked_add(stream_floats, hidden) {
                Ok(value) => value,
                Err(error) => return Err(error),
            },
            OperationKind::TokenMix { .. }
            | OperationKind::NgramEmbedding { .. }
            | OperationKind::DraftInput => {
                return Err(HarnessError::PlanGeometry {
                    reason: "token-mix and n-gram operations are not executable",
                });
            }
            OperationKind::FinalNormalization => 2 * hidden,
            OperationKind::LanguageModelHead => {
                let (vocabulary, columns) = match weight_matrix_shape(plan, entry) {
                    Ok(value) => value,
                    Err(error) => return Err(error),
                };
                if columns != hidden {
                    return Err(HarnessError::PlanGeometry {
                        reason: "language model head width differs from the stream hidden size",
                    });
                }
                match checked_add(hidden, vocabulary) {
                    Ok(value) => value,
                    Err(error) => return Err(error),
                }
            }
            OperationKind::Residual { .. } => {
                return Err(HarnessError::PlanGeometry {
                    reason: "residual operations have no activation model",
                });
            }
        };
        if floats > peak_floats {
            peak_floats = floats;
            peak_operation = index;
        }
    }
    match checked_mul(peak_floats, F32_BYTES) {
        Ok(bytes) => Ok((bytes, peak_operation)),
        Err(error) => Err(error),
    }
}

pub(crate) fn capacity_requirement(plan: &ModelPlan) -> Result<CapacityRequirement, HarnessError> {
    let mut required_groups = BTreeSet::new();
    let mut routed_total = 0_u64;
    let mut uniform_candidates = true;
    for entry in plan.operations() {
        for group in entry.required_weight_groups() {
            required_groups.insert(group);
        }
        if let Some(routed) = entry.routed_weight_groups() {
            let mut sizes = Vec::with_capacity(routed.candidates().len());
            for candidate in routed.candidates() {
                match group_stored_bytes(plan, candidate) {
                    Ok(value) => sizes.push(value),
                    Err(error) => return Err(error),
                }
            }
            let (selected, uniform) = match routed_selection_bytes(sizes, routed.max_active()) {
                Ok(value) => value,
                Err(error) => return Err(error),
            };
            uniform_candidates &= uniform;
            routed_total = match checked_add(routed_total, selected) {
                Ok(value) => value,
                Err(error) => return Err(error),
            };
        }
    }
    let mut non_routed = 0_u64;
    for group in required_groups {
        let bytes = match group_stored_bytes(plan, group) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        non_routed = match checked_add(non_routed, bytes) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
    }
    let (activation_bytes, peak_activation_operation) = match activation_requirement(plan) {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    Ok(CapacityRequirement {
        non_routed_weight_bytes: non_routed,
        routed_selection_bytes: routed_total,
        uniform_candidates,
        activation_bytes,
        peak_activation_operation,
    })
}

fn parse_mem_available(text: &str) -> Option<u64> {
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("MemAvailable:") {
            let mut fields = rest.split_whitespace();
            let kibibytes: u64 = fields.next()?.parse().ok()?;
            return match fields.next() {
                Some("kB") => kibibytes.checked_mul(1024),
                _ => None,
            };
        }
    }
    None
}

pub(crate) fn available_system_bytes() -> Result<u64, HarnessError> {
    let text = match std::fs::read_to_string("/proc/meminfo") {
        Ok(value) => value,
        Err(_) => {
            return Err(HarnessError::SystemMemoryUnreadable {
                reason: "meminfo could not be read",
            });
        }
    };
    match parse_mem_available(&text) {
        Some(value) => Ok(value),
        None => Err(HarnessError::SystemMemoryUnreadable {
            reason: "meminfo has no MemAvailable in kB",
        }),
    }
}

pub(crate) fn check_physical_limits(
    capacities: Capacities,
    device_total: u64,
    system_bytes: u64,
    system_available: u64,
) -> Result<(), HarnessError> {
    let device_required =
        match checked_add(capacities.device_weight_bytes, capacities.activation_bytes) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
    if device_required > device_total {
        return Err(HarnessError::InsufficientDeviceMemory {
            required: device_required,
            total: device_total,
        });
    }
    if system_bytes > system_available {
        return Err(HarnessError::InsufficientSystemMemory {
            required: system_bytes,
            available: system_available,
        });
    }
    Ok(())
}

pub(crate) fn print_capacities(
    requirement: &CapacityRequirement,
    capacities: &Capacities,
    plan: &ModelPlan,
) -> Result<(), HarnessError> {
    let weights = match requirement.weight_bytes() {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    println!(
        "capacity: operations={} non_routed_weight_bytes={} routed_selection_bytes={} uniform_candidates={}",
        plan.operations().len(),
        requirement.non_routed_weight_bytes,
        requirement.routed_selection_bytes,
        requirement.uniform_candidates
    );
    println!(
        "capacity: required host_bytes={weights} device_weight_bytes={weights} activation_bytes={} (peak operation {})",
        requirement.activation_bytes, requirement.peak_activation_operation
    );
    println!(
        "capacity: set host_bytes={} device_weight_bytes={} activation_bytes={} (headroom = required + required/{HEADROOM_DIVISOR} + {HEADROOM_FIXED_BYTES})",
        capacities.host_bytes, capacities.device_weight_bytes, capacities.activation_bytes
    );
    Ok(())
}

pub(crate) const INPUT_TOKEN: u64 = 0;
pub(crate) const TRACE_ID: u64 = 6001;
const LOGIT_BYTES_PER_ELEMENT: usize = 4;

fn checkpoint_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../models/DeepSeek-V4-Flash")
}

fn load_plan() -> Result<(CheckpointIndex, ModelPlan), HarnessError> {
    let root = checkpoint_root();
    if !root.is_dir() {
        return Err(HarnessError::CheckpointUnavailable {
            reason: "checkpoint root is not a directory",
        });
    }
    let config_bytes = match std::fs::read(root.join("config.json")) {
        Ok(bytes) => bytes,
        Err(error) => return Err(HarnessError::ConfigUnreadable { kind: error.kind() }),
    };
    let config: DeepSeekV4FlashConfig = match serde_json::from_slice(&config_bytes) {
        Ok(value) => value,
        Err(source) => return Err(HarnessError::ConfigInvalid { source }),
    };
    let checkpoint = match CheckpointIndex::open(CheckpointSource::Manifest(
        root.join("model.safetensors.index.json"),
    )) {
        Ok(value) => value,
        Err(error) => {
            return Err(HarnessError::IndexUnavailable {
                reason: index_failure_reason(&error),
            });
        }
    };
    let plan = match DeepSeekV4FlashAdapter.build_plan(&config, &checkpoint) {
        Ok(value) => value,
        Err(source) => return Err(HarnessError::PlanRejected { source }),
    };
    Ok((checkpoint, plan))
}

fn qat_policy() -> QuantizedInputPolicy {
    match DynamicBlockFp8Ue8m0Policy::new(128, 64, OutputRounding::Bf16) {
        Ok(policy) => QuantizedInputPolicy::DynamicBlockFp8Ue8m0(policy),
        Err(error) => panic!("the upstream QAT policy is valid: {error:?}"),
    }
}

pub(crate) fn load_audited_plan(qat: bool) -> Result<(CheckpointIndex, ModelPlan), HarnessError> {
    let (checkpoint, mut plan) = match load_plan() {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    if qat {
        plan = plan.with_quantized_input_policy(qat_policy());
    }
    let report = audit_contracts(&plan, &checkpoint);
    println!("{}", report.summary());
    if let Some(gap) = report.first() {
        return Err(HarnessError::ContractGap(gap.clone()));
    }
    Ok((checkpoint, plan))
}

pub(crate) trait Readable: DeviceMemoryBackend {
    fn read(&self, a: &Self::Allocation, offset: u64, length: u64)
    -> Result<Vec<u8>, BackendError>;
}

impl Readable for ReferenceDeviceMemory {
    fn read(
        &self,
        a: &Self::Allocation,
        offset: u64,
        length: u64,
    ) -> Result<Vec<u8>, BackendError> {
        self.read_allocation_bytes(a, offset, length)
    }
}

pub(crate) trait ForwardBackend:
    Readable
    + EmbeddingExecutionBackend
    + LinearExecutionBackend
    + RmsNormalizationExecutionBackend
    + RotaryExecutionBackend
    + SingleTokenAttentionExecutionBackend
    + atlas_backend::PrefixAttentionExecutionBackend
    + ResidualExecutionBackend
    + RouterScoreReadbackBackend
    + SiluExecutionBackend
    + MultiplyExecutionBackend
    + ScaleExecutionBackend
    + atlas_backend::GatedProductExecutionBackend
    + PackedF4ExecutionBackend
    + HyperConnectionExecutionBackend
    + BlockScaledFp8LinearBackend
    + UnweightedRmsNormalizationExecutionBackend
    + TailRotaryExecutionBackend
    + SinkAttentionExecutionBackend
    + atlas_backend::ActivationQuantizationExecutionBackend
    + atlas_backend::KvFakeQuantizationExecutionBackend
    + atlas_backend::Bf16RoundingExecutionBackend
    + atlas_backend::CompressorPoolExecutionBackend
    + atlas_backend::DeviceCopyExecutionBackend
    + BoundedF32ReadbackBackend
    + atlas_backend::HostCopyBackend
    + atlas_backend::OverlappedCompressorPoolExecutionBackend
    + atlas_backend::HadamardFp4ExecutionBackend
    + atlas_backend::IndexerScoreExecutionBackend
    + atlas_backend::RowAccumulationExecutionBackend
    + atlas_backend::RowGatherExecutionBackend
    + atlas_backend::GatedDeltaNetExecutionBackend
    + atlas_backend::GroupedAttentionExecutionBackend
    + atlas_backend::LowRankHyperConnectionExecutionBackend
    + atlas_backend::NgramEmbeddingExecutionBackend
    + atlas_backend::RoundedElementwiseExecutionBackend
    + atlas_backend::SequentialLinearExecutionBackend
    + atlas_backend::SequentialLinearGroupBackend
    + atlas_backend::GluLinearGatedAddBackend
    + atlas_backend::BlockScaledE2m1LinearBackend
    + atlas_backend::PackedRoutedExpertsBackend
    + atlas_backend::HostRowsBackend
    + atlas_backend::Qwen4RowsBackend
    + atlas_backend::AsyncF32ReadbackBackend
{
}

impl<T> ForwardBackend for T where
    T: Readable
        + EmbeddingExecutionBackend
        + LinearExecutionBackend
        + RmsNormalizationExecutionBackend
        + RotaryExecutionBackend
        + SingleTokenAttentionExecutionBackend
        + atlas_backend::PrefixAttentionExecutionBackend
        + ResidualExecutionBackend
        + RouterScoreReadbackBackend
        + SiluExecutionBackend
        + MultiplyExecutionBackend
        + ScaleExecutionBackend
        + atlas_backend::GatedProductExecutionBackend
        + PackedF4ExecutionBackend
        + HyperConnectionExecutionBackend
        + BlockScaledFp8LinearBackend
        + UnweightedRmsNormalizationExecutionBackend
        + TailRotaryExecutionBackend
        + SinkAttentionExecutionBackend
        + atlas_backend::ActivationQuantizationExecutionBackend
        + atlas_backend::KvFakeQuantizationExecutionBackend
        + atlas_backend::Bf16RoundingExecutionBackend
        + atlas_backend::CompressorPoolExecutionBackend
        + atlas_backend::DeviceCopyExecutionBackend
        + BoundedF32ReadbackBackend
        + atlas_backend::HostCopyBackend
        + atlas_backend::OverlappedCompressorPoolExecutionBackend
        + atlas_backend::HadamardFp4ExecutionBackend
        + atlas_backend::IndexerScoreExecutionBackend
        + atlas_backend::RowAccumulationExecutionBackend
        + atlas_backend::RowGatherExecutionBackend
        + atlas_backend::GatedDeltaNetExecutionBackend
        + atlas_backend::GroupedAttentionExecutionBackend
        + atlas_backend::LowRankHyperConnectionExecutionBackend
        + atlas_backend::NgramEmbeddingExecutionBackend
        + atlas_backend::RoundedElementwiseExecutionBackend
        + atlas_backend::SequentialLinearExecutionBackend
        + atlas_backend::SequentialLinearGroupBackend
        + atlas_backend::GluLinearGatedAddBackend
        + atlas_backend::BlockScaledE2m1LinearBackend
        + atlas_backend::PackedRoutedExpertsBackend
        + atlas_backend::HostRowsBackend
        + atlas_backend::Qwen4RowsBackend
        + atlas_backend::AsyncF32ReadbackBackend
{
}

struct ForwardEvidence {
    selected_token: u64,
    logits: Vec<f32>,
    summary: TokenSummary,
    host_resident_bytes: u64,
    device_resident_bytes: u64,
    activation_resident_bytes: u64,
    /// Expert ids that ended host resident, per layer, ascending. The stores
    /// never evict and only the selected routed groups are staged, so this is
    /// exactly the routing selection (the summary carries counts only).
    routed_experts: BTreeMap<u32, Vec<u32>>,
    runtime_new: std::time::Duration,
    forward: std::time::Duration,
    logits_read: std::time::Duration,
    device: DeviceId,
}

pub(crate) fn read_logits<B: Readable>(
    runtime: &Runtime<B>,
    id: atlas_core::ActivationId,
) -> Result<Vec<f32>, HarnessError> {
    let activation = match runtime.activation_store().activation(id) {
        Some(value) => value,
        None => {
            return Err(HarnessError::Forward {
                reason: "logits activation is absent from the activation store",
            });
        }
    };
    let span = activation.span();
    let allocation = match activation.allocations().get(span.allocation_index()) {
        Some(value) => value.allocation(),
        None => {
            return Err(HarnessError::Forward {
                reason: "logits allocation is absent",
            });
        }
    };
    let bytes = match runtime
        .device_memory()
        .read(allocation, span.offset(), span.length())
    {
        Ok(value) => value,
        Err(source) => return Err(HarnessError::DeviceUnavailable { source }),
    };
    Ok(bytes
        .as_chunks::<LOGIT_BYTES_PER_ELEMENT>()
        .0
        .iter()
        .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
        .collect())
}

fn resident_routed_experts<B: DeviceMemoryBackend>(
    runtime: &Runtime<B>,
) -> BTreeMap<u32, Vec<u32>> {
    let mut by_layer: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
    for group in runtime.plan().weight_groups() {
        if let WeightGroupKind::Expert { layer, expert } = group.kind()
            && runtime.host_store().group(group.id()).is_some()
        {
            by_layer.entry(*layer).or_default().push(*expert);
        }
    }
    for experts in by_layer.values_mut() {
        experts.sort_unstable();
    }
    by_layer
}

fn run_forward<B: ForwardBackend>(
    plan: ModelPlan,
    checkpoint: CheckpointIndex,
    capacities: Capacities,
    memory: B,
) -> Result<ForwardEvidence, HarnessError> {
    let device_capacity = match RuntimeDeviceCapacity::new(
        DeviceStoreCapacity::new(capacities.device_weight_bytes),
        ActivationStoreCapacity::new(capacities.activation_bytes),
    ) {
        Ok(value) => value,
        Err(_) => {
            return Err(HarnessError::RuntimeSetup {
                reason: "runtime device capacity partitions overflow",
            });
        }
    };
    let started = Instant::now();
    let mut runtime = match Runtime::new(
        plan,
        checkpoint,
        HostStoreCapacity::new(capacities.host_bytes),
        device_capacity,
        memory,
    ) {
        Ok(value) => value,
        Err(error) => {
            return Err(HarnessError::RuntimeSetup {
                reason: runtime_failure_reason(&error),
            });
        }
    };
    let runtime_new = started.elapsed();
    let execution = ExecutionContext::new(
        ExecutionTraceId::new(TRACE_ID),
        TokenId::new(INPUT_TOKEN),
        TokenPosition::new(0),
    );
    let started = Instant::now();
    let outcome = match runtime.execute_single_token_forward(execution) {
        Ok(value) => value,
        Err(error) => {
            return Err(HarnessError::Forward {
                reason: runtime_failure_reason(&error),
            });
        }
    };
    let forward = started.elapsed();
    let started = Instant::now();
    let logits = match read_logits(&runtime, outcome.logits()) {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    let logits_read = started.elapsed();
    if logits.is_empty() || logits.iter().any(|value| !value.is_finite()) {
        return Err(HarnessError::Forward {
            reason: "logits are empty or contain a non-finite value",
        });
    }
    Ok(ForwardEvidence {
        selected_token: outcome.selected_token().value(),
        logits,
        summary: outcome.summary().clone(),
        host_resident_bytes: runtime.host_store().resident_bytes(),
        device_resident_bytes: runtime.device_store().resident_bytes(),
        activation_resident_bytes: runtime.activation_store().resident_bytes(),
        routed_experts: resident_routed_experts(&runtime),
        runtime_new,
        forward,
        logits_read,
        device: runtime.device_memory().device().id(),
    })
}

fn top_logits(logits: &[f32], count: usize) -> Vec<(usize, f32)> {
    let mut order: Vec<usize> = (0..logits.len()).collect();
    order.sort_by(|left, right| {
        logits[*right]
            .total_cmp(&logits[*left])
            .then_with(|| left.cmp(right))
    });
    order.truncate(count);
    order.into_iter().map(|id| (id, logits[id])).collect()
}

fn print_evidence(label: &str, evidence: &ForwardEvidence) {
    let summary = &evidence.summary;
    let minimum = evidence
        .logits
        .iter()
        .copied()
        .fold(f32::INFINITY, f32::min);
    let maximum = evidence
        .logits
        .iter()
        .copied()
        .fold(f32::NEG_INFINITY, f32::max);
    println!(
        "{label}: input_token={INPUT_TOKEN} selected_token={} logits={} logits_min={minimum:e} logits_max={maximum:e} logits_fnv1a64={:016x}",
        evidence.selected_token,
        evidence.logits.len(),
        oracle::summary::fnv1a64(&evidence.logits)
    );
    println!(
        "{label}: top5={:?}",
        top_logits(&evidence.logits, 5)
            .into_iter()
            .map(|(token, logit)| (token, format!("{logit:e}")))
            .collect::<Vec<_>>()
    );
    println!(
        "{label}: selected_experts={} executed_experts={} storage_hits={} ram_hits={} vram_hits={} checkpoint_bytes={} h2d_bytes={}",
        summary.selected_expert_count,
        summary.executed_expert_count,
        summary.storage_hits,
        summary.ram_hits,
        summary.vram_hits,
        summary.checkpoint_bytes,
        summary.h2d_bytes
    );
    println!(
        "{label}: bytes checkpoint={}/{} h2d={}/{} h2d_uncertain={} score_readback={}/{} logits_readback={}/{} logits_readback_uncertain={} (done/attempted)",
        summary.checkpoint_bytes,
        summary.checkpoint_bytes_attempted,
        summary.h2d_bytes,
        summary.h2d_bytes_attempted,
        summary.h2d_bytes_uncertain,
        summary.score_readback_bytes,
        summary.score_readback_bytes_attempted,
        summary.logits_readback_bytes,
        summary.logits_readback_bytes_attempted,
        summary.logits_readback_bytes_uncertain
    );
    println!(
        "{label}: device={:?} cleanup={:?} failed={} measurement_saturated={}",
        evidence.device, summary.cleanup, summary.failed, summary.measurement_saturated
    );
    println!(
        "{label}: resident host_bytes={} device_weight_bytes={} activation_bytes={} quarantined_bytes={}",
        evidence.host_resident_bytes,
        evidence.device_resident_bytes,
        evidence.activation_resident_bytes,
        summary.quarantined_bytes
    );
    println!(
        "{label}: times_ms runtime_new={} forward={} logits_read={} preparation={} execution={} synchronization={} score_readback={} logits_readback={} (not performance claims)",
        evidence.runtime_new.as_millis(),
        evidence.forward.as_millis(),
        evidence.logits_read.as_millis(),
        summary.preparation_nanoseconds / 1_000_000,
        summary.execution_nanoseconds / 1_000_000,
        summary.synchronization_nanoseconds / 1_000_000,
        summary.score_readback_nanoseconds / 1_000_000,
        summary.logits_readback_nanoseconds / 1_000_000,
    );
    println!(
        "{label}: nanoseconds preparation={} execution={} synchronization={} score_readback={} logits_readback={}",
        summary.preparation_nanoseconds,
        summary.execution_nanoseconds,
        summary.synchronization_nanoseconds,
        summary.score_readback_nanoseconds,
        summary.logits_readback_nanoseconds
    );
}

fn assert_run_is_consistent(
    requirement: &CapacityRequirement,
    plan_layers: usize,
    evidence: &ForwardEvidence,
) {
    let weights = match requirement.weight_bytes() {
        Ok(value) => value,
        Err(error) => panic!("{error}"),
    };
    assert_eq!(
        evidence.host_resident_bytes, weights,
        "host bytes resident at the end"
    );
    assert_eq!(
        evidence.device_resident_bytes, weights,
        "device weight bytes resident at the end"
    );
    assert_eq!(
        evidence.activation_resident_bytes,
        evidence.logits.len() as u64 * F32_BYTES,
        "only the logits remain resident"
    );
    assert_eq!(evidence.summary.quarantined_bytes, 0);
    assert!(!evidence.summary.failed);
    match atlas_runtime::select_next_token(&evidence.logits) {
        Ok(token) => assert_eq!(token.value(), evidence.selected_token),
        Err(error) => panic!("selection failed: {error:?}"),
    }
    assert_eq!(evidence.routed_experts.len(), plan_layers);
    let staged: u64 = evidence
        .routed_experts
        .values()
        .map(|experts| experts.len() as u64)
        .sum();
    assert_eq!(staged, evidence.summary.selected_expert_count);
    assert_eq!(staged, evidence.summary.executed_expert_count);
}

fn attention_layer_count(plan: &ModelPlan) -> usize {
    plan.operations()
        .iter()
        .filter(|entry| matches!(entry.kind(), OperationKind::Attention { .. }))
        .count()
}

type OracleRouting = (Vec<usize>, Vec<f32>, Vec<f32>);

struct OracleReference {
    selected_token: u32,
    logits: Vec<f32>,
    routed_experts: BTreeMap<u32, Vec<u32>>,
    tensors: BTreeMap<String, Vec<f32>>,
    routing: BTreeMap<u32, OracleRouting>,
    elapsed: std::time::Duration,
}

fn run_oracle(
    layers: usize,
    numerics: oracle::config::NumericsMode,
) -> Result<OracleReference, HarnessError> {
    use oracle::model::{ForwardOptions, forward, load_model_args};
    use oracle::safetensors::Checkpoint;

    let started = Instant::now();
    let checkpoint = match Checkpoint::open(&checkpoint_root()) {
        Ok(value) => value,
        Err(source) => return Err(HarnessError::Oracle { source }),
    };
    let args = match load_model_args(&checkpoint) {
        Ok(value) => value,
        Err(source) => return Err(HarnessError::Oracle { source }),
    };
    if args.n_layers != layers {
        return Err(HarnessError::OracleDisagreesWithPlan {
            reason: "layer count differs from the plan",
        });
    }
    let output = match forward(
        &checkpoint,
        &args,
        &ForwardOptions {
            token: INPUT_TOKEN as u32,
            position: 0,
            layers,
            numerics,
            pin_routing: BTreeMap::new(),
        },
    ) {
        Ok(value) => value,
        Err(source) => return Err(HarnessError::Oracle { source }),
    };
    let mut routed_experts = BTreeMap::new();
    let mut routing = BTreeMap::new();
    for layer in 0..layers {
        match (
            output.routing_ids(layer),
            output.routing_scores(layer),
            output.routing_weights(layer),
        ) {
            (Some(ids), Some(scores), Some(weights)) => {
                routing.insert(
                    layer as u32,
                    (ids.to_vec(), scores.to_vec(), weights.to_vec()),
                );
            }
            _ => {
                return Err(HarnessError::OracleDisagreesWithPlan {
                    reason: "the oracle produced no routing stage for a layer",
                });
            }
        }
        let ids = match output.routing_ids(layer) {
            Some(value) => value,
            None => {
                return Err(HarnessError::OracleDisagreesWithPlan {
                    reason: "the oracle produced no routing stage for a layer",
                });
            }
        };
        let mut sorted: Vec<u32> = ids.iter().map(|id| *id as u32).collect();
        sorted.sort_unstable();
        routed_experts.insert(layer as u32, sorted);
    }
    let mut tensors = BTreeMap::new();
    for stage in output.stages {
        if let oracle::summary::StageValue::Tensor { values, .. } = stage.value {
            tensors.insert(stage.name, values);
        }
    }
    Ok(OracleReference {
        selected_token: output.selected_token,
        logits: output.logits,
        routed_experts,
        tensors,
        routing,
        elapsed: started.elapsed(),
    })
}

#[derive(Debug)]
struct LogitComparison {
    values: usize,
    bit_mismatches: usize,
    max_abs: f64,
    max_rel: f64,
    max_ulp: u64,
    max_scaled: f64,
    top5_overlap: usize,
    top5_same_order: bool,
}

fn compare_logits(actual: &[f32], reference: &[f32]) -> LogitComparison {
    assert_eq!(actual.len(), reference.len(), "logit count");
    let mut comparison = LogitComparison {
        values: actual.len(),
        bit_mismatches: 0,
        max_abs: 0.0,
        max_rel: 0.0,
        max_ulp: 0,
        max_scaled: 0.0,
        top5_overlap: 0,
        top5_same_order: false,
    };
    for (a, r) in actual.iter().zip(reference) {
        if a.to_bits() != r.to_bits() {
            comparison.bit_mismatches += 1;
        }
        // `f64::max` ignores NaN: a non-finite difference of differing bits counts as infinite.
        let difference = if a.to_bits() == r.to_bits() {
            0.0
        } else {
            let value = (f64::from(*a) - f64::from(*r)).abs();
            if value.is_nan() || !a.is_finite() || !r.is_finite() {
                f64::INFINITY
            } else {
                value
            }
        };
        comparison.max_abs = comparison.max_abs.max(difference);
        if *r != 0.0 {
            comparison.max_rel = comparison.max_rel.max(difference / f64::from(r.abs()));
        }
        let scaled = if difference.is_infinite() {
            f64::INFINITY
        } else {
            difference / (1.0 + f64::from(r.abs()))
        };
        comparison.max_scaled = comparison.max_scaled.max(scaled);
        comparison.max_ulp = comparison.max_ulp.max(fixture::ulp_distance(*a, *r));
    }
    let actual_top: Vec<usize> = top_logits(actual, 5).into_iter().map(|(t, _)| t).collect();
    let reference_top: Vec<usize> = top_logits(reference, 5)
        .into_iter()
        .map(|(t, _)| t)
        .collect();
    comparison.top5_overlap = actual_top
        .iter()
        .filter(|token| reference_top.contains(token))
        .count();
    comparison.top5_same_order = actual_top == reference_top;
    comparison
}

fn routing_differences(
    actual: &BTreeMap<u32, Vec<u32>>,
    reference: &BTreeMap<u32, Vec<u32>>,
) -> (Option<u32>, usize) {
    let layers: BTreeSet<u32> = actual.keys().chain(reference.keys()).copied().collect();
    let mut first = None;
    let mut count = 0_usize;
    for layer in layers {
        if actual.get(&layer) != reference.get(&layer) {
            count += 1;
            if first.is_none() {
                first = Some(layer);
            }
        }
    }
    (first, count)
}

fn report_against_oracle(
    label: &str,
    evidence: &ForwardEvidence,
    reference: &OracleReference,
) -> (LogitComparison, Option<u32>) {
    let comparison = compare_logits(&evidence.logits, &reference.logits);
    let (first_flip, differing_layers) =
        routing_differences(&evidence.routed_experts, &reference.routed_experts);
    println!(
        "{label}: oracle_selected_token={} atlas_selected_token={} oracle_ms={}",
        reference.selected_token,
        evidence.selected_token,
        reference.elapsed.as_millis()
    );
    println!(
        "{label}: logits={} bit_mismatches={} max_abs={:e} max_rel={:e} max_ulp={} max_scaled(|d|/(1+|ref|))={:e} top5_overlap={}/5 top5_same_order={}",
        comparison.values,
        comparison.bit_mismatches,
        comparison.max_abs,
        comparison.max_rel,
        comparison.max_ulp,
        comparison.max_scaled,
        comparison.top5_overlap,
        comparison.top5_same_order
    );
    println!(
        "{label}: routing layers_compared={} layers_with_different_selection={differing_layers} first_differing_layer={first_flip:?}",
        reference.routed_experts.len()
    );
    (comparison, first_flip)
}

fn numerics_of(qat: bool) -> oracle::config::NumericsMode {
    if qat {
        oracle::config::NumericsMode::UpstreamQat
    } else {
        oracle::config::NumericsMode::F32
    }
}

#[cfg(feature = "rocm")]
const QAT_LOGIT_TOLERANCE: f64 = 1e-5;

fn report_mode_difference(
    layers: usize,
    qat_reference: &OracleReference,
    qat_token: u64,
) -> Result<(), HarnessError> {
    let f32_reference = match run_oracle(layers, oracle::config::NumericsMode::F32) {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    let (first, count) =
        routing_differences(&qat_reference.routed_experts, &f32_reference.routed_experts);
    println!(
        "f32_vs_qat (oracle modes): f32_token={} qat_token={} run_under_test_token={qat_token} layers_with_different_selection={count} first_differing_layer={first:?}",
        f32_reference.selected_token, qat_reference.selected_token
    );
    Ok(())
}

#[cfg(feature = "rocm")]
pub(crate) mod real {
    use atlas_backend::{DeviceDiscovery, DeviceInfo, DeviceSelection, select_device};
    use atlas_backend_rocm::{RocmBackend, RocmDeviceMemory};

    use super::consistency::StageTolerance;
    use super::*;

    /// Scaled bound of the residual-stream stages against the oracle, set after the first
    /// measured F32 run: the worst stage (`layer_42_hc_ffn_post`) was 4.6e-4, BF16 rounding
    /// flips accumulated over the layers; the logits stay within `LOGIT_TOLERANCE`.
    const HIDDEN_STAGE_TOLERANCE: f64 = 1e-3;

    /// Documented ROCm tolerance against the oracle logits, in the repository's
    /// scaled form `|actual - reference| <= TOLERANCE * (1 + |reference|)`, the
    /// same `1e-5` the single-layer ROCm checks use. The CPU primitives are
    /// bit-exact; ROCm differs through the GPU `expf` (SiLU, sink attention). The
    /// first full run measured a worst scaled difference of 3.7e-6 (2.7x margin).
    const LOGIT_TOLERANCE: f64 = 1e-5;

    impl Readable for RocmDeviceMemory {
        fn read(
            &self,
            a: &Self::Allocation,
            offset: u64,
            length: u64,
        ) -> Result<Vec<u8>, BackendError> {
            self.read_allocation_bytes(a, offset, length)
        }
    }

    fn intended_ordinal() -> Result<u32, HarnessError> {
        match std::env::var("ATLAS_ROCM_TEST_ORDINAL") {
            Ok(value) => match value.parse::<u32>() {
                Ok(parsed) => Ok(parsed),
                Err(_) => Err(HarnessError::RuntimeSetup {
                    reason: "ATLAS_ROCM_TEST_ORDINAL is not an unsigned integer",
                }),
            },
            Err(_) => Ok(0),
        }
    }

    pub(crate) fn selected_device() -> Result<(DeviceInfo, u32), HarnessError> {
        let ordinal = match intended_ordinal() {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        let devices = match RocmBackend::new().enumerate_devices() {
            Ok(value) => value,
            Err(source) => return Err(HarnessError::DeviceUnavailable { source }),
        };
        match select_device(
            &devices,
            DeviceSelection::Exact(DeviceId::new(atlas_backend_rocm::ROCM_BACKEND, ordinal)),
        ) {
            Ok(device) => Ok((device.clone(), ordinal)),
            Err(source) => Err(HarnessError::DeviceUnavailable { source }),
        }
    }

    fn rocm_forward(
        device: &DeviceInfo,
        capacities: Capacities,
        qat: bool,
    ) -> Result<ForwardEvidence, HarnessError> {
        let (checkpoint, plan) = match load_audited_plan(qat) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        let memory = match RocmDeviceMemory::open(device.clone()) {
            Ok(value) => value,
            Err(source) => return Err(HarnessError::DeviceUnavailable { source }),
        };
        run_forward(plan, checkpoint, capacities, memory)
    }

    fn run(qat: bool) -> Result<(), HarnessError> {
        let numerics = numerics_of(qat);
        let started = Instant::now();
        let (checkpoint, plan) = match load_audited_plan(qat) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        let load_elapsed = started.elapsed();
        let requirement = match capacity_requirement(&plan) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        assert!(
            requirement.uniform_candidates,
            "candidate expert groups differ in size; the top max_active sizes were summed"
        );
        let capacities = match requirement.with_headroom() {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        if let Err(error) = print_capacities(&requirement, &capacities, &plan) {
            return Err(error);
        }
        let (device, ordinal) = match selected_device() {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        let available = match available_system_bytes() {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        if let Err(error) = check_physical_limits(
            capacities,
            device.total_memory(),
            capacities.host_bytes,
            available,
        ) {
            return Err(error);
        }
        println!(
            "real DeepSeek forward: device={} ordinal={ordinal} architecture={} device_total_memory={} system_available={available} index_and_plan_ms={}",
            device.name(),
            device.architecture().unwrap_or("unknown"),
            device.total_memory(),
            load_elapsed.as_millis()
        );
        let layers = attention_layer_count(&plan);
        let expected = match expected_bytes(&plan, &requirement) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        drop(plan);
        drop(checkpoint);
        let requested = DeviceId::new(atlas_backend_rocm::ROCM_BACKEND, ordinal);

        let first = match rocm_forward(&device, capacities, qat) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        print_evidence("run 1", &first);
        assert_run_is_consistent(&requirement, layers, &first);
        assert_eq!(
            first.device, requested,
            "the runtime reports the requested device"
        );
        assert_cold_accounting("run 1", &expected, &first, Some(&requested));
        let second = match rocm_forward(&device, capacities, qat) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        print_evidence("run 2", &second);
        assert_run_is_consistent(&requirement, layers, &second);
        assert_eq!(
            second.device, requested,
            "the runtime reports the requested device"
        );
        assert_cold_accounting("run 2", &expected, &second, None);
        assert_eq!(first.selected_token, second.selected_token);
        assert_eq!(first.routed_experts, second.routed_experts);
        let identical = first.logits.len() == second.logits.len()
            && first
                .logits
                .iter()
                .zip(&second.logits)
                .all(|(left, right)| left.to_bits() == right.to_bits());
        println!("determinism: two runs, logits bit-identical={identical}");
        assert!(identical, "two ROCm runs produced different logit bits");

        let reference = match run_oracle(layers, numerics) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        if qat && let Err(error) = report_mode_difference(layers, &reference, first.selected_token)
        {
            return Err(error);
        }
        let (comparison, first_flip) = report_against_oracle("rocm_vs_oracle", &first, &reference);
        match first_flip {
            None => {
                assert_eq!(
                    first.selected_token,
                    u64::from(reference.selected_token),
                    "selected token differs although the routing is identical in every layer"
                );
                let tolerance = if qat {
                    QAT_LOGIT_TOLERANCE
                } else {
                    LOGIT_TOLERANCE
                };
                assert!(
                    comparison.max_scaled <= tolerance,
                    "logits exceed the documented tolerance {tolerance}"
                );
                println!(
                    "rocm_vs_oracle: ROUTING IDENTICAL in all {layers} layers; token equal; logits within {tolerance:e} * (1 + |ref|)"
                );
            }
            Some(layer) => {
                // A routing flip changes which experts run from `layer` on, so
                // neither token equality nor a logit tolerance is justified.
                println!(
                    "rocm_vs_oracle: ROUTING FLIP first at layer {layer}; token equality and logit tolerance are reported, not asserted"
                );
            }
        }

        let (checkpoint, plan) = match load_audited_plan(qat) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        let memory = match RocmDeviceMemory::open(device.clone()) {
            Ok(value) => value,
            Err(source) => return Err(HarnessError::DeviceUnavailable { source }),
        };
        let stepped = match run_stepped(
            plan,
            checkpoint,
            capacities,
            memory,
            &selected_layers(layers),
        ) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        let tolerance = if qat {
            None
        } else {
            Some(StageTolerance {
                logits: LOGIT_TOLERANCE,
                hidden: HIDDEN_STAGE_TOLERANCE,
            })
        };
        assert_stepped("rocm_stepped", &stepped, &first, &reference, tolerance);
        Ok(())
    }

    #[test]
    #[ignore = "requires the local 149 GiB DeepSeek-V4-Flash checkpoint and ROCm ordinal 0"]
    fn real_deepseek_single_token_forward() {
        if let Err(error) = run(false) {
            panic!("{error}");
        }
    }

    #[test]
    #[ignore = "requires the local 149 GiB DeepSeek-V4-Flash checkpoint and ROCm ordinal 0"]
    fn real_deepseek_qat_single_token_forward() {
        if let Err(error) = run(true) {
            panic!("{error}");
        }
    }

    fn check_capacity_requirement_is_exact(qat: bool) {
        let (device, _ordinal) = match selected_device() {
            Ok(value) => value,
            Err(error) => panic!("{error}"),
        };
        let requirement = {
            let (_checkpoint, plan) = match load_audited_plan(qat) {
                Ok(value) => value,
                Err(error) => panic!("{error}"),
            };
            match capacity_requirement(&plan) {
                Ok(value) => value,
                Err(error) => panic!("{error}"),
            }
        };
        let exact = match requirement.exact() {
            Ok(value) => value,
            Err(error) => panic!("{error}"),
        };
        println!("exact capacities: {exact:?}");
        match rocm_forward(&device, exact, qat) {
            Ok(evidence) => {
                println!("exact capacities: forward completed");
                assert_eq!(evidence.host_resident_bytes, exact.host_bytes);
                assert_eq!(evidence.device_resident_bytes, exact.device_weight_bytes);
            }
            Err(error) => panic!("the exact requirement did not fit: {error}"),
        }
        let controls = [
            (
                "activation",
                Capacities {
                    activation_bytes: exact.activation_bytes - F32_BYTES,
                    ..exact
                },
                ACTIVATION_CAPACITY_REASON,
            ),
            (
                "host",
                Capacities {
                    host_bytes: exact.host_bytes - 1,
                    ..exact
                },
                HOST_CAPACITY_REASON,
            ),
            (
                "device",
                Capacities {
                    device_weight_bytes: exact.device_weight_bytes - 1,
                    ..exact
                },
                DEVICE_CAPACITY_REASON,
            ),
        ];
        for (name, capacities, expected_reason) in controls {
            match rocm_forward(&device, capacities, qat) {
                Ok(_) => panic!("{name} requirement minus one unit still fit: the bound is loose"),
                Err(HarnessError::Forward { reason }) => {
                    assert_eq!(reason, expected_reason, "{name} negative control");
                    println!("negative control {name}: refused with `{reason}`");
                }
                Err(other) => panic!("{name} negative control failed differently: {other}"),
            }
        }
    }

    #[test]
    #[ignore = "requires the local 149 GiB DeepSeek-V4-Flash checkpoint and ROCm ordinal 0"]
    fn real_deepseek_capacity_requirement_is_exact() {
        check_capacity_requirement_is_exact(false);
    }

    #[test]
    #[ignore = "requires the local 149 GiB DeepSeek-V4-Flash checkpoint and ROCm ordinal 0"]
    fn real_deepseek_qat_capacity_requirement_is_exact() {
        check_capacity_requirement_is_exact(true);
    }
}

mod cpu_reference {
    use super::*;

    fn run(qat: bool) -> Result<(), HarnessError> {
        let numerics = numerics_of(qat);
        let (checkpoint, plan) = match load_audited_plan(qat) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        let requirement = match capacity_requirement(&plan) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        assert!(requirement.uniform_candidates);
        let capacities = match requirement.with_headroom() {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        if let Err(error) = print_capacities(&requirement, &capacities, &plan) {
            return Err(error);
        }
        let available = match available_system_bytes() {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        let reported_device_bytes =
            match checked_add(capacities.device_weight_bytes, capacities.activation_bytes) {
                Ok(value) => value,
                Err(error) => return Err(error),
            };
        let system_bytes = match checked_add(capacities.host_bytes, reported_device_bytes) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        if let Err(error) =
            check_physical_limits(capacities, reported_device_bytes, system_bytes, available)
        {
            return Err(error);
        }
        let layers = attention_layer_count(&plan);
        let expected = match expected_bytes(&plan, &requirement) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        let evidence = match run_forward(
            plan,
            checkpoint,
            capacities,
            ReferenceDeviceMemory::with_reported_capacity(reported_device_bytes),
        ) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        print_evidence("cpu run", &evidence);
        assert_run_is_consistent(&requirement, layers, &evidence);
        assert_eq!(evidence.device.backend(), atlas_backend_cpu::CPU_BACKEND);
        assert_cold_accounting("cpu run", &expected, &evidence, Some(&evidence.device));
        let reference = match run_oracle(layers, numerics) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        if qat
            && let Err(error) = report_mode_difference(layers, &reference, evidence.selected_token)
        {
            return Err(error);
        }
        let (comparison, first_flip) =
            report_against_oracle("cpu_vs_oracle", &evidence, &reference);
        assert_eq!(first_flip, None, "CPU routing differs from the oracle");
        assert_eq!(evidence.selected_token, u64::from(reference.selected_token));
        assert_eq!(
            comparison.bit_mismatches, 0,
            "CPU logits must be bit-identical to the oracle"
        );
        println!(
            "cpu_vs_oracle: logits bit-identical, token equal, routing identical in all {layers} layers"
        );

        let (checkpoint, plan) = match load_audited_plan(qat) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        let stepped = match run_stepped(
            plan,
            checkpoint,
            capacities,
            ReferenceDeviceMemory::with_reported_capacity(reported_device_bytes),
            &selected_layers(layers),
        ) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        assert_stepped("cpu_stepped", &stepped, &evidence, &reference, None);
        Ok(())
    }

    #[test]
    #[ignore = "requires the local 149 GiB DeepSeek-V4-Flash checkpoint; a long CPU run (see the runbook)"]
    fn real_deepseek_cpu_reference_forward_matches_the_oracle() {
        if let Err(error) = run(false) {
            panic!("{error}");
        }
    }

    #[test]
    #[ignore = "requires the local 149 GiB DeepSeek-V4-Flash checkpoint; a long CPU run (see the runbook)"]
    fn real_deepseek_qat_cpu_reference_forward_matches_the_upstream_qat_oracle() {
        if let Err(error) = run(true) {
            panic!("{error}");
        }
    }
}

mod fixtures {

    use atlas_checkpoint::CheckpointIndex;
    use atlas_models::synthetic::SyntheticMoeConfig;
    use atlas_testkit::forward_fixture as synthetic_fixture;

    pub(super) fn build_synthetic_checkpoint(
        config: &SyntheticMoeConfig,
    ) -> (tempfile::TempDir, CheckpointIndex) {
        let (directory, checkpoint, _weights) =
            synthetic_fixture::build_synthetic_checkpoint(config);
        (directory, checkpoint)
    }
}

#[cfg(test)]
mod tests {
    use atlas_models::{
        ModelAdapter,
        synthetic::{SyntheticMoeAdapter, SyntheticMoeConfig},
    };

    use atlas_core::{
        DynamicBlockFp8Ue8m0Policy, ExpertPlan, Operation, OutputRounding, QuantizedInputPolicy,
        RoutingWeightPlacement, RoutingWeightSource, StoredDType, TensorId, TensorRole, TensorSpec,
        WeightGroup, WeightGroupId, WeightGroupMember,
    };

    use super::fixtures::build_synthetic_checkpoint;
    use super::*;

    #[test]
    fn synthetic_plan_has_no_contract_gaps() {
        let config = SyntheticMoeConfig::tiny();
        let (_dir, checkpoint) = build_synthetic_checkpoint(&config);
        let plan = match SyntheticMoeAdapter.build_plan(&config, &checkpoint) {
            Ok(value) => value,
            Err(error) => panic!("synthetic plan rejected: {error:?}"),
        };
        let report = audit_contracts(&plan, &checkpoint);
        assert_eq!(
            report.gaps,
            Vec::<ContractGap>::new(),
            "{}",
            report.summary()
        );
        assert!(report.first().is_none());
    }

    fn sparse_experts_plan(required_groups: Vec<WeightGroupId>) -> ModelPlan {
        let mut tensors = vec![TensorSpec::new(
            TensorId::new(0),
            "layers.0.ffn_norm.weight",
            vec![2],
            StoredDType::Bf16,
            None,
        )];
        let mut expert_members = Vec::new();
        for (index, (name, role)) in [
            (
                "layers.0.ffn.experts.0.w1.weight",
                TensorRole::ExpertGateWeight,
            ),
            (
                "layers.0.ffn.experts.0.w3.weight",
                TensorRole::ExpertUpWeight,
            ),
            (
                "layers.0.ffn.experts.0.w2.weight",
                TensorRole::ExpertDownWeight,
            ),
        ]
        .into_iter()
        .enumerate()
        {
            let id = TensorId::new(index as u64 + 1);
            tensors.push(TensorSpec::new(
                id,
                name,
                vec![2, 2],
                StoredDType::F32,
                None,
            ));
            expert_members.push(WeightGroupMember::new(id, role));
        }
        let groups = vec![
            WeightGroup::new(
                WeightGroupId::new(0),
                WeightGroupKind::FeedForwardAuxiliary { layer: 0 },
                vec![WeightGroupMember::new(
                    TensorId::new(0),
                    TensorRole::Normalization,
                )],
            ),
            WeightGroup::new(
                WeightGroupId::new(1),
                WeightGroupKind::Expert {
                    layer: 0,
                    expert: 0,
                },
                expert_members,
            ),
        ];
        let operations = vec![Operation::with_routed_weights(
            OperationKind::SparseExperts { layer: 0 },
            required_groups,
            vec![WeightGroupId::new(1)],
            1,
        )];
        match ModelPlan::new("feed-forward-auxiliary", tensors, groups, operations) {
            Ok(value) => value,
            Err(error) => panic!("minimal plan rejected: {error:?}"),
        }
    }

    #[test]
    fn sparse_experts_requiring_a_feed_forward_auxiliary_is_a_gap() {
        let plan = sparse_experts_plan(vec![WeightGroupId::new(0)]);
        let mut gaps = Vec::new();
        audit_operations(&plan, &mut gaps);
        assert_eq!(
            gaps,
            vec![
                ContractGap::MissingExpertPlan {
                    operation: 0,
                    layer: 0,
                },
                ContractGap::UnconsumedFeedForwardAuxiliary {
                    operation: 0,
                    layer: 0,
                },
            ]
        );
        assert!(gaps[1].to_string().contains("feed-forward auxiliary group"));
    }

    #[test]
    fn sparse_experts_without_a_feed_forward_auxiliary_has_no_auxiliary_gap() {
        let plan = sparse_experts_plan(Vec::new());
        let mut gaps = Vec::new();
        audit_operations(&plan, &mut gaps);
        assert_eq!(
            gaps,
            vec![ContractGap::MissingExpertPlan {
                operation: 0,
                layer: 0,
            }]
        );
    }

    fn shared_expert_plan(shared_groups: &[u64], declared: Option<u64>) -> ModelPlan {
        let roles = [
            TensorRole::ExpertGateWeight,
            TensorRole::ExpertUpWeight,
            TensorRole::ExpertDownWeight,
        ];
        let mut tensors = Vec::new();
        let mut groups = Vec::new();
        let mut next_tensor = 0_u64;
        let mut push_group = |id: u64, kind: WeightGroupKind| {
            let mut members = Vec::new();
            for role in roles {
                let tensor = TensorId::new(next_tensor);
                tensors.push(TensorSpec::new(
                    tensor,
                    format!("tensor.{next_tensor}"),
                    vec![2, 2],
                    StoredDType::F32,
                    None,
                ));
                members.push(WeightGroupMember::new(tensor, role));
                next_tensor += 1;
            }
            groups.push(WeightGroup::new(WeightGroupId::new(id), kind, members));
        };
        push_group(
            1,
            WeightGroupKind::Expert {
                layer: 0,
                expert: 0,
            },
        );
        for id in shared_groups {
            push_group(*id, WeightGroupKind::SharedExpert { layer: 0 });
        }
        let mut expert = match ExpertPlan::new(
            2,
            2,
            0.,
            RoutingWeightSource::Normalized,
            RoutingWeightPlacement::BeforeDown,
        ) {
            Ok(value) => value,
            Err(error) => panic!("expert plan rejected: {error:?}"),
        };
        if let Some(group) = declared {
            expert = expert.with_shared_group(WeightGroupId::new(group));
        }
        let operations = vec![
            Operation::with_routed_weights(
                OperationKind::SparseExperts { layer: 0 },
                shared_groups
                    .iter()
                    .map(|id| WeightGroupId::new(*id))
                    .collect(),
                vec![WeightGroupId::new(1)],
                1,
            )
            .with_expert_execution(expert),
        ];
        match ModelPlan::new("shared-expert", tensors, groups, operations) {
            Ok(value) => value,
            Err(error) => panic!("minimal plan rejected: {error:?}"),
        }
    }

    #[test]
    fn a_required_shared_expert_is_a_gap_unless_the_expert_plan_declares_it() {
        let mut gaps = Vec::new();
        audit_operations(&shared_expert_plan(&[2], None), &mut gaps);
        assert_eq!(
            gaps,
            vec![ContractGap::UnexecutedSharedExpert {
                operation: 0,
                layer: 0,
            }]
        );

        let mut gaps = Vec::new();
        audit_operations(&shared_expert_plan(&[2], Some(2)), &mut gaps);
        assert_eq!(gaps, Vec::<ContractGap>::new());

        let mut gaps = Vec::new();
        audit_operations(&shared_expert_plan(&[2, 3], Some(2)), &mut gaps);
        assert_eq!(
            gaps,
            vec![ContractGap::UnexecutedSharedExpert {
                operation: 0,
                layer: 0,
            }]
        );

        let mut gaps = Vec::new();
        audit_operations(&shared_expert_plan(&[], None), &mut gaps);
        assert_eq!(gaps, Vec::<ContractGap>::new());
    }

    fn single_group_plan(
        kind: OperationKind,
        group_kind: WeightGroupKind,
        roles: &[TensorRole],
    ) -> ModelPlan {
        let mut tensors = Vec::new();
        let mut members = Vec::new();
        for (index, role) in roles.iter().enumerate() {
            let id = TensorId::new(index as u64);
            tensors.push(TensorSpec::new(
                id,
                format!("member.{index}"),
                vec![2],
                StoredDType::F32,
                None,
            ));
            members.push(WeightGroupMember::new(id, *role));
        }
        let group = WeightGroupId::new(0);
        match ModelPlan::new(
            "single-group",
            tensors,
            vec![WeightGroup::new(group, group_kind, members)],
            vec![Operation::new(kind, vec![group])],
        ) {
            Ok(value) => value,
            Err(error) => panic!("minimal plan rejected: {error:?}"),
        }
    }

    #[test]
    fn a_quantized_input_policy_the_runtime_cannot_execute_is_a_plan_level_gap_reported_first() {
        let plan = single_group_plan(
            OperationKind::LanguageModelHead,
            WeightGroupKind::LanguageModelHead,
            &[TensorRole::Weight, TensorRole::Auxiliary],
        );
        let (_dir, checkpoint) = build_synthetic_checkpoint(&SyntheticMoeConfig::tiny());
        let report = audit_contracts(&plan, &checkpoint);
        assert!(
            !report
                .gaps
                .contains(&ContractGap::UnsupportedNumericsPolicy)
        );

        // The upstream QAT policy is executable over a plan without dense attention
        // or a plain residual.
        let qat = match DynamicBlockFp8Ue8m0Policy::new(128, 64, OutputRounding::Bf16) {
            Ok(value) => value,
            Err(error) => panic!("policy rejected: {error:?}"),
        };
        let executable = single_group_plan(
            OperationKind::LanguageModelHead,
            WeightGroupKind::LanguageModelHead,
            &[TensorRole::Weight, TensorRole::Auxiliary],
        )
        .with_quantized_input_policy(QuantizedInputPolicy::DynamicBlockFp8Ue8m0(qat));
        assert!(
            !audit_contracts(&executable, &checkpoint)
                .gaps
                .contains(&ContractGap::UnsupportedNumericsPolicy)
        );
        let policy = match DynamicBlockFp8Ue8m0Policy::new(64, 64, OutputRounding::Bf16) {
            Ok(value) => value,
            Err(error) => panic!("policy rejected: {error:?}"),
        };
        let plan =
            plan.with_quantized_input_policy(QuantizedInputPolicy::DynamicBlockFp8Ue8m0(policy));
        let report = audit_contracts(&plan, &checkpoint);
        assert_eq!(
            report.first(),
            Some(&ContractGap::UnsupportedNumericsPolicy)
        );
        assert_eq!(
            report
                .gaps
                .iter()
                .filter(|gap| **gap == ContractGap::UnsupportedNumericsPolicy)
                .count(),
            1
        );
    }

    #[test]
    fn single_weight_contracts_report_groups_with_other_members() {
        for kind in [OperationKind::LanguageModelHead, OperationKind::Embedding] {
            let group_kind = match kind {
                OperationKind::Embedding => WeightGroupKind::Embedding,
                _ => WeightGroupKind::LanguageModelHead,
            };
            let plan = single_group_plan(
                kind.clone(),
                group_kind.clone(),
                &[
                    TensorRole::Weight,
                    TensorRole::Auxiliary,
                    TensorRole::Auxiliary,
                    TensorRole::Auxiliary,
                ],
            );
            let mut gaps = Vec::new();
            audit_operations(&plan, &mut gaps);
            assert_eq!(
                gaps,
                vec![ContractGap::WeightGroupMemberMismatch {
                    operation: 0,
                    kind: kind.clone(),
                    expected: 1,
                    actual: 4,
                }]
            );
            assert!(gaps[0].to_string().contains("4 tensors"));

            let wrong_role =
                single_group_plan(kind.clone(), group_kind.clone(), &[TensorRole::Auxiliary]);
            let mut gaps = Vec::new();
            audit_operations(&wrong_role, &mut gaps);
            assert_eq!(gaps.len(), 1, "{gaps:?}");

            let conforming = single_group_plan(kind, group_kind, &[TensorRole::Weight]);
            let mut gaps = Vec::new();
            audit_operations(&conforming, &mut gaps);
            assert_eq!(gaps, Vec::<ContractGap>::new());
        }
    }

    #[test]
    fn checkpoint_tensors_outside_the_plan_are_reported_by_family() {
        let tiny = SyntheticMoeConfig::tiny();
        let larger: SyntheticMoeConfig = match serde_json::from_value(serde_json::json!({
            "layers": 3,
            "experts": 8,
            "top_k": 2,
            "hidden_size": 8,
            "vocabulary_size": 16
        })) {
            Ok(value) => value,
            Err(error) => panic!("synthetic config rejected: {error:?}"),
        };
        let (_tiny_dir, tiny_checkpoint) = build_synthetic_checkpoint(&tiny);
        let plan = match SyntheticMoeAdapter.build_plan(&tiny, &tiny_checkpoint) {
            Ok(value) => value,
            Err(error) => panic!("synthetic plan rejected: {error:?}"),
        };
        let (_larger_dir, larger_checkpoint) = build_synthetic_checkpoint(&larger);
        let report = audit_contracts(&plan, &larger_checkpoint);
        assert!(!report.gaps.is_empty());
        for gap in &report.gaps {
            match gap {
                ContractGap::UnboundCheckpointTensors { family, count } => {
                    assert!(family.starts_with("layers.N."), "{family}");
                    assert!(*count >= 1);
                }
                other => panic!("unexpected gap: {other}"),
            }
        }
    }

    #[test]
    fn tensor_family_replaces_numeric_segments() {
        assert_eq!(
            tensor_family("layers.12.ffn.experts.255.w1.weight"),
            "layers.N.ffn.experts.N.w1.weight"
        );
        assert_eq!(tensor_family("embed.weight"), "embed.weight");
    }

    #[test]
    fn summary_lists_counts_and_limits_entries() {
        let mut gaps = Vec::new();
        for operation in 0..12 {
            gaps.push(ContractGap::UnsupportedAttention {
                operation,
                layer: 0,
            });
        }
        gaps.push(ContractGap::UnboundCheckpointTensors {
            family: "layers.N.hc_attn_fn".to_owned(),
            count: 43,
        });
        let report = ContractReport { gaps };
        let text = report.summary();
        assert!(text.contains("13 total"));
        assert!(text.contains("UnsupportedAttention: 12"));
        assert!(text.contains("... 2 more"));
        assert!(text.contains("43 checkpoint tensors of family layers.N.hc_attn_fn"));
        assert_eq!(report.first(), report.gaps.first());
    }

    #[test]
    fn harness_error_display_never_contains_a_path() {
        let sentinel = "/sentinel/checkpoint/root";
        let errors = [
            HarnessError::CheckpointUnavailable {
                reason: "checkpoint root is not a directory",
            },
            HarnessError::ConfigUnreadable {
                kind: std::io::ErrorKind::NotFound,
            },
            HarnessError::IndexUnavailable {
                reason: "checkpoint read failed",
            },
            HarnessError::RuntimeSetup {
                reason: "runtime reported an error (details withheld; may embed paths)",
            },
            HarnessError::Forward {
                reason: "checkpoint payload staging failed",
            },
            HarnessError::ContractGap(ContractGap::UnsupportedAttention {
                operation: 1,
                layer: 0,
            }),
            HarnessError::ConfigInvalid {
                source: match serde_json::from_slice::<u8>(b"x") {
                    Ok(_) => panic!("malformed JSON parsed"),
                    Err(source) => source,
                },
            },
            HarnessError::PlanRejected {
                source: atlas_models::ModelError::InvalidZero {
                    field: "hidden_size",
                },
            },
            HarnessError::DeviceUnavailable {
                source: atlas_backend::BackendError::PackedF4Geometry,
            },
            HarnessError::PlanGeometry {
                reason: "plan has no hyper-connection operation",
            },
            HarnessError::CapacityOverflow,
            HarnessError::SystemMemoryUnreadable {
                reason: "meminfo could not be read",
            },
            HarnessError::InsufficientSystemMemory {
                required: 2,
                available: 1,
            },
            HarnessError::InsufficientDeviceMemory {
                required: 2,
                total: 1,
            },
            HarnessError::Oracle {
                source: oracle::error::OracleError::Json { context: "index" },
            },
            HarnessError::OracleDisagreesWithPlan {
                reason: "layer count differs from the plan",
            },
        ];
        for error in &errors {
            let display = error.to_string();
            let debug = format!("{error:?}");
            assert!(!display.contains('/'), "{display}");
            assert!(!display.contains(sentinel));
            assert!(!debug.contains(sentinel));
        }
    }

    #[test]
    fn mem_available_is_read_in_bytes_from_kilobytes() {
        let text = "MemTotal:       64904724 kB\nMemFree:         8000000 kB\nMemAvailable:   49132924 kB\nBuffers: 1 kB\n";
        assert_eq!(parse_mem_available(text), Some(49_132_924 * 1024));
        assert_eq!(parse_mem_available("MemTotal: 1 kB\n"), None);
        assert_eq!(parse_mem_available("MemAvailable: 12\n"), None);
        assert_eq!(parse_mem_available("MemAvailable: x kB\n"), None);
        assert_eq!(parse_mem_available(""), None);
    }

    #[test]
    fn physical_limits_refuse_device_and_system_overcommit_with_typed_errors() {
        let capacities = Capacities {
            host_bytes: 100,
            device_weight_bytes: 60,
            activation_bytes: 40,
        };
        assert!(check_physical_limits(capacities, 100, 100, 100).is_ok());
        assert!(matches!(
            check_physical_limits(capacities, 99, 100, 100),
            Err(HarnessError::InsufficientDeviceMemory {
                required: 100,
                total: 99
            })
        ));
        assert!(matches!(
            check_physical_limits(capacities, 100, 101, 100),
            Err(HarnessError::InsufficientSystemMemory {
                required: 101,
                available: 100
            })
        ));
        let overflowing = Capacities {
            device_weight_bytes: u64::MAX,
            activation_bytes: 1,
            ..capacities
        };
        assert!(matches!(
            check_physical_limits(overflowing, u64::MAX, 0, 0),
            Err(HarnessError::CapacityOverflow)
        ));
    }

    #[test]
    fn routed_selection_sums_the_largest_candidates_and_reports_uniformity() {
        assert_eq!(
            routed_selection_bytes(vec![7, 7, 7, 7], 3).ok(),
            Some((21, true))
        );
        assert_eq!(
            routed_selection_bytes(vec![5, 9, 7, 9], 3).ok(),
            Some((25, false))
        );
        assert_eq!(routed_selection_bytes(vec![4], 6).ok(), Some((4, true)));
        assert_eq!(routed_selection_bytes(Vec::new(), 6).ok(), Some((0, true)));
        assert!(matches!(
            routed_selection_bytes(vec![u64::MAX, 1], 2),
            Err(HarnessError::CapacityOverflow)
        ));
    }

    #[test]
    fn the_headroom_rule_is_two_percent_plus_one_mebibyte() {
        let requirement = CapacityRequirement {
            non_routed_weight_bytes: 6_000,
            routed_selection_bytes: 4_000,
            uniform_candidates: true,
            activation_bytes: 500,
            peak_activation_operation: 0,
        };
        assert_eq!(
            requirement.exact().ok(),
            Some(Capacities {
                host_bytes: 10_000,
                device_weight_bytes: 10_000,
                activation_bytes: 500,
            })
        );
        assert_eq!(
            requirement.with_headroom().ok(),
            Some(Capacities {
                host_bytes: 10_000 + 200 + (1 << 20),
                device_weight_bytes: 10_000 + 200 + (1 << 20),
                activation_bytes: 500 + 10 + (1 << 20),
            })
        );
    }

    #[test]
    fn a_plan_without_hyper_connection_streams_has_no_activation_model() {
        let plan = sparse_experts_plan(Vec::new());
        assert!(matches!(
            capacity_requirement(&plan),
            Err(HarnessError::PlanGeometry { .. })
        ));
    }

    #[test]
    fn non_finite_values_count_as_infinite_difference_unless_bit_identical() {
        let reference = [1.0_f32, 2.0, 3.0];
        let nan_actual = [1.0_f32, f32::NAN, 3.0];
        let comparison = compare_logits(&nan_actual, &reference);
        assert_eq!(comparison.max_scaled, f64::INFINITY);
        assert_eq!(comparison.max_abs, f64::INFINITY);
        let nan_reference = compare_logits(&reference, &nan_actual);
        assert_eq!(nan_reference.max_scaled, f64::INFINITY);
        let infinite = [1.0_f32, f32::INFINITY, 3.0];
        assert_eq!(
            compare_logits(&infinite, &reference).max_scaled,
            f64::INFINITY
        );
        let identical = compare_logits(&nan_actual, &nan_actual);
        assert_eq!(identical.bit_mismatches, 0);
        assert_eq!(identical.max_abs, 0.0);
        assert_eq!(identical.max_scaled, 0.0);
    }

    #[test]
    fn comparison_statistics_count_bits_ulps_and_top_five_overlap() {
        let reference = [1.0_f32, 2.0, 3.0, 4.0, 5.0, 6.0, 0.0];
        let exact = compare_logits(&reference, &reference);
        assert_eq!(exact.bit_mismatches, 0);
        assert_eq!(exact.max_ulp, 0);
        assert_eq!(exact.top5_overlap, 5);
        assert!(exact.top5_same_order);
        let mut moved = reference;
        moved[0] = f32::from_bits(1.0_f32.to_bits() + 1);
        moved[5] = 0.5;
        let comparison = compare_logits(&moved, &reference);
        assert_eq!(comparison.bit_mismatches, 2);
        assert_eq!(comparison.top5_overlap, 4);
        assert!(!comparison.top5_same_order);
        assert!(comparison.max_abs >= 5.5);
        let routing = |layers: &[(u32, &[u32])]| -> BTreeMap<u32, Vec<u32>> {
            layers.iter().map(|(l, e)| (*l, e.to_vec())).collect()
        };
        let left = routing(&[(0, &[1, 2]), (1, &[3, 4]), (2, &[5, 6])]);
        let right = routing(&[(0, &[1, 2]), (1, &[3, 9]), (2, &[5, 7])]);
        assert_eq!(routing_differences(&left, &left), (None, 0));
        assert_eq!(routing_differences(&left, &right), (Some(1), 2));
    }

    #[test]
    fn layers_are_selected_early_middle_and_final() {
        assert_eq!(selected_layers(43), vec![0, 21, 42]);
        assert_eq!(selected_layers(2), vec![0, 1]);
        assert_eq!(selected_layers(1), vec![0]);
        assert!(selected_layers(0).is_empty());
    }

    #[test]
    fn routed_bytes_sum_the_selected_experts_and_reject_unknown_ones() {
        let experts: BTreeMap<(u32, u32), u64> = [((0, 1), 10), ((0, 2), 20), ((1, 1), 40)]
            .into_iter()
            .collect();
        let routed: BTreeMap<u32, Vec<u32>> = [(0, vec![1, 2]), (1, vec![1])].into_iter().collect();
        assert_eq!(routed_bytes(&experts, &routed), Some(70));
        assert_eq!(routed_bytes(&experts, &BTreeMap::new()), Some(0));
        let unknown: BTreeMap<u32, Vec<u32>> = [(1, vec![2])].into_iter().collect();
        assert_eq!(routed_bytes(&experts, &unknown), None);
    }

    #[test]
    fn stages_are_asserted_only_where_routing_matched() {
        assert!(stage_asserted("logits", None));
        assert!(stage_asserted("layer_42_ffn_out", None));
        assert!(stage_asserted("embed", Some(3)));
        assert!(stage_asserted("layer_2_hc_ffn_post", Some(3)));
        assert!(stage_asserted("layer_3_attn_out", Some(3)));
        assert!(stage_asserted("layer_3_ffn_norm", Some(3)));
        assert!(!stage_asserted("layer_3_ffn_out", Some(3)));
        assert!(!stage_asserted("layer_3_hc_ffn_post", Some(3)));
        assert!(!stage_asserted("layer_4_attn_norm", Some(3)));
        assert!(!stage_asserted("final_norm", Some(3)));
        assert!(!stage_asserted("logits", Some(3)));
    }
}

#[cfg(test)]
#[allow(
    dead_code,
    reason = "this target uses a small part of the shared oracle"
)]
use atlas_oracle as oracle;
#[cfg(test)]
use atlas_testkit::deepseek_adapter_fixture as adapter_fixture;
#[cfg(test)]
use atlas_testkit::latent_fixture as fixture;

#[cfg(test)]
mod adapter_plan_audit {
    use atlas_core::{AttentionPlan, ModelPlan, Operation, OperationKind, RoutingPlan};

    use super::*;

    const SEED: u64 = 0x5eed_a0d1;

    #[test]
    fn the_adapter_plan_on_the_tiny_real_layout_checkpoint_has_no_contract_gaps() {
        let t = adapter_fixture::adapter_tiny(SEED);
        let index = t.index();
        let plan = t.plan(&index);
        let report = audit_contracts(&plan, &index);
        assert_eq!(
            report.gaps,
            Vec::<ContractGap>::new(),
            "{}",
            report.summary()
        );
        assert!(report.first().is_none());
    }

    #[test]
    fn unsupported_attention_and_routing_remain_gaps_on_the_adapter_plan() {
        let t = adapter_fixture::adapter_tiny(SEED);
        let index = t.index();
        let plan = t.plan(&index);
        let first_group = |operation: &Operation| match operation.required_weight_groups().next() {
            Some(group) => group,
            None => panic!("operation has no group"),
        };
        let operations: Vec<Operation> = plan
            .operations()
            .iter()
            .map(|operation| match *operation.kind() {
                OperationKind::Attention { layer: 1 } => {
                    Operation::with_attention(1, first_group(operation), AttentionPlan::Unsupported)
                }
                OperationKind::Routing { layer: 2 } => {
                    Operation::with_routing(2, first_group(operation), RoutingPlan::Unsupported)
                }
                _ => operation.clone(),
            })
            .collect();
        let degraded = match ModelPlan::new(
            "degraded",
            plan.tensors().cloned().collect(),
            plan.weight_groups().cloned().collect(),
            operations,
        ) {
            Ok(value) => value,
            Err(error) => panic!("degraded plan rejected: {error:?}"),
        };
        let mut gaps = Vec::new();
        audit_operations(&degraded, &mut gaps);
        let position =
            |kind: OperationKind| match plan.operations().iter().position(|o| o.kind() == &kind) {
                Some(value) => value,
                None => panic!("{kind:?} missing"),
            };
        assert_eq!(
            gaps,
            vec![
                ContractGap::UnsupportedAttention {
                    operation: position(OperationKind::Attention { layer: 1 }),
                    layer: 1
                },
                ContractGap::UnsupportedRouting {
                    operation: position(OperationKind::Routing { layer: 2 }),
                    layer: 2
                },
            ]
        );
    }

    fn tiny_forward(capacities: Capacities, qat: bool) -> Result<ForwardEvidence, HarnessError> {
        let t = adapter_fixture::adapter_tiny(SEED);
        let index = t.index();
        let mut plan = t.plan(&index);
        if qat {
            plan = plan.with_quantized_input_policy(qat_policy());
        }
        run_forward(
            plan,
            index,
            capacities,
            ReferenceDeviceMemory::with_reported_capacity(1 << 30),
        )
    }

    fn check_tiny_requirement(qat: bool) {
        let t = adapter_fixture::adapter_tiny(SEED);
        let index = t.index();
        let mut plan = t.plan(&index);
        if qat {
            plan = plan.with_quantized_input_policy(qat_policy());
        }
        let requirement = match capacity_requirement(&plan) {
            Ok(value) => value,
            Err(error) => panic!("{error}"),
        };
        assert!(requirement.uniform_candidates);
        if qat {
            let plain_index = t.index();
            let plain = match capacity_requirement(&t.plan(&plain_index)) {
                Ok(value) => value,
                Err(error) => panic!("{error}"),
            };
            assert!(
                requirement.activation_bytes > plain.activation_bytes,
                "the quantized-row temporaries raise the activation peak on the tiny model"
            );
        }
        let layers = attention_layer_count(&plan);
        let exact = match requirement.exact() {
            Ok(value) => value,
            Err(error) => panic!("{error}"),
        };
        let evidence = match tiny_forward(exact, qat) {
            Ok(value) => value,
            Err(error) => panic!("the exact requirement did not fit: {error}"),
        };
        assert_run_is_consistent(&requirement, layers, &evidence);
        let weights = match requirement.weight_bytes() {
            Ok(value) => value,
            Err(error) => panic!("{error}"),
        };
        for (name, capacities, expected) in [
            (
                "host",
                Capacities {
                    host_bytes: weights - 1,
                    ..exact
                },
                HOST_CAPACITY_REASON,
            ),
            (
                "device",
                Capacities {
                    device_weight_bytes: weights - 1,
                    ..exact
                },
                DEVICE_CAPACITY_REASON,
            ),
            (
                "activation",
                Capacities {
                    activation_bytes: exact.activation_bytes - F32_BYTES,
                    ..exact
                },
                ACTIVATION_CAPACITY_REASON,
            ),
        ] {
            match tiny_forward(capacities, qat) {
                Ok(_) => panic!("{name}: one unit less still fit, the bound is loose"),
                Err(HarnessError::Forward { reason }) => assert_eq!(reason, expected, "{name}"),
                Err(other) => panic!("{name}: failed differently: {other}"),
            }
        }
        let roomy = match requirement.with_headroom() {
            Ok(value) => value,
            Err(error) => panic!("{error}"),
        };
        assert!(roomy.host_bytes > exact.host_bytes);
        assert!(tiny_forward(roomy, qat).is_ok());
    }

    #[test]
    fn the_derived_requirement_fits_exactly_on_the_tiny_real_layout_checkpoint() {
        check_tiny_requirement(false);
    }

    #[test]
    fn the_derived_requirement_fits_exactly_on_the_tiny_real_layout_checkpoint_under_qat() {
        check_tiny_requirement(true);
    }
}
