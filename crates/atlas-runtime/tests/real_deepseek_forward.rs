use std::collections::{BTreeMap, HashSet};
use std::fmt;

use atlas_checkpoint::CheckpointIndex;
use atlas_core::{
    AttentionPlan, ModelPlan, NormalizationPlan, Operation, OperationKind, QuantizedInputPolicy,
    RoutingPlan, TensorRole, WeightGroupKind,
};

#[derive(Clone, Debug, Eq, PartialEq)]
enum ContractGap {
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
        QuantizedInputPolicy::DynamicBlockFp8Ue8m0(_) => {
            gaps.push(ContractGap::UnsupportedNumericsPolicy);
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
enum HarnessError {
    CheckpointUnavailable {
        reason: &'static str,
    },
    ConfigUnreadable {
        kind: std::io::ErrorKind,
    },
    ConfigInvalid {
        source: serde_json::Error,
    },
    IndexUnavailable {
        reason: &'static str,
    },
    PlanRejected {
        source: atlas_models::ModelError,
    },
    ContractGap(ContractGap),
    DeviceUnavailable {
        source: atlas_backends::BackendError,
    },
    RuntimeSetup {
        reason: &'static str,
    },
    Forward {
        reason: &'static str,
    },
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
                write!(formatter, "ROCm device unavailable: {source}")
            }
            Self::RuntimeSetup { reason } => write!(formatter, "runtime setup failed: {reason}"),
            Self::Forward { reason } => write!(formatter, "forward pass failed: {reason}"),
        }
    }
}

#[cfg(feature = "rocm")]
mod real {
    use std::fs;
    use std::path::PathBuf;

    use atlas_backends::{
        BackendKind, DeviceDiscovery, DeviceId, DeviceSelection, RocmBackend, RocmDeviceMemory,
        select_device,
    };
    use atlas_checkpoint::{CheckpointError, CheckpointSource};
    use atlas_core::{ExecutionContext, ExecutionTraceId, TokenId, TokenPosition};
    use atlas_models::{
        ModelAdapter,
        deepseek_v4::{DeepSeekV4FlashAdapter, DeepSeekV4FlashConfig},
    };
    use atlas_runtime::{
        ActivationStoreCapacity, DeviceStoreCapacity, HostStoreCapacity, Runtime,
        RuntimeDeviceCapacity, RuntimeError,
    };

    use super::*;

    const INPUT_TOKEN: u64 = 0;
    const TRACE_ID: u64 = 6001;
    const LOGIT_BYTES_PER_ELEMENT: usize = 4;
    const PLACEHOLDER_HOST_BYTES: u64 = 8 << 30;
    const PLACEHOLDER_DEVICE_WEIGHT_BYTES: u64 = 16 << 30;
    const PLACEHOLDER_ACTIVATION_BYTES: u64 = 64 << 20;

    fn index_failure_reason(error: &CheckpointError) -> &'static str {
        match error {
            CheckpointError::Io { .. } => "checkpoint read failed",
            CheckpointError::MalformedJson { .. } => "malformed JSON metadata",
            CheckpointError::MissingWeightMap { .. } => "manifest has no weight_map",
            CheckpointError::ShardPathEscape { .. } => "manifest shard path escapes root",
            _ => "checkpoint index rejected the checkpoint",
        }
    }

    fn runtime_failure_reason(error: &RuntimeError) -> &'static str {
        match error {
            RuntimeError::Checkpoint { .. } => "checkpoint payload staging failed",
            RuntimeError::InsufficientHostCapacity { .. } => {
                "host weight store capacity exhausted (placeholder capacity; sized by Task 6.2.9)"
            }
            RuntimeError::InsufficientDeviceCapacity { .. } => {
                "device weight store capacity exhausted (placeholder capacity; sized by Task 6.2.9)"
            }
            RuntimeError::InsufficientActivationCapacity { .. } => {
                "activation capacity exhausted (placeholder capacity; sized by Task 6.2.9)"
            }
            _ => "runtime reported an error (details withheld; may embed paths)",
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

    fn load_plan() -> Result<(CheckpointIndex, ModelPlan), HarnessError> {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../models/DeepSeek-V4-Flash");
        if !root.is_dir() {
            return Err(HarnessError::CheckpointUnavailable {
                reason: "checkpoint root is not a directory",
            });
        }
        let config_bytes = match fs::read(root.join("config.json")) {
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

    fn read_logits(
        runtime: &Runtime<RocmDeviceMemory>,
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
        let bytes = match runtime.device_memory().read_allocation_bytes(
            allocation,
            span.offset(),
            span.length(),
        ) {
            Ok(value) => value,
            Err(source) => return Err(HarnessError::DeviceUnavailable { source }),
        };
        Ok(bytes
            .chunks_exact(LOGIT_BYTES_PER_ELEMENT)
            .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
            .collect())
    }

    fn run() -> Result<(), HarnessError> {
        let (checkpoint, plan) = load_plan()?;
        let report = audit_contracts(&plan, &checkpoint);
        println!("{}", report.summary());
        if let Some(gap) = report.first() {
            return Err(HarnessError::ContractGap(gap.clone()));
        }

        let ordinal = intended_ordinal()?;
        let devices = match RocmBackend::new().enumerate_devices() {
            Ok(value) => value,
            Err(source) => return Err(HarnessError::DeviceUnavailable { source }),
        };
        let device = match select_device(
            &devices,
            DeviceSelection::Exact(DeviceId::new(BackendKind::Rocm, ordinal)),
        ) {
            Ok(value) => value,
            Err(source) => return Err(HarnessError::DeviceUnavailable { source }),
        };
        let device_name = device.name().to_owned();
        let device_architecture = device.architecture().unwrap_or("unknown").to_owned();
        let memory = match RocmDeviceMemory::open(device) {
            Ok(value) => value,
            Err(source) => return Err(HarnessError::DeviceUnavailable { source }),
        };
        let capacity = match RuntimeDeviceCapacity::new(
            DeviceStoreCapacity::new(PLACEHOLDER_DEVICE_WEIGHT_BYTES),
            ActivationStoreCapacity::new(PLACEHOLDER_ACTIVATION_BYTES),
        ) {
            Ok(value) => value,
            Err(_) => {
                return Err(HarnessError::RuntimeSetup {
                    reason: "runtime device capacity partitions overflow",
                });
            }
        };
        let mut runtime = match Runtime::new(
            plan,
            checkpoint,
            HostStoreCapacity::new(PLACEHOLDER_HOST_BYTES),
            capacity,
            memory,
        ) {
            Ok(value) => value,
            Err(error) => {
                return Err(HarnessError::RuntimeSetup {
                    reason: runtime_failure_reason(&error),
                });
            }
        };
        let execution = ExecutionContext::new(
            ExecutionTraceId::new(TRACE_ID),
            TokenId::new(INPUT_TOKEN),
            TokenPosition::new(0),
        );
        let outcome = match runtime.execute_single_token_forward(execution) {
            Ok(value) => value,
            Err(error) => {
                return Err(HarnessError::Forward {
                    reason: runtime_failure_reason(&error),
                });
            }
        };
        let logits = read_logits(&runtime, outcome.logits())?;
        if logits.is_empty() || logits.iter().any(|value| !value.is_finite()) {
            return Err(HarnessError::Forward {
                reason: "logits are empty or contain a non-finite value",
            });
        }
        let summary = outcome.summary();
        println!(
            "real DeepSeek forward: device={device_name} ordinal={ordinal} architecture={device_architecture} input_token={INPUT_TOKEN} selected_token={} logits={} selected_experts={} executed_experts={} storage_hits={} ram_hits={} vram_hits={} checkpoint_bytes={} h2d_bytes={}",
            outcome.selected_token().value(),
            logits.len(),
            summary.selected_expert_count,
            summary.executed_expert_count,
            summary.storage_hits,
            summary.ram_hits,
            summary.vram_hits,
            summary.checkpoint_bytes,
            summary.h2d_bytes,
        );
        Ok(())
    }

    #[test]
    #[ignore = "requires the local 149 GiB DeepSeek-V4-Flash checkpoint and ROCm ordinal 0"]
    fn real_deepseek_single_token_forward() {
        if let Err(error) = run() {
            panic!("{error}");
        }
    }
}

mod fixtures {
    use std::fs;

    use atlas_checkpoint::{CheckpointIndex, CheckpointSource};
    use atlas_models::synthetic::SyntheticMoeConfig;

    fn ok<T, E: std::fmt::Debug>(result: Result<T, E>) -> T {
        match result {
            Ok(value) => value,
            Err(error) => panic!("unexpected error: {error:?}"),
        }
    }

    mod synthetic_fixture {
        include!("support/forward_fixture.rs");
    }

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
    fn a_non_f32_quantized_input_policy_is_a_plan_level_gap_reported_first() {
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

        let policy = match DynamicBlockFp8Ue8m0Policy::new(128, 64, OutputRounding::Bf16) {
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
                source: atlas_backends::BackendError::PackedF4Geometry,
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
}

#[cfg(test)]
#[allow(
    dead_code,
    reason = "shared support files are included whole; this target uses a subset"
)]
#[path = "support/deepseek_adapter_fixture.rs"]
mod adapter_fixture;
#[cfg(test)]
#[allow(
    dead_code,
    reason = "shared support files are included whole; this target uses a subset"
)]
#[path = "support/latent_fixture.rs"]
mod fixture;
#[cfg(test)]
#[allow(
    dead_code,
    reason = "this target uses a small part of the shared oracle"
)]
#[path = "support/deepseek_v4_oracle/mod.rs"]
mod oracle;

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
}
