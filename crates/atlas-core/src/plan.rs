use std::collections::{BTreeMap, BTreeSet};

use crate::{
    LogicalElementKind, PlanError, StoredDType, TensorId, TensorRole, TensorSpec, WeightGroup,
    WeightGroupId, WeightGroupKind,
};

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum OperationKind {
    Embedding,
    Attention {
        layer: u32,
    },
    Routing {
        layer: u32,
    },
    SparseExperts {
        layer: u32,
    },
    Residual {
        layer: u32,
    },
    FinalNormalization,
    LanguageModelHead,
    StreamMix {
        layer: u32,
        site: crate::HyperConnectionSite,
    },
    StreamCombine {
        layer: u32,
        site: crate::HyperConnectionSite,
    },
    StreamCollapse,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Operation {
    kind: OperationKind,
    required_weight_groups: Vec<WeightGroupId>,
    routed_weight_groups: Option<RoutedWeightGroups>,
    attention: Option<crate::AttentionPlan>,
    routing: Option<crate::RoutingPlan>,
    expert: Option<crate::ExpertPlan>,
    normalization: Option<crate::NormalizationPlan>,
    hyper_connection: Option<crate::HyperConnectionPlan>,
    stream_collapse: Option<crate::StreamCollapsePlan>,
}

impl Operation {
    #[must_use]
    pub const fn new(kind: OperationKind, required_weight_groups: Vec<WeightGroupId>) -> Self {
        Self {
            kind,
            required_weight_groups,
            routed_weight_groups: None,
            attention: None,
            routing: None,
            expert: None,
            normalization: None,
            hyper_connection: None,
            stream_collapse: None,
        }
    }

    #[must_use]
    pub const fn with_routed_weights(
        kind: OperationKind,
        required_weight_groups: Vec<WeightGroupId>,
        candidates: Vec<WeightGroupId>,
        max_active: usize,
    ) -> Self {
        Self {
            kind,
            required_weight_groups,
            routed_weight_groups: Some(RoutedWeightGroups {
                candidates,
                max_active,
            }),
            attention: None,
            routing: None,
            expert: None,
            normalization: None,
            hyper_connection: None,
            stream_collapse: None,
        }
    }

    #[must_use]
    pub const fn kind(&self) -> &OperationKind {
        &self.kind
    }

    #[must_use]
    pub fn with_attention(
        layer: u32,
        group: WeightGroupId,
        attention: crate::AttentionPlan,
    ) -> Self {
        Self {
            kind: OperationKind::Attention { layer },
            required_weight_groups: vec![group],
            routed_weight_groups: None,
            attention: Some(attention),
            routing: None,
            expert: None,
            normalization: None,
            hyper_connection: None,
            stream_collapse: None,
        }
    }
    #[must_use]
    pub const fn attention(&self) -> Option<crate::AttentionPlan> {
        self.attention
    }
    #[must_use]
    pub fn with_routing(layer: u32, group: WeightGroupId, routing: crate::RoutingPlan) -> Self {
        Self {
            kind: OperationKind::Routing { layer },
            required_weight_groups: vec![group],
            routed_weight_groups: None,
            attention: None,
            routing: Some(routing),
            expert: None,
            normalization: None,
            hyper_connection: None,
            stream_collapse: None,
        }
    }
    #[must_use]
    pub const fn routing(&self) -> Option<&crate::RoutingPlan> {
        self.routing.as_ref()
    }
    #[must_use]
    pub const fn with_expert_execution(mut self, expert: crate::ExpertPlan) -> Self {
        self.expert = Some(expert);
        self
    }
    #[must_use]
    pub const fn expert_execution(&self) -> Option<crate::ExpertPlan> {
        self.expert
    }
    #[must_use]
    pub fn with_normalization(
        group: WeightGroupId,
        normalization: crate::NormalizationPlan,
    ) -> Self {
        Self {
            kind: OperationKind::FinalNormalization,
            required_weight_groups: vec![group],
            routed_weight_groups: None,
            attention: None,
            routing: None,
            expert: None,
            normalization: Some(normalization),
            hyper_connection: None,
            stream_collapse: None,
        }
    }
    #[must_use]
    pub const fn normalization(&self) -> Option<crate::NormalizationPlan> {
        self.normalization
    }
    #[must_use]
    pub fn with_stream_mix(
        layer: u32,
        site: crate::HyperConnectionSite,
        group: WeightGroupId,
        plan: crate::HyperConnectionPlan,
    ) -> Self {
        Self {
            kind: OperationKind::StreamMix { layer, site },
            required_weight_groups: vec![group],
            routed_weight_groups: None,
            attention: None,
            routing: None,
            expert: None,
            normalization: None,
            hyper_connection: Some(plan),
            stream_collapse: None,
        }
    }
    #[must_use]
    pub const fn with_stream_combine(
        layer: u32,
        site: crate::HyperConnectionSite,
        plan: crate::HyperConnectionPlan,
    ) -> Self {
        Self {
            kind: OperationKind::StreamCombine { layer, site },
            required_weight_groups: Vec::new(),
            routed_weight_groups: None,
            attention: None,
            routing: None,
            expert: None,
            normalization: None,
            hyper_connection: Some(plan),
            stream_collapse: None,
        }
    }
    #[must_use]
    pub fn with_stream_collapse(group: WeightGroupId, plan: crate::StreamCollapsePlan) -> Self {
        Self {
            kind: OperationKind::StreamCollapse,
            required_weight_groups: vec![group],
            routed_weight_groups: None,
            attention: None,
            routing: None,
            expert: None,
            normalization: None,
            hyper_connection: None,
            stream_collapse: Some(plan),
        }
    }
    #[must_use]
    pub const fn hyper_connection(&self) -> Option<crate::HyperConnectionPlan> {
        self.hyper_connection
    }
    #[must_use]
    pub const fn stream_collapse(&self) -> Option<crate::StreamCollapsePlan> {
        self.stream_collapse
    }
    #[must_use]
    pub fn required_weight_groups(&self) -> impl ExactSizeIterator<Item = WeightGroupId> + '_ {
        self.required_weight_groups.iter().copied()
    }
    #[must_use]
    pub const fn routed_weight_groups(&self) -> Option<&RoutedWeightGroups> {
        self.routed_weight_groups.as_ref()
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RoutedWeightGroups {
    candidates: Vec<WeightGroupId>,
    max_active: usize,
}

impl RoutedWeightGroups {
    #[must_use]
    pub fn candidates(&self) -> impl ExactSizeIterator<Item = WeightGroupId> + '_ {
        self.candidates.iter().copied()
    }

    #[must_use]
    pub const fn max_active(&self) -> usize {
        self.max_active
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PlanExclusionReason {
    UnsupportedExecutionScope,
}

#[derive(Debug, Eq, PartialEq)]
pub struct PlanExclusion {
    namespace_prefix: String,
    tensor_count: usize,
    reason: PlanExclusionReason,
}

impl PlanExclusion {
    #[must_use]
    pub fn new(
        namespace_prefix: impl Into<String>,
        tensor_count: usize,
        reason: PlanExclusionReason,
    ) -> Self {
        Self {
            namespace_prefix: namespace_prefix.into(),
            tensor_count,
            reason,
        }
    }

    #[must_use]
    pub fn namespace_prefix(&self) -> &str {
        &self.namespace_prefix
    }

    #[must_use]
    pub const fn tensor_count(&self) -> usize {
        self.tensor_count
    }

    #[must_use]
    pub const fn reason(&self) -> PlanExclusionReason {
        self.reason
    }
}

#[derive(Debug)]
pub struct ModelPlan {
    name: String,
    tensors: BTreeMap<TensorId, TensorSpec>,
    weight_groups: BTreeMap<WeightGroupId, WeightGroup>,
    operations: Vec<Operation>,
    exclusions: Vec<PlanExclusion>,
    quantized_input_policy: crate::QuantizedInputPolicy,
    residual_streams: crate::ResidualStreams,
}

impl ModelPlan {
    pub fn new(
        name: impl Into<String>,
        tensors: Vec<TensorSpec>,
        weight_groups: Vec<WeightGroup>,
        operations: Vec<Operation>,
    ) -> Result<Self, PlanError> {
        Self::new_with_exclusions(name, tensors, weight_groups, operations, Vec::new())
    }

    pub fn new_with_exclusions(
        name: impl Into<String>,
        tensors: Vec<TensorSpec>,
        weight_groups: Vec<WeightGroup>,
        operations: Vec<Operation>,
        exclusions: Vec<PlanExclusion>,
    ) -> Result<Self, PlanError> {
        let mut indexed_tensors: BTreeMap<TensorId, TensorSpec> = BTreeMap::new();
        let mut tensor_names = BTreeSet::new();
        for tensor in tensors {
            let id = tensor.id();
            if !tensor_names.insert(tensor.name().to_owned()) {
                return Err(PlanError::DuplicateTensorName {
                    name: tensor.name().to_owned(),
                });
            }
            if let Some(first) = indexed_tensors.get(&id) {
                if first.name() == tensor.name() {
                    return Err(PlanError::DuplicateTensor { id });
                }
                return Err(PlanError::TensorIdCollision {
                    id,
                    first_name: first.name().to_owned(),
                    second_name: tensor.name().to_owned(),
                });
            }
            indexed_tensors.insert(id, tensor);
        }
        for tensor in indexed_tensors.values() {
            match validate_packed_layout(tensor) {
                Ok(()) => {}
                Err(error) => return Err(error),
            }
            match validate_quantization(tensor, &indexed_tensors) {
                Ok(()) => {}
                Err(error) => return Err(error),
            }
        }
        let mut indexed_groups = BTreeMap::new();
        for group in weight_groups {
            let group_id = group.id();
            for tensor in group.tensors() {
                if !indexed_tensors.contains_key(&tensor) {
                    return Err(PlanError::UnknownTensor {
                        group: group_id,
                        tensor,
                    });
                }
            }
            match group.kind() {
                WeightGroupKind::Expert { .. } => {
                    match validate_expert_roles(&group, &indexed_tensors) {
                        Ok(()) => {}
                        Err(error) => return Err(error),
                    }
                }
                WeightGroupKind::Embedding
                | WeightGroupKind::Attention { .. }
                | WeightGroupKind::Router { .. }
                | WeightGroupKind::SharedExpert { .. }
                | WeightGroupKind::FeedForwardAuxiliary { .. }
                | WeightGroupKind::HyperConnection { .. }
                | WeightGroupKind::StreamCollapse
                | WeightGroupKind::Normalization
                | WeightGroupKind::LanguageModelHead => {}
            }
            if indexed_groups.insert(group_id, group).is_some() {
                return Err(PlanError::DuplicateWeightGroup { id: group_id });
            }
        }
        for (operation_index, operation) in operations.iter().enumerate() {
            if let Some(crate::RoutingPlan::Dense(metadata)) = operation.routing() {
                match validate_dense_routing(
                    operation,
                    metadata,
                    &operations,
                    &indexed_groups,
                    &indexed_tensors,
                ) {
                    Ok(()) => {}
                    Err(source) => {
                        return Err(PlanError::Routing {
                            operation: operation_index,
                            source,
                        });
                    }
                }
            }
            let scored_router = match operation.routing() {
                Some(crate::RoutingPlan::Scored(metadata)) => Some(ScoredRouter {
                    hidden: metadata.hidden_size(),
                    candidates: metadata.candidates(),
                    top_k: metadata.top_k(),
                    selection_bias: metadata.selection_bias(),
                    vocabulary: None,
                }),
                Some(crate::RoutingPlan::Hashed(metadata)) => Some(ScoredRouter {
                    hidden: metadata.hidden_size(),
                    candidates: metadata.candidates(),
                    top_k: metadata.top_k(),
                    selection_bias: false,
                    vocabulary: Some(metadata.vocabulary()),
                }),
                _ => None,
            };
            if let Some(router) = scored_router {
                match validate_scored_routing(
                    operation,
                    &router,
                    &operations,
                    &indexed_groups,
                    &indexed_tensors,
                ) {
                    Ok(()) => {}
                    Err(source) => {
                        return Err(PlanError::Routing {
                            operation: operation_index,
                            source,
                        });
                    }
                }
            }
            if let Some(crate::AttentionPlan::DensePrefix(metadata)) = operation.attention() {
                match validate_dense_attention(
                    operation,
                    metadata,
                    &indexed_groups,
                    &indexed_tensors,
                ) {
                    Ok(()) => {}
                    Err(source) => {
                        return Err(PlanError::Attention {
                            operation: operation_index,
                            source,
                        });
                    }
                }
            }
            if let Some(crate::AttentionPlan::LatentSink(metadata)) = operation.attention() {
                match validate_latent_attention(
                    operation,
                    metadata,
                    &indexed_groups,
                    &indexed_tensors,
                ) {
                    Ok(()) => {}
                    Err(source) => {
                        return Err(PlanError::Attention {
                            operation: operation_index,
                            source,
                        });
                    }
                }
            }
            if let Some(expert) = operation.expert_execution() {
                match validate_expert_operation(
                    operation,
                    expert,
                    &indexed_groups,
                    &indexed_tensors,
                ) {
                    Ok(()) => {}
                    Err(source) => {
                        return Err(PlanError::Expert {
                            operation: operation_index,
                            source,
                        });
                    }
                }
            }
            if let Some(crate::NormalizationPlan::Rms(metadata)) = operation.normalization() {
                match validate_rms_normalization(
                    operation,
                    metadata,
                    &indexed_groups,
                    &indexed_tensors,
                ) {
                    Ok(()) => {}
                    Err(source) => {
                        return Err(PlanError::Normalization {
                            operation: operation_index,
                            source,
                        });
                    }
                }
            }
            match validate_stream_operation(
                operation_index,
                operation,
                &operations,
                &indexed_groups,
                &indexed_tensors,
            ) {
                Ok(()) => {}
                Err(source) => {
                    return Err(PlanError::HyperConnection {
                        operation: operation_index,
                        source,
                    });
                }
            }
            let mut referenced = BTreeSet::new();
            for group in operation.required_weight_groups() {
                let weight_group = match indexed_groups.get(&group) {
                    Some(value) => value,
                    None => {
                        return Err(PlanError::UnknownWeightGroup {
                            operation: operation_index,
                            group,
                        });
                    }
                };
                if matches!(weight_group.kind(), WeightGroupKind::Expert { .. }) {
                    return Err(PlanError::ExpertGroupRequiredUnconditionally {
                        operation: operation_index,
                        group,
                    });
                }
                if !referenced.insert(group) {
                    return Err(PlanError::DuplicateOperationWeightGroup {
                        operation: operation_index,
                        group,
                    });
                }
            }
            let routed = operation.routed_weight_groups();
            match (operation.kind(), routed) {
                (OperationKind::SparseExperts { .. }, None) => {
                    return Err(PlanError::MissingRoutedWeightGroups {
                        operation: operation_index,
                    });
                }
                (OperationKind::SparseExperts { .. }, Some(_)) => {}
                (
                    OperationKind::Embedding
                    | OperationKind::Attention { .. }
                    | OperationKind::Routing { .. }
                    | OperationKind::Residual { .. }
                    | OperationKind::FinalNormalization
                    | OperationKind::LanguageModelHead
                    | OperationKind::StreamMix { .. }
                    | OperationKind::StreamCombine { .. }
                    | OperationKind::StreamCollapse,
                    Some(_),
                ) => {
                    return Err(PlanError::UnexpectedRoutedWeightGroups {
                        operation: operation_index,
                    });
                }
                (
                    OperationKind::Embedding
                    | OperationKind::Attention { .. }
                    | OperationKind::Routing { .. }
                    | OperationKind::Residual { .. }
                    | OperationKind::FinalNormalization
                    | OperationKind::LanguageModelHead
                    | OperationKind::StreamMix { .. }
                    | OperationKind::StreamCombine { .. }
                    | OperationKind::StreamCollapse,
                    None,
                ) => {}
            }
            if let Some(routed) = routed {
                let candidate_count = routed.candidates().len();
                if candidate_count == 0 {
                    return Err(PlanError::EmptyRoutedCandidates {
                        operation: operation_index,
                    });
                }
                if routed.max_active() == 0 || routed.max_active() > candidate_count {
                    return Err(PlanError::InvalidRoutedLimit {
                        operation: operation_index,
                        max_active: routed.max_active(),
                        candidates: candidate_count,
                    });
                }
                let mut previous_expert: Option<u32> = None;
                for group in routed.candidates() {
                    let weight_group = match indexed_groups.get(&group) {
                        Some(value) => value,
                        None => {
                            return Err(PlanError::UnknownWeightGroup {
                                operation: operation_index,
                                group,
                            });
                        }
                    };
                    let expert = match weight_group.kind() {
                        WeightGroupKind::Expert { expert, .. } => *expert,
                        _ => {
                            return Err(PlanError::NonExpertRoutedCandidate {
                                operation: operation_index,
                                group,
                            });
                        }
                    };
                    // Expert outputs are summed in candidate order, so the order
                    // must be the ascending expert index.
                    if let Some(previous) = previous_expert
                        && expert <= previous
                    {
                        return Err(PlanError::UnorderedRoutedCandidates {
                            operation: operation_index,
                            group,
                            expert,
                            previous,
                        });
                    }
                    previous_expert = Some(expert);
                    if !referenced.insert(group) {
                        return Err(PlanError::DuplicateOperationWeightGroup {
                            operation: operation_index,
                            group,
                        });
                    }
                }
            }
        }
        Ok(Self {
            name: name.into(),
            tensors: indexed_tensors,
            weight_groups: indexed_groups,
            operations,
            exclusions,
            quantized_input_policy: crate::QuantizedInputPolicy::NoneF32,
            residual_streams: crate::ResidualStreams::SINGLE,
        })
    }

    #[must_use]
    pub const fn with_quantized_input_policy(
        mut self,
        policy: crate::QuantizedInputPolicy,
    ) -> Self {
        self.quantized_input_policy = policy;
        self
    }

    #[must_use]
    pub const fn quantized_input_policy(&self) -> crate::QuantizedInputPolicy {
        self.quantized_input_policy
    }

    #[must_use]
    pub const fn with_residual_streams(mut self, streams: crate::ResidualStreams) -> Self {
        self.residual_streams = streams;
        self
    }

    #[must_use]
    pub const fn residual_streams(&self) -> crate::ResidualStreams {
        self.residual_streams
    }

    /// Checks that every hyper-connection operation carries exactly the declared
    /// number of residual streams. Residual streams are declared after plan
    /// construction, so this cannot run inside `ModelPlan::new`.
    pub fn validate_stream_topology(&self) -> Result<(), PlanError> {
        let declared = self.residual_streams.get();
        for (operation, entry) in self.operations.iter().enumerate() {
            let plan_streams = match (entry.hyper_connection(), entry.stream_collapse()) {
                (Some(plan), _) => plan.streams(),
                (None, Some(plan)) => plan.streams(),
                (None, None) => continue,
            };
            if plan_streams != declared {
                return Err(PlanError::HyperConnection {
                    operation,
                    source: crate::HyperConnectionPlanError::StreamTopology {
                        plan: plan_streams,
                        declared,
                    },
                });
            }
        }
        Ok(())
    }

    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }
    #[must_use]
    pub fn tensors(&self) -> impl ExactSizeIterator<Item = &TensorSpec> {
        self.tensors.values()
    }
    #[must_use]
    pub fn tensor(&self, id: TensorId) -> Option<&TensorSpec> {
        self.tensors.get(&id)
    }
    #[must_use]
    pub fn weight_groups(&self) -> impl ExactSizeIterator<Item = &WeightGroup> {
        self.weight_groups.values()
    }
    #[must_use]
    pub fn weight_group(&self, id: WeightGroupId) -> Option<&WeightGroup> {
        self.weight_groups.get(&id)
    }
    #[must_use]
    pub fn operations(&self) -> &[Operation] {
        &self.operations
    }
    #[must_use]
    pub fn exclusions(&self) -> &[PlanExclusion] {
        &self.exclusions
    }
}

fn validate_stream_operation(
    operation_index: usize,
    operation: &Operation,
    operations: &[Operation],
    groups: &BTreeMap<WeightGroupId, WeightGroup>,
    tensors: &BTreeMap<TensorId, TensorSpec>,
) -> Result<(), crate::HyperConnectionPlanError> {
    use crate::HyperConnectionPlanError as Error;
    let single_group = || -> Result<&WeightGroup, Error> {
        if operation.routed_weight_groups().is_some() {
            return Err(Error::Contract);
        }
        let mut required = operation.required_weight_groups();
        match required.next().and_then(|id| groups.get(&id)) {
            Some(group) if required.next().is_none() => Ok(group),
            _ => Err(Error::Contract),
        }
    };
    match operation.kind() {
        OperationKind::StreamMix { layer, site } => {
            let plan = match operation.hyper_connection() {
                Some(value) => value,
                None => return Err(Error::Contract),
            };
            if plan.streams() < 2 {
                return Err(Error::SingleStream);
            }
            let group = match single_group() {
                Ok(value) => value,
                Err(error) => return Err(error),
            };
            plan.validate_group(*layer, *site, group, tensors)
        }
        OperationKind::StreamCombine { layer, site } => {
            let plan = match operation.hyper_connection() {
                Some(value) => value,
                None => return Err(Error::Contract),
            };
            if plan.streams() < 2 {
                return Err(Error::SingleStream);
            }
            if operation.required_weight_groups().len() != 0
                || operation.routed_weight_groups().is_some()
            {
                return Err(Error::Contract);
            }
            let mix = operations[..operation_index].iter().find(|candidate| {
                candidate.kind()
                    == &(OperationKind::StreamMix {
                        layer: *layer,
                        site: *site,
                    })
            });
            match mix.and_then(Operation::hyper_connection) {
                Some(mix_plan)
                    if mix_plan.streams() == plan.streams()
                        && mix_plan.hidden() == plan.hidden() =>
                {
                    Ok(())
                }
                _ => Err(Error::Contract),
            }
        }
        OperationKind::StreamCollapse => {
            let plan = match operation.stream_collapse() {
                Some(value) => value,
                None => return Err(Error::Contract),
            };
            if plan.streams() < 2 {
                return Err(Error::SingleStream);
            }
            let group = match single_group() {
                Ok(value) => value,
                Err(error) => return Err(error),
            };
            plan.validate_group(group, tensors)
        }
        OperationKind::Embedding
        | OperationKind::Attention { .. }
        | OperationKind::Routing { .. }
        | OperationKind::SparseExperts { .. }
        | OperationKind::Residual { .. }
        | OperationKind::FinalNormalization
        | OperationKind::LanguageModelHead => Ok(()),
    }
}

fn validate_dense_routing(
    operation: &Operation,
    metadata: &crate::DenseRoutingPlan,
    operations: &[Operation],
    groups: &BTreeMap<WeightGroupId, WeightGroup>,
    tensors: &BTreeMap<TensorId, TensorSpec>,
) -> Result<(), crate::RoutingError> {
    let invalid = crate::RoutingError::PlanContract;
    let layer = match operation.kind() {
        OperationKind::Routing { layer } => *layer,
        _ => return Err(invalid),
    };
    let mut required = operation.required_weight_groups();
    let group = match required.next().and_then(|id| groups.get(&id)) {
        Some(g) if required.next().is_none() && g.kind() == &WeightGroupKind::Router { layer } => g,
        _ => return Err(invalid),
    };
    let mut members = group.members();
    let member = match members.next() {
        Some(m) if members.next().is_none() && m.role() == TensorRole::Weight => m,
        _ => return Err(invalid),
    };
    let tensor = match tensors.get(&member.tensor()) {
        Some(t) => t,
        None => return Err(invalid),
    };
    if tensor.shape() != [metadata.candidates().len() as u64, metadata.hidden_size()]
        || !matches!(tensor.stored_dtype(), StoredDType::F32 | StoredDType::Bf16)
        || tensor.quantization().is_some()
        || tensor.packed_layout().is_some()
    {
        return Err(invalid);
    }
    validate_routing_consumer(
        layer,
        metadata.hidden_size(),
        metadata.candidates(),
        metadata.top_k(),
        |source| {
            source != crate::RoutingWeightSource::Normalized
                || metadata.normalization() == crate::RoutingNormalization::SelectedSoftmax
        },
        operations,
        groups,
    )
}

struct ScoredRouter<'a> {
    hidden: u64,
    candidates: &'a [WeightGroupId],
    top_k: usize,
    selection_bias: bool,
    vocabulary: Option<u64>,
}

fn validate_scored_routing(
    operation: &Operation,
    router: &ScoredRouter<'_>,
    operations: &[Operation],
    groups: &BTreeMap<WeightGroupId, WeightGroup>,
    tensors: &BTreeMap<TensorId, TensorSpec>,
) -> Result<(), crate::RoutingError> {
    use crate::RoutingError;
    let layer = match operation.kind() {
        OperationKind::Routing { layer } => *layer,
        _ => return Err(RoutingError::PlanContract),
    };
    let mut required = operation.required_weight_groups();
    let group = match required.next().and_then(|id| groups.get(&id)) {
        Some(g)
            if required.next().is_none()
                && operation.routed_weight_groups().is_none()
                && g.kind() == &WeightGroupKind::Router { layer } =>
        {
            g
        }
        _ => return Err(RoutingError::PlanContract),
    };
    let mut weight = None;
    let mut bias = None;
    let mut table = None;
    for member in group.members() {
        let (slot, allowed) = match member.role() {
            TensorRole::Weight => (&mut weight, true),
            TensorRole::RouterSelectionBias => (&mut bias, router.selection_bias),
            TensorRole::RouterHashTable => (&mut table, router.vocabulary.is_some()),
            role => return Err(RoutingError::RouterTensorRole { role }),
        };
        if !allowed || slot.replace(member.tensor()).is_some() {
            return Err(RoutingError::RouterTensorRole {
                role: member.role(),
            });
        }
    }
    let experts = router.candidates.len() as u64;
    let check = |role: TensorRole,
                 id: Option<TensorId>,
                 shape: &[u64],
                 dtypes: &[StoredDType]|
     -> Result<(), RoutingError> {
        let tensor = match id.and_then(|id| tensors.get(&id)) {
            Some(t) => t,
            None => return Err(RoutingError::RouterTensorRole { role }),
        };
        if tensor.shape() != shape
            || tensor.quantization().is_some()
            || tensor.packed_layout().is_some()
        {
            return Err(RoutingError::RouterTensorShape { role });
        }
        if !dtypes.contains(&tensor.stored_dtype()) {
            return Err(RoutingError::RouterTensorDType {
                role,
                dtype: tensor.stored_dtype(),
            });
        }
        Ok(())
    };
    match check(
        TensorRole::Weight,
        weight,
        &[experts, router.hidden],
        &[StoredDType::F32, StoredDType::Bf16],
    ) {
        Ok(()) => {}
        Err(error) => return Err(error),
    }
    if router.selection_bias {
        match check(
            TensorRole::RouterSelectionBias,
            bias,
            &[experts],
            &[StoredDType::F32],
        ) {
            Ok(()) => {}
            Err(error) => return Err(error),
        }
    }
    if let Some(vocabulary) = router.vocabulary {
        match check(
            TensorRole::RouterHashTable,
            table,
            &[vocabulary, router.top_k as u64],
            &[StoredDType::I64],
        ) {
            Ok(()) => {}
            Err(error) => return Err(error),
        }
    }
    validate_routing_consumer(
        layer,
        router.hidden,
        router.candidates,
        router.top_k,
        |source| source == crate::RoutingWeightSource::Normalized,
        operations,
        groups,
    )
}

fn validate_routing_consumer(
    layer: u32,
    hidden: u64,
    candidates: &[WeightGroupId],
    top_k: usize,
    weight_source_ok: impl Fn(crate::RoutingWeightSource) -> bool,
    operations: &[Operation],
    groups: &BTreeMap<WeightGroupId, WeightGroup>,
) -> Result<(), crate::RoutingError> {
    let invalid = crate::RoutingError::PlanContract;
    let mut consumers = operations
        .iter()
        .filter(|o| o.kind() == &OperationKind::SparseExperts { layer });
    let consumer = match consumers.next() {
        Some(v) if consumers.next().is_none() => v,
        _ => return Err(invalid),
    };
    let routed = match consumer.routed_weight_groups() {
        Some(v) => v,
        None => return Err(invalid),
    };
    if let Some(expert) = consumer.expert_execution()
        && (expert.hidden_size() != hidden || !weight_source_ok(expert.weight_source()))
    {
        return Err(invalid);
    }
    if routed.max_active() != top_k || !routed.candidates().eq(candidates.iter().copied()) {
        return Err(invalid);
    }
    for id in candidates {
        match groups.get(id) {
            Some(g) if matches!(g.kind(),WeightGroupKind::Expert{layer:actual,..}if *actual==layer) =>
                {}
            _ => return Err(invalid),
        }
    }
    Ok(())
}

fn validate_dense_attention(
    operation: &Operation,
    metadata: crate::DenseAttentionPlan,
    groups: &BTreeMap<WeightGroupId, WeightGroup>,
    tensors: &BTreeMap<TensorId, TensorSpec>,
) -> Result<(), crate::AttentionPlanError> {
    use crate::AttentionPlanError;
    let layer = match operation.kind() {
        OperationKind::Attention { layer } => *layer,
        _ => return Err(AttentionPlanError::WeightGroup),
    };
    let group = match operation
        .required_weight_groups()
        .next()
        .and_then(|id| groups.get(&id))
    {
        Some(g) if g.kind() == &WeightGroupKind::Attention { layer } => g,
        _ => return Err(AttentionPlanError::WeightGroup),
    };
    if group.members().len() != 5 {
        return Err(AttentionPlanError::RoleCount);
    }
    let mut identities = BTreeSet::new();
    for role in crate::DENSE_ATTENTION_ROLES {
        let mut members = group.members().filter(|m| m.role() == role);
        let member = match members.next() {
            Some(m) if members.next().is_none() => m,
            _ => return Err(AttentionPlanError::TensorRole { role }),
        };
        if !identities.insert(member.tensor()) {
            return Err(AttentionPlanError::TensorRole { role });
        }
        let tensor = match tensors.get(&member.tensor()) {
            Some(t) => t,
            None => return Err(AttentionPlanError::TensorShape { role }),
        };
        let shape = if role == TensorRole::Normalization {
            vec![metadata.hidden_size()]
        } else {
            vec![metadata.hidden_size(), metadata.hidden_size()]
        };
        if tensor.shape() != shape
            || tensor.quantization().is_some()
            || tensor.packed_layout().is_some()
        {
            return Err(AttentionPlanError::TensorShape { role });
        }
        if !matches!(tensor.stored_dtype(), StoredDType::F32 | StoredDType::Bf16) {
            return Err(AttentionPlanError::TensorDType {
                role,
                dtype: tensor.stored_dtype(),
            });
        }
    }
    Ok(())
}

fn validate_latent_attention(
    operation: &Operation,
    metadata: crate::LatentSinkAttentionPlan,
    groups: &BTreeMap<WeightGroupId, WeightGroup>,
    tensors: &BTreeMap<TensorId, TensorSpec>,
) -> Result<(), crate::AttentionPlanError> {
    use crate::AttentionPlanError;
    let layer = match operation.kind() {
        OperationKind::Attention { layer } => *layer,
        _ => return Err(AttentionPlanError::LatentWeightGroup),
    };
    if operation.routed_weight_groups().is_some() {
        return Err(AttentionPlanError::LatentWeightGroup);
    }
    let mut required = operation.required_weight_groups();
    let group = match required.next().and_then(|id| groups.get(&id)) {
        Some(g) if required.next().is_none() => g,
        _ => return Err(AttentionPlanError::LatentWeightGroup),
    };
    metadata.validate_group(layer, group, tensors)
}

fn validate_packed_layout(tensor: &TensorSpec) -> Result<(), PlanError> {
    let layout = match tensor.packed_layout() {
        Some(value) => value,
        None => return Ok(()),
    };
    if layout.logical_element_kind() != LogicalElementKind::Float4E2M1 {
        return Err(PlanError::InvalidPackedLogicalElementKind {
            tensor: tensor.id(),
            logical_element_kind: layout.logical_element_kind(),
        });
    }
    if tensor.stored_dtype() != StoredDType::I8 {
        return Err(PlanError::InvalidPackedStorageDType {
            tensor: tensor.id(),
            stored_dtype: tensor.stored_dtype(),
        });
    }
    if tensor.shape().len() != layout.logical_shape().len() {
        return Err(PlanError::PackedRankMismatch {
            tensor: tensor.id(),
            stored_rank: tensor.shape().len(),
            logical_rank: layout.logical_shape().len(),
        });
    }
    if layout.packed_axis() >= tensor.shape().len() {
        return Err(PlanError::PackedAxisOutOfBounds {
            tensor: tensor.id(),
            axis: layout.packed_axis(),
            rank: tensor.shape().len(),
        });
    }
    if layout.elements_per_storage_element() != 2 {
        return Err(PlanError::InvalidPackedElementCount {
            tensor: tensor.id(),
            expected: 2,
            actual: layout.elements_per_storage_element(),
        });
    }
    for (axis, (stored_dimension, logical_dimension)) in tensor
        .shape()
        .iter()
        .copied()
        .zip(layout.logical_shape().iter().copied())
        .enumerate()
    {
        let expected_logical_dimension = if axis == layout.packed_axis() {
            match stored_dimension.checked_mul(u64::from(layout.elements_per_storage_element())) {
                Some(value) => value,
                None => {
                    return Err(PlanError::PackedShapeOverflow {
                        tensor: tensor.id(),
                        axis,
                    });
                }
            }
        } else {
            stored_dimension
        };
        if logical_dimension != expected_logical_dimension {
            return Err(PlanError::PackedShapeMismatch {
                tensor: tensor.id(),
                axis,
                stored_dimension,
                logical_dimension,
                expected_logical_dimension,
            });
        }
    }
    Ok(())
}

fn validate_quantization(
    tensor: &TensorSpec,
    tensors: &BTreeMap<TensorId, TensorSpec>,
) -> Result<(), PlanError> {
    let quantization = match tensor.quantization() {
        Some(value) => value,
        None => return Ok(()),
    };
    let scale_id = match quantization.scale() {
        Some(value) => value,
        None => return Ok(()),
    };
    let scale = match tensors.get(&scale_id) {
        Some(value) => value,
        None => {
            return Err(PlanError::UnknownQuantizationScale {
                tensor: tensor.id(),
                scale: scale_id,
            });
        }
    };
    let block_size = quantization.block_size();
    if tensor.logical_shape().len() != block_size.len() {
        return Err(PlanError::QuantizationRankMismatch {
            tensor: tensor.id(),
            logical_rank: tensor.logical_shape().len(),
            block_rank: block_size.len(),
        });
    }
    if scale.shape().len() != tensor.logical_shape().len() {
        return Err(PlanError::QuantizationScaleRankMismatch {
            tensor: tensor.id(),
            scale: scale_id,
            expected: tensor.logical_shape().len(),
            actual: scale.shape().len(),
        });
    }
    let mut expected = Vec::with_capacity(tensor.logical_shape().len());
    for (axis, (dimension, block)) in tensor
        .logical_shape()
        .iter()
        .copied()
        .zip(block_size)
        .enumerate()
    {
        if block == 0 {
            return Err(PlanError::InvalidQuantizationBlockDimension {
                tensor: tensor.id(),
                axis,
            });
        }
        let block = u64::from(block);
        let quotient = dimension / block;
        let remainder = dimension % block;
        let blocks = if remainder == 0 {
            quotient
        } else {
            match quotient.checked_add(1) {
                Some(value) => value,
                None => {
                    return Err(PlanError::QuantizationShapeOverflow {
                        tensor: tensor.id(),
                        axis,
                    });
                }
            }
        };
        expected.push(blocks);
    }
    if scale.shape() != expected {
        return Err(PlanError::QuantizationScaleShapeMismatch {
            tensor: tensor.id(),
            scale: scale_id,
            expected,
            actual: scale.shape().to_vec(),
        });
    }
    Ok(())
}

fn validate_rms_normalization(
    operation: &Operation,
    metadata: crate::RmsNormalizationPlan,
    groups: &BTreeMap<WeightGroupId, WeightGroup>,
    tensors: &BTreeMap<TensorId, TensorSpec>,
) -> Result<(), crate::NormalizationPlanError> {
    if operation.kind() != &OperationKind::FinalNormalization {
        return Err(crate::NormalizationPlanError::Contract);
    }
    let mut required = operation.required_weight_groups();
    let group = match required.next().and_then(|id| groups.get(&id)) {
        Some(group)
            if required.next().is_none() && group.kind() == &WeightGroupKind::Normalization =>
        {
            group
        }
        _ => return Err(crate::NormalizationPlanError::Contract),
    };
    let mut members = group.members();
    let member = match members.next() {
        Some(member) if members.next().is_none() => member,
        _ => return Err(crate::NormalizationPlanError::Contract),
    };
    let tensor = match tensors.get(&member.tensor()) {
        Some(tensor) => tensor,
        None => return Err(crate::NormalizationPlanError::Contract),
    };
    metadata.validate_weight(member.role(), tensor)
}

fn validate_expert_operation(
    operation: &Operation,
    metadata: crate::ExpertPlan,
    groups: &BTreeMap<WeightGroupId, WeightGroup>,
    tensors: &BTreeMap<TensorId, TensorSpec>,
) -> Result<(), crate::ExpertPlanError> {
    let layer = match operation.kind() {
        OperationKind::SparseExperts { layer } => *layer,
        _ => return Err(crate::ExpertPlanError::Contract),
    };
    let routed = match operation.routed_weight_groups() {
        Some(v) => v,
        None => return Err(crate::ExpertPlanError::Contract),
    };
    for id in routed.candidates() {
        let group = match groups.get(&id) {
            Some(g) if matches!(g.kind(),WeightGroupKind::Expert{layer:l,..} if *l==layer) => g,
            _ => return Err(crate::ExpertPlanError::Contract),
        };
        for m in group.members() {
            let tensor = match tensors.get(&m.tensor()) {
                Some(t) => t,
                None => return Err(crate::ExpertPlanError::Contract),
            };
            match m.role() {
                TensorRole::ExpertGateWeight
                | TensorRole::ExpertUpWeight
                | TensorRole::ExpertDownWeight => {
                    match metadata.validate_projection(m.role(), tensor) {
                        Ok(()) => {}
                        Err(e) => return Err(e),
                    }
                }
                TensorRole::ExpertGateScale
                | TensorRole::ExpertUpScale
                | TensorRole::ExpertDownScale
                    if tensor.stored_dtype() == StoredDType::F8E8M0 => {}
                _ => return Err(crate::ExpertPlanError::Contract),
            }
        }
    }
    validate_shared_expert(operation, metadata, layer, groups, tensors)
}
fn validate_shared_expert(
    operation: &Operation,
    metadata: crate::ExpertPlan,
    layer: u32,
    groups: &BTreeMap<WeightGroupId, WeightGroup>,
    tensors: &BTreeMap<TensorId, TensorSpec>,
) -> Result<(), crate::ExpertPlanError> {
    let shared = match metadata.shared_group() {
        Some(value) => value,
        None => return Ok(()),
    };
    let group = match groups.get(&shared) {
        Some(g)
            if matches!(g.kind(), WeightGroupKind::SharedExpert { layer: l } if *l == layer)
                && operation.required_weight_groups().any(|id| id == shared) =>
        {
            g
        }
        _ => return Err(crate::ExpertPlanError::SharedGroup),
    };
    let mut roles = BTreeSet::new();
    let mut ids = BTreeSet::new();
    for member in group.members() {
        let known = matches!(
            member.role(),
            TensorRole::ExpertGateWeight
                | TensorRole::ExpertGateScale
                | TensorRole::ExpertUpWeight
                | TensorRole::ExpertUpScale
                | TensorRole::ExpertDownWeight
                | TensorRole::ExpertDownScale
        );
        if !known || !roles.insert(member.role()) || !ids.insert(member.tensor()) {
            return Err(crate::ExpertPlanError::SharedProjection);
        }
    }
    let mut used = 0;
    for (weight_role, scale_role) in [
        (TensorRole::ExpertGateWeight, TensorRole::ExpertGateScale),
        (TensorRole::ExpertUpWeight, TensorRole::ExpertUpScale),
        (TensorRole::ExpertDownWeight, TensorRole::ExpertDownScale),
    ] {
        let find = |role: TensorRole| {
            group
                .members()
                .find(|member| member.role() == role)
                .and_then(|member| tensors.get(&member.tensor()))
        };
        let weight = match find(weight_role) {
            Some(value) => value,
            None => return Err(crate::ExpertPlanError::SharedProjection),
        };
        let scale = find(scale_role);
        match metadata.validate_shared_projection(weight_role, weight, scale) {
            Ok(()) => {}
            Err(error) => return Err(error),
        }
        used += 1 + usize::from(scale.is_some());
    }
    if used != group.members().len() {
        return Err(crate::ExpertPlanError::SharedProjection);
    }
    Ok(())
}
fn validate_expert_roles(
    group: &WeightGroup,
    tensors: &BTreeMap<TensorId, TensorSpec>,
) -> Result<(), PlanError> {
    let mut roles = BTreeSet::new();
    for member in group.members() {
        if !roles.insert(member.role()) {
            return Err(PlanError::DuplicateTensorRole {
                group: group.id(),
                role: member.role(),
            });
        }
    }
    for role in [
        TensorRole::ExpertGateWeight,
        TensorRole::ExpertUpWeight,
        TensorRole::ExpertDownWeight,
    ] {
        if !roles.contains(&role) {
            return Err(PlanError::MissingExpertTensorRole {
                group: group.id(),
                role,
            });
        }
    }
    for (weight_role, scale_role) in [
        (TensorRole::ExpertGateWeight, TensorRole::ExpertGateScale),
        (TensorRole::ExpertUpWeight, TensorRole::ExpertUpScale),
        (TensorRole::ExpertDownWeight, TensorRole::ExpertDownScale),
    ] {
        let weight_id = match group.members().find_map(|member| {
            if member.role() == weight_role {
                Some(member.tensor())
            } else {
                None
            }
        }) {
            Some(value) => value,
            None => {
                return Err(PlanError::MissingExpertTensorRole {
                    group: group.id(),
                    role: weight_role,
                });
            }
        };
        let scale_id = match tensors.get(&weight_id).and_then(TensorSpec::quantization) {
            Some(quantization) => quantization.scale(),
            None => None,
        };
        if let Some(expected) = scale_id {
            let actual = match group.members().find_map(|member| {
                if member.role() == scale_role {
                    Some(member.tensor())
                } else {
                    None
                }
            }) {
                Some(value) => value,
                None => {
                    return Err(PlanError::MissingExpertTensorRole {
                        group: group.id(),
                        role: scale_role,
                    });
                }
            };
            if actual != expected {
                return Err(PlanError::ExpertScaleRoleMismatch {
                    group: group.id(),
                    role: scale_role,
                    expected,
                    actual,
                });
            }
        }
    }
    Ok(())
}
