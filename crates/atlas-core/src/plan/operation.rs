use crate::WeightGroupId;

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
    TokenMix {
        layer: u32,
    },
    NgramEmbedding {
        layer: u32,
    },
    /// Fuses the draft step's token embedding and trunk hidden state.
    DraftInput,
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
    low_rank_hyper_connection: Option<crate::LowRankHyperConnectionPlan>,
    token_mix: Option<crate::TokenMixPlan>,
    ngram: Option<crate::NgramEmbeddingPlan>,
    carried_collapse: Option<crate::CarriedCollapsePlan>,
    engram: Option<crate::EngramPlan>,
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
            low_rank_hyper_connection: None,
            token_mix: None,
            ngram: None,
            carried_collapse: None,
            engram: None,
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
            low_rank_hyper_connection: None,
            token_mix: None,
            ngram: None,
            carried_collapse: None,
            engram: None,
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
            low_rank_hyper_connection: None,
            token_mix: None,
            ngram: None,
            carried_collapse: None,
            engram: None,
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
            low_rank_hyper_connection: None,
            token_mix: None,
            ngram: None,
            carried_collapse: None,
            engram: None,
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
            low_rank_hyper_connection: None,
            token_mix: None,
            ngram: None,
            carried_collapse: None,
            engram: None,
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
            low_rank_hyper_connection: None,
            token_mix: None,
            ngram: None,
            carried_collapse: None,
            engram: None,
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
            low_rank_hyper_connection: None,
            token_mix: None,
            ngram: None,
            carried_collapse: None,
            engram: None,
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
            low_rank_hyper_connection: None,
            token_mix: None,
            ngram: None,
            carried_collapse: None,
            engram: None,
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
    pub fn with_token_mix(layer: u32, group: WeightGroupId, plan: crate::TokenMixPlan) -> Self {
        let mut operation = Self::new(OperationKind::TokenMix { layer }, vec![group]);
        operation.token_mix = Some(plan);
        operation
    }
    #[must_use]
    pub const fn token_mix(&self) -> Option<crate::TokenMixPlan> {
        self.token_mix
    }
    #[must_use]
    pub fn with_ngram_embedding(
        layer: u32,
        group: WeightGroupId,
        plan: crate::NgramEmbeddingPlan,
    ) -> Self {
        let mut operation = Self::new(OperationKind::NgramEmbedding { layer }, vec![group]);
        operation.ngram = Some(plan);
        operation
    }
    #[must_use]
    pub const fn ngram_embedding(&self) -> Option<&crate::NgramEmbeddingPlan> {
        self.ngram.as_ref()
    }
    /// The Engram form of an n-gram embedding.
    #[must_use]
    pub fn with_engram(layer: u32, group: WeightGroupId, plan: crate::EngramPlan) -> Self {
        let mut operation = Self::new(OperationKind::NgramEmbedding { layer }, vec![group]);
        operation.engram = Some(plan);
        operation
    }
    #[must_use]
    pub const fn engram(&self) -> Option<&crate::EngramPlan> {
        self.engram.as_ref()
    }
    /// A stream collapse from the mix the last sublayer carried out.
    #[must_use]
    pub fn with_carried_stream_collapse(plan: crate::CarriedCollapsePlan) -> Self {
        let mut operation = Self::new(OperationKind::StreamCollapse, Vec::new());
        operation.carried_collapse = Some(plan);
        operation
    }
    #[must_use]
    pub const fn carried_stream_collapse(&self) -> Option<crate::CarriedCollapsePlan> {
        self.carried_collapse
    }
    #[must_use]
    pub fn with_low_rank_stream_mix(
        layer: u32,
        site: crate::HyperConnectionSite,
        group: WeightGroupId,
        plan: crate::LowRankHyperConnectionPlan,
    ) -> Self {
        let mut operation = Self::new(OperationKind::StreamMix { layer, site }, vec![group]);
        operation.low_rank_hyper_connection = Some(plan);
        operation
    }
    #[must_use]
    pub fn with_low_rank_stream_combine(
        layer: u32,
        site: crate::HyperConnectionSite,
        plan: crate::LowRankHyperConnectionPlan,
    ) -> Self {
        let mut operation = Self::new(OperationKind::StreamCombine { layer, site }, Vec::new());
        operation.low_rank_hyper_connection = Some(plan);
        operation
    }
    #[must_use]
    pub fn with_low_rank_stream_collapse(
        group: WeightGroupId,
        plan: crate::LowRankHyperConnectionPlan,
    ) -> Self {
        let mut operation = Self::new(OperationKind::StreamCollapse, vec![group]);
        operation.low_rank_hyper_connection = Some(plan);
        operation
    }
    #[must_use]
    pub const fn low_rank_hyper_connection(&self) -> Option<crate::LowRankHyperConnectionPlan> {
        self.low_rank_hyper_connection
    }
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
