use crate::{TensorId, WeightGroupId};

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum TensorRole {
    AttentionQueryWeight,
    AttentionKeyWeight,
    AttentionValueWeight,
    AttentionOutputWeight,
    Weight,
    QuantizationScale,
    ExpertGateWeight,
    ExpertGateScale,
    ExpertUpWeight,
    ExpertUpScale,
    ExpertDownWeight,
    ExpertDownScale,
    Normalization,
    Auxiliary,
    AttentionSink,
    QueryDownWeight,
    QueryDownScale,
    QueryNormalization,
    QueryUpWeight,
    QueryUpScale,
    KeyValueWeight,
    KeyValueScale,
    KeyValueNormalization,
    OutputDownWeight,
    OutputDownScale,
    OutputUpWeight,
    OutputUpScale,
    CompressorPositionBias,
    CompressorKeyValueWeight,
    CompressorGateWeight,
    CompressorNormalization,
    IndexerQueryUpWeight,
    IndexerQueryUpScale,
    IndexerHeadWeight,
    IndexerCompressorPositionBias,
    IndexerCompressorKeyValueWeight,
    IndexerCompressorGateWeight,
    IndexerCompressorNormalization,
    RouterSelectionBias,
    RouterHashTable,
    AttentionGatedQueryWeight,
    AttentionQueryHeadNormalization,
    AttentionKeyHeadNormalization,
    IndexerQueryKeyWeight,
    IndexerQueryNormalization,
    IndexerKeyNormalization,
    LinearAttentionQkvWeight,
    LinearAttentionGateWeight,
    LinearAttentionBetaWeight,
    LinearAttentionDecayInputWeight,
    LinearAttentionConvWeight,
    LinearAttentionDecayLog,
    LinearAttentionDecayBias,
    LinearAttentionOutputNormalization,
    LinearAttentionOutputWeight,
    ExpertGateUpWeight,
    ExpertGateUpScale,
    ExpertGateUpTensorScale,
    ExpertDownTensorScale,
    SharedExpertGateWeight,
    HyperConnectionNormalization,
    HyperConnectionDownWeight,
    HyperConnectionUpWeight,
    HyperConnectionInjectWeight,
    NgramTable,
    NgramKeyProjectionWeight,
    NgramValueProjectionWeight,
    NgramConvWeight,
    NgramConvNormalization,
    NgramKeyNormalization,
    NgramQueryNormalization,
    NgramMultipliers,
    NgramHeadVocabularySizes,
    NgramHeadOffsets,
    /// One F32 scale per row of an I8 dense matrix.
    RowScale,
    DraftEmbeddingNormalization,
    DraftHiddenNormalization,
    DraftEmbeddingProjection,
    DraftHiddenProjection,
    /// Projects the unrotated compressed latent to an index key.
    IndexerKeyWeight,
    EngramKeyValueWeight,
    EngramKeyValueScale,
    EngramQueryWeight,
    EngramKeyWeight,
    /// The product of the query and the key weight, stored as one tensor.
    EngramGateWeight,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct WeightGroupMember {
    tensor: TensorId,
    role: TensorRole,
    leading_index: Option<u64>,
}

impl WeightGroupMember {
    #[must_use]
    pub const fn new(tensor: TensorId, role: TensorRole) -> Self {
        Self {
            tensor,
            role,
            leading_index: None,
        }
    }

    /// One index along the leading axis of `tensor`, with the leading axis
    /// removed from its shape (a fused `[experts, ..]` tensor member).
    #[must_use]
    pub const fn slice(tensor: TensorId, role: TensorRole, index: u64) -> Self {
        Self {
            tensor,
            role,
            leading_index: Some(index),
        }
    }

    #[must_use]
    pub const fn leading_index(&self) -> Option<u64> {
        self.leading_index
    }

    #[must_use]
    pub const fn tensor(&self) -> TensorId {
        self.tensor
    }

    #[must_use]
    pub const fn role(&self) -> TensorRole {
        self.role
    }
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum HyperConnectionSite {
    Attention,
    FeedForward,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum WeightGroupKind {
    Embedding,
    Attention {
        layer: u32,
    },
    Router {
        layer: u32,
    },
    Expert {
        layer: u32,
        expert: u32,
    },
    SharedExpert {
        layer: u32,
    },
    FeedForwardAuxiliary {
        layer: u32,
    },
    HyperConnection {
        layer: u32,
        site: HyperConnectionSite,
    },
    StreamCollapse,
    /// The stream collapse of the draft segment.
    DraftCollapse,
    /// The embedding/hidden norms and projections that fuse a draft step's inputs.
    DraftInput,
    Normalization,
    LanguageModelHead,
    /// A recurrent (linear-attention) token mixer of one layer.
    TokenMixer {
        layer: u32,
    },
    /// The small always-resident tensors of one layer's n-gram embedding
    /// (projections, convolution, norms, hashing buffers), not its table.
    NgramEmbedding {
        layer: u32,
    },
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct WeightGroup {
    id: WeightGroupId,
    kind: WeightGroupKind,
    members: Vec<WeightGroupMember>,
}

impl WeightGroup {
    #[must_use]
    pub const fn new(
        id: WeightGroupId,
        kind: WeightGroupKind,
        members: Vec<WeightGroupMember>,
    ) -> Self {
        Self { id, kind, members }
    }

    #[must_use]
    pub const fn id(&self) -> WeightGroupId {
        self.id
    }
    #[must_use]
    pub const fn kind(&self) -> &WeightGroupKind {
        &self.kind
    }
    pub fn tensors(&self) -> impl ExactSizeIterator<Item = TensorId> + '_ {
        self.members.iter().map(WeightGroupMember::tensor)
    }
    pub fn members(&self) -> impl ExactSizeIterator<Item = &WeightGroupMember> {
        self.members.iter()
    }
}
