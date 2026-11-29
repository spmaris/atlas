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
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct WeightGroupMember {
    tensor: TensorId,
    role: TensorRole,
}

impl WeightGroupMember {
    #[must_use]
    pub const fn new(tensor: TensorId, role: TensorRole) -> Self {
        Self { tensor, role }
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
    Normalization,
    LanguageModelHead,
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
    #[must_use]
    pub fn tensors(&self) -> impl ExactSizeIterator<Item = TensorId> + '_ {
        self.members.iter().map(WeightGroupMember::tensor)
    }
    #[must_use]
    pub fn members(&self) -> impl ExactSizeIterator<Item = &WeightGroupMember> {
        self.members.iter()
    }
}
