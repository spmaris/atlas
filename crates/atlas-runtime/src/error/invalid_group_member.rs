use super::*;

/// A weight-group member does not resolve against its plan tensor.
#[derive(Debug, Error)]
#[error("weight group {group:?} member of tensor {tensor:?} does not resolve")]
pub struct InvalidGroupMember {
    pub group: WeightGroupId,
    pub tensor: TensorId,
    #[source]
    pub source: atlas_core::MemberError,
}
