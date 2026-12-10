use atlas_core::*;

pub fn bf16(id: u64, shape: &[u64]) -> TensorSpec {
    TensorSpec::new(
        TensorId::new(id),
        format!("t{id}"),
        shape.to_vec(),
        StoredDType::Bf16,
        None,
    )
}

pub fn i64(id: u64, shape: &[u64]) -> TensorSpec {
    TensorSpec::new(
        TensorId::new(id),
        format!("t{id}"),
        shape.to_vec(),
        StoredDType::I64,
        None,
    )
}

pub fn group(id: u64, kind: WeightGroupKind, roles: &[(TensorRole, u64)]) -> WeightGroup {
    WeightGroup::new(
        WeightGroupId::new(id),
        kind,
        roles
            .iter()
            .map(|(role, tensor)| WeightGroupMember::new(TensorId::new(*tensor), *role))
            .collect(),
    )
}

pub fn id(value: u64) -> WeightGroupId {
    WeightGroupId::new(value)
}
