use atlas_checkpoint::CheckpointIndex;
use atlas_core::{
    Fp8BlockEdge, LogicalElementKind, PackedElementOrder, PackedTensorLayout, QuantizationMetadata,
    StoredDType, TensorId, TensorRole, TensorSpec, WeightGroup, WeightGroupId, WeightGroupKind,
    WeightGroupMember,
};
use atlas_model_api::{
    ModelError,
    tensor_spec::{ModelTensorDeclaration, resolve_tensor_spec},
};

/// Values along a row that share one scale in FP4 experts and Engram tables.
const ROW_SCALE_BLOCK: u32 = 32;

/// The stored form of one matrix or vector of a weight group.
pub(crate) enum Declared {
    Plain {
        name: String,
        shape: Vec<u64>,
        dtype: StoredDType,
        role: TensorRole,
    },
    /// `{stem}.weight` in E4M3 with one `{stem}.scale` per 32x32 block.
    Fp8 {
        stem: String,
        shape: [u64; 2],
        roles: [TensorRole; 2],
    },
    /// `{stem}.weight` with two FP4 values per byte and one `{stem}.scale` per
    /// 32 values of a row.
    Fp4 {
        stem: String,
        shape: [u64; 2],
        roles: [TensorRole; 2],
    },
}

pub(crate) fn bf16(name: String, shape: &[u64], role: TensorRole) -> Declared {
    Declared::Plain {
        name,
        shape: shape.to_vec(),
        dtype: StoredDType::Bf16,
        role,
    }
}

pub(crate) fn f32(name: String, shape: &[u64], role: TensorRole) -> Declared {
    Declared::Plain {
        name,
        shape: shape.to_vec(),
        dtype: StoredDType::F32,
        role,
    }
}

pub(crate) fn fp8(stem: String, shape: [u64; 2], roles: [TensorRole; 2]) -> Declared {
    Declared::Fp8 { stem, shape, roles }
}

/// The tensors and weight groups of a plan, resolved against the checkpoint as
/// they are declared.
pub(crate) struct Declaration<'a> {
    checkpoint: &'a CheckpointIndex,
    pub(crate) tensors: Vec<TensorSpec>,
    pub(crate) groups: Vec<WeightGroup>,
}

impl<'a> Declaration<'a> {
    pub(crate) const fn new(checkpoint: &'a CheckpointIndex) -> Self {
        Self {
            checkpoint,
            tensors: Vec::new(),
            groups: Vec::new(),
        }
    }

    pub(crate) fn group(
        &mut self,
        kind: WeightGroupKind,
        declared: Vec<Declared>,
    ) -> Result<WeightGroupId, ModelError> {
        let mut members = Vec::with_capacity(declared.len());
        for entry in declared {
            match entry {
                Declared::Plain {
                    name,
                    shape,
                    dtype,
                    role,
                } => match self.tensor(ModelTensorDeclaration::new(name, shape, dtype, None)) {
                    Ok(id) => members.push(WeightGroupMember::new(id, role)),
                    Err(error) => return Err(error),
                },
                Declared::Fp8 { stem, shape, roles } => {
                    let edge = Fp8BlockEdge::Edge32.get();
                    match self.scaled(&stem, shape, StoredDType::F8E4M3, [edge, edge], None) {
                        Ok(ids) => members.extend(pair(ids, roles)),
                        Err(error) => return Err(error),
                    }
                }
                Declared::Fp4 { stem, shape, roles } => {
                    let layout = PackedTensorLayout::new(
                        LogicalElementKind::Float4E2M1,
                        shape.to_vec(),
                        1,
                        2,
                        PackedElementOrder::LowThenHigh,
                    );
                    let block = [1, ROW_SCALE_BLOCK];
                    match self.scaled(&stem, shape, StoredDType::I8, block, Some(layout)) {
                        Ok(ids) => members.extend(pair(ids, roles)),
                        Err(error) => return Err(error),
                    }
                }
            }
        }
        let id = match u64::try_from(self.groups.len()) {
            Ok(value) => WeightGroupId::new(value),
            Err(_) => return Err(ModelError::WeightGroupIdOverflow),
        };
        self.groups.push(WeightGroup::new(id, kind, members));
        Ok(id)
    }

    /// Declares an Engram table and its scales, which belong to no group.
    pub(crate) fn table(
        &mut self,
        stem: &str,
        shape: [u64; 2],
    ) -> Result<[TensorId; 2], ModelError> {
        let block = [1, ROW_SCALE_BLOCK];
        self.scaled(stem, shape, StoredDType::F8E4M3, block, None)
    }

    /// Declares `{stem}.weight` of logical `shape` and its `{stem}.scale`.
    fn scaled(
        &mut self,
        stem: &str,
        shape: [u64; 2],
        dtype: StoredDType,
        block: [u32; 2],
        packed: Option<PackedTensorLayout>,
    ) -> Result<[TensorId; 2], ModelError> {
        let name = format!("{stem}.weight");
        let scale_name = format!("{stem}.scale");
        let quantization = Some(QuantizationMetadata::new_block(
            block,
            Some(TensorId::from_name(&scale_name)),
        ));
        let weight = match packed {
            Some(layout) => {
                let columns = shape[1] / u64::from(layout.elements_per_storage_element());
                let stored = vec![shape[0], columns];
                ModelTensorDeclaration::new_packed(name, stored, dtype, quantization, layout)
            }
            None => ModelTensorDeclaration::new(name, shape.to_vec(), dtype, quantization),
        };
        let scale_shape = vec![
            shape[0].div_ceil(u64::from(block[0])),
            shape[1].div_ceil(u64::from(block[1])),
        ];
        let weight = match self.tensor(weight) {
            Ok(id) => id,
            Err(error) => return Err(error),
        };
        match self.tensor(ModelTensorDeclaration::new(
            scale_name,
            scale_shape,
            StoredDType::F8E8M0,
            None,
        )) {
            Ok(scale) => Ok([weight, scale]),
            Err(error) => Err(error),
        }
    }

    fn tensor(&mut self, declaration: ModelTensorDeclaration) -> Result<TensorId, ModelError> {
        match resolve_tensor_spec(self.checkpoint, declaration) {
            Ok(spec) => {
                let id = spec.id();
                self.tensors.push(spec);
                Ok(id)
            }
            Err(error) => Err(error),
        }
    }
}

fn pair(ids: [TensorId; 2], roles: [TensorRole; 2]) -> [WeightGroupMember; 2] {
    [
        WeightGroupMember::new(ids[0], roles[0]),
        WeightGroupMember::new(ids[1], roles[1]),
    ]
}
