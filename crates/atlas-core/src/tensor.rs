use crate::{StoredDType, TensorId};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum LogicalElementKind {
    Stored(StoredDType),
    Float4E2M1,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PackedElementOrder {
    LowThenHigh,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PackedTensorLayout {
    logical_element_kind: LogicalElementKind,
    logical_shape: Vec<u64>,
    packed_axis: usize,
    elements_per_storage_element: u8,
    element_order: PackedElementOrder,
}

impl PackedTensorLayout {
    #[must_use]
    pub const fn new(
        logical_element_kind: LogicalElementKind,
        logical_shape: Vec<u64>,
        packed_axis: usize,
        elements_per_storage_element: u8,
        element_order: PackedElementOrder,
    ) -> Self {
        Self {
            logical_element_kind,
            logical_shape,
            packed_axis,
            elements_per_storage_element,
            element_order,
        }
    }

    #[must_use]
    pub const fn logical_element_kind(&self) -> LogicalElementKind {
        self.logical_element_kind
    }

    #[must_use]
    pub fn logical_shape(&self) -> &[u64] {
        &self.logical_shape
    }

    #[must_use]
    pub const fn packed_axis(&self) -> usize {
        self.packed_axis
    }

    #[must_use]
    pub const fn elements_per_storage_element(&self) -> u8 {
        self.elements_per_storage_element
    }

    #[must_use]
    pub const fn element_order(&self) -> PackedElementOrder {
        self.element_order
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct QuantizationMetadata {
    block_size: [u32; 2],
    scale: Option<TensorId>,
}

impl QuantizationMetadata {
    #[must_use]
    pub const fn new(group_size: u32, scale: Option<TensorId>) -> Self {
        Self {
            block_size: [group_size, group_size],
            scale,
        }
    }

    #[must_use]
    pub const fn new_block(block_size: [u32; 2], scale: Option<TensorId>) -> Self {
        Self { block_size, scale }
    }

    #[must_use]
    pub const fn group_size(&self) -> u32 {
        self.block_size[0]
    }

    #[must_use]
    pub const fn block_size(&self) -> [u32; 2] {
        self.block_size
    }

    #[must_use]
    pub const fn scale(&self) -> Option<TensorId> {
        self.scale
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TensorSpec {
    id: TensorId,
    name: String,
    shape: Vec<u64>,
    stored_dtype: StoredDType,
    quantization: Option<QuantizationMetadata>,
    packed_layout: Option<PackedTensorLayout>,
}

impl TensorSpec {
    #[must_use]
    pub fn new(
        id: TensorId,
        name: impl Into<String>,
        shape: Vec<u64>,
        stored_dtype: StoredDType,
        quantization: Option<QuantizationMetadata>,
    ) -> Self {
        Self {
            id,
            name: name.into(),
            shape,
            stored_dtype,
            quantization,
            packed_layout: None,
        }
    }

    #[must_use]
    pub fn new_packed(
        id: TensorId,
        name: impl Into<String>,
        shape: Vec<u64>,
        stored_dtype: StoredDType,
        quantization: Option<QuantizationMetadata>,
        packed_layout: PackedTensorLayout,
    ) -> Self {
        Self {
            id,
            name: name.into(),
            shape,
            stored_dtype,
            quantization,
            packed_layout: Some(packed_layout),
        }
    }

    #[must_use]
    pub const fn id(&self) -> TensorId {
        self.id
    }
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }
    #[must_use]
    pub fn shape(&self) -> &[u64] {
        &self.shape
    }
    #[must_use]
    pub const fn stored_dtype(&self) -> StoredDType {
        self.stored_dtype
    }
    #[must_use]
    pub const fn quantization(&self) -> Option<&QuantizationMetadata> {
        self.quantization.as_ref()
    }
    #[must_use]
    pub fn logical_shape(&self) -> &[u64] {
        match &self.packed_layout {
            Some(layout) => layout.logical_shape(),
            None => self.shape(),
        }
    }
    #[must_use]
    pub const fn logical_element_kind(&self) -> LogicalElementKind {
        match &self.packed_layout {
            Some(layout) => layout.logical_element_kind(),
            None => LogicalElementKind::Stored(self.stored_dtype),
        }
    }
    #[must_use]
    pub const fn packed_layout(&self) -> Option<&PackedTensorLayout> {
        self.packed_layout.as_ref()
    }
}
