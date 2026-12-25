use atlas_core::StoredDType;

use super::{GgmlType, GgufError, GgufTensor};

/// How an Atlas tensor is taken out of a GGUF tensor.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum GgufLayout {
    /// The whole tensor. Plain types are read as stored; Q8_0 becomes
    /// [`StoredDType::Q8Block32`], the same codes and scales in row order.
    Whole,
    /// The whole tensor as [`Self::Whole`] reads it, except that Q8_0 becomes
    /// F32 with the values it stands for: for small parameters that the kernels
    /// take only in F32.
    WholeInF32,
    /// `count` consecutive rows of a matrix from row `first`, decoded to F32 as
    /// ggml does: one of several tables that the file joins. Takes the types of
    /// [`GgmlType::decodes_to_f32`].
    RowsInF32 { first: u64, count: u64 },
    /// An I32 tensor read as I64.
    WidenedToI64,
    /// The packed codes of matrix `index` of a stack of MXFP4 matrices, as an
    /// I8 tensor of two codes per byte, low nibble first.
    Mxfp4Codes { index: u64 },
    /// The scale bytes (UE8M0) of matrix `index` of a stack of MXFP4 matrices.
    Mxfp4Scales { index: u64 },
}

impl GgufLayout {
    const fn describe(self) -> &'static str {
        match self {
            Self::Whole | Self::WholeInF32 => "a whole plain or Q8_0 tensor",
            Self::RowsInF32 { .. } => "rows of an F32, BF16, Q8_0 or Q5_K matrix",
            Self::WidenedToI64 => "an I32 tensor widened to I64",
            Self::Mxfp4Codes { .. } | Self::Mxfp4Scales { .. } => {
                "one matrix of a stack of MXFP4 matrices"
            }
        }
    }
}

/// One Atlas tensor served by a GGUF tensor.
#[derive(Clone, Debug)]
pub struct GgufView {
    pub name: String,
    pub source: String,
    pub layout: GgufLayout,
}

/// How stored bytes become the bytes the index hands out.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum SourceEncoding {
    Plain,
    /// Q8_0 blocks, `row_blocks` per row.
    Q8Blocks {
        row_blocks: u64,
    },
    /// Q8_0 blocks decoded to F32.
    Q8Values,
    /// Q5_K blocks decoded to F32.
    Q5KValues,
    /// BF16 values widened to F32.
    Bf16Values,
    I32,
    Mxfp4Codes,
    Mxfp4Scales,
}

pub(crate) struct ResolvedView {
    pub(crate) dtype: StoredDType,
    pub(crate) shape: Vec<u64>,
    /// Stored bytes of the view, relative to the GGUF tensor.
    pub(crate) offset: u64,
    pub(crate) length: u64,
    pub(crate) encoding: SourceEncoding,
}

pub(crate) fn resolve_view(
    view: &GgufView,
    tensor: &GgufTensor,
) -> Result<ResolvedView, GgufError> {
    let length = tensor.absolute_range.end - tensor.absolute_range.start;
    let shape = tensor.shape();
    let whole = |dtype, encoding| ResolvedView {
        dtype,
        shape: shape.to_vec(),
        offset: 0,
        length,
        encoding,
    };
    let resolved = match (view.layout, tensor.ggml_type) {
        (GgufLayout::Whole, GgmlType::Q8_0) => shape.last().map(|columns| {
            whole(
                StoredDType::Q8Block32,
                SourceEncoding::Q8Blocks {
                    row_blocks: columns / GgmlType::Q8_0.block_elements(),
                },
            )
        }),
        (GgufLayout::WholeInF32, GgmlType::Q8_0) => {
            Some(whole(StoredDType::F32, SourceEncoding::Q8Values))
        }
        (GgufLayout::Whole | GgufLayout::WholeInF32, ggml_type) => {
            plain_dtype(ggml_type).map(|dtype| whole(dtype, SourceEncoding::Plain))
        }
        (GgufLayout::RowsInF32 { first, count }, ggml_type) => f32_encoding(ggml_type)
            .and_then(|encoding| rows_of(whole(StoredDType::F32, encoding), first, count)),
        (GgufLayout::WidenedToI64, GgmlType::I32) => {
            Some(whole(StoredDType::I64, SourceEncoding::I32))
        }
        (GgufLayout::Mxfp4Codes { index }, GgmlType::Mxfp4) => {
            mxfp4_matrix(shape, index, length, SourceEncoding::Mxfp4Codes)
        }
        (GgufLayout::Mxfp4Scales { index }, GgmlType::Mxfp4) => {
            mxfp4_matrix(shape, index, length, SourceEncoding::Mxfp4Scales)
        }
        _ => None,
    };
    match resolved {
        Some(value) => Ok(value),
        None => Err(GgufError::ViewMismatch {
            tensor: view.source.clone(),
            ggml_type: tensor.ggml_type.name(),
            shape: shape.to_vec(),
            view: view.layout.describe(),
        }),
    }
}

/// How rows of `ggml_type` become F32 values.
const fn f32_encoding(ggml_type: GgmlType) -> Option<SourceEncoding> {
    match ggml_type {
        GgmlType::F32 => Some(SourceEncoding::Plain),
        GgmlType::Bf16 => Some(SourceEncoding::Bf16Values),
        GgmlType::Q8_0 => Some(SourceEncoding::Q8Values),
        GgmlType::Q5K => Some(SourceEncoding::Q5KValues),
        _ => None,
    }
}

impl GgmlType {
    /// Whether [`GgufLayout::RowsInF32`] can read this type.
    #[must_use]
    pub const fn decodes_to_f32(self) -> bool {
        f32_encoding(self).is_some()
    }
}

/// Rows `first..first + count` of a whole matrix.
fn rows_of(matrix: ResolvedView, first: u64, count: u64) -> Option<ResolvedView> {
    let [rows, columns] = matrix.shape[..] else {
        return None;
    };
    match first.checked_add(count) {
        Some(end) if count != 0 && end <= rows => {}
        _ => return None,
    }
    // The directory holds whole rows, so the matrix divides evenly.
    let row = matrix.length / rows;
    Some(ResolvedView {
        shape: vec![count, columns],
        offset: row * first,
        length: row * count,
        ..matrix
    })
}

fn mxfp4_matrix(
    shape: &[u64],
    index: u64,
    length: u64,
    encoding: SourceEncoding,
) -> Option<ResolvedView> {
    let (count, rows, columns) = match shape {
        [count, rows, columns] if index < *count => (*count, *rows, *columns),
        _ => return None,
    };
    let (dtype, width) = match encoding {
        SourceEncoding::Mxfp4Codes => (StoredDType::I8, columns / 2),
        _ => (
            StoredDType::F8E8M0,
            columns / GgmlType::Mxfp4.block_elements(),
        ),
    };
    // The directory holds whole blocks per row, so the stack divides evenly.
    let matrix = length / count;
    Some(ResolvedView {
        dtype,
        shape: vec![rows, width],
        offset: matrix * index,
        length: matrix,
        encoding,
    })
}

const fn plain_dtype(ggml_type: GgmlType) -> Option<StoredDType> {
    match ggml_type {
        GgmlType::F32 => Some(StoredDType::F32),
        GgmlType::F16 => Some(StoredDType::F16),
        GgmlType::Bf16 => Some(StoredDType::Bf16),
        GgmlType::F64 => Some(StoredDType::F64),
        GgmlType::I8 => Some(StoredDType::I8),
        GgmlType::I16 => Some(StoredDType::I16),
        GgmlType::I32 => Some(StoredDType::I32),
        GgmlType::I64 => Some(StoredDType::I64),
        GgmlType::F8E4m3 => Some(StoredDType::F8E4M3),
        _ => None,
    }
}
