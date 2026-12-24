#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum StoredDType {
    Bool,
    U8,
    I8,
    F4,
    F6E2M3,
    F6E3M2,
    F8E4M3,
    F8E5M2,
    F8E8M0,
    F8E4M3Fnuz,
    F8E5M2Fnuz,
    F16,
    Bf16,
    F32,
    F64,
    I16,
    I32,
    I64,
    U16,
    U32,
    U64,
    C64,
    /// Signed 8-bit codes with one F16 scale per 32 columns, a weight being
    /// `code * scale`. A row of `n` columns is stored as its `n` codes
    /// followed by its `n / 32` scales, so rows are `n / 32 * 34` bytes apart.
    Q8Block32,
}

/// Columns that share one scale in [`StoredDType::Q8Block32`].
pub const Q8_BLOCK_COLUMNS: u64 = 32;
/// Stored bytes of 32 columns of [`StoredDType::Q8Block32`]: codes and scale.
pub const Q8_BLOCK_BYTES: u64 = 34;

impl StoredDType {
    /// Types a weight matrix can have without any companion tensor: the
    /// linear kernels read them as stored.
    #[must_use]
    pub const fn is_lone_matrix(self) -> bool {
        matches!(self, Self::F32 | Self::Bf16 | Self::Q8Block32)
    }

    /// Bits of one element code. For [`Self::Q8Block32`] the block scales come
    /// on top, so storage sizes come from [`Self::storage_bits`].
    #[must_use]
    pub const fn bits_per_element(self) -> u8 {
        match self {
            Self::Bool
            | Self::U8
            | Self::I8
            | Self::F8E4M3
            | Self::F8E5M2
            | Self::F8E8M0
            | Self::F8E4M3Fnuz
            | Self::F8E5M2Fnuz
            | Self::Q8Block32 => 8,
            Self::F4 => 4,
            Self::F6E2M3 | Self::F6E3M2 => 6,
            Self::F16 | Self::Bf16 | Self::I16 | Self::U16 => 16,
            Self::F32 | Self::I32 | Self::U32 => 32,
            Self::F64 | Self::I64 | Self::U64 | Self::C64 => 64,
        }
    }

    /// Bits that `elements` elements occupy, scales included. `None` on
    /// overflow or if the elements do not fill whole blocks.
    #[must_use]
    pub const fn storage_bits(self, elements: u64) -> Option<u64> {
        match self {
            Self::Q8Block32 => {
                if !elements.is_multiple_of(Q8_BLOCK_COLUMNS) {
                    return None;
                }
                (elements / Q8_BLOCK_COLUMNS).checked_mul(Q8_BLOCK_BYTES * 8)
            }
            _ => elements.checked_mul(self.bits_per_element() as u64),
        }
    }
}
