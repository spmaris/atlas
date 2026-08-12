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
}

impl StoredDType {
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
            | Self::F8E5M2Fnuz => 8,
            Self::F4 => 4,
            Self::F6E2M3 | Self::F6E3M2 => 6,
            Self::F16 | Self::Bf16 | Self::I16 | Self::U16 => 16,
            Self::F32 | Self::I32 | Self::U32 => 32,
            Self::F64 | Self::I64 | Self::U64 | Self::C64 => 64,
        }
    }
}
