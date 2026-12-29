use super::*;

/// Why attention rows cannot be kept in host memory.
#[derive(Debug, Error)]
pub enum HostAttentionError {
    #[error("attention rows in host memory need a Qwen4 plan")]
    NotQwen4,
    #[error("{requested} attention layers in host memory were asked for, the plan has {available}")]
    TooManyLayers { requested: u64, available: u64 },
    #[error(
        "{streams} streams cannot run with the rows of {layers} attention layers in host memory"
    )]
    SeveralStreams { streams: u64, layers: u64 },
    #[error("the draft head cannot run with the rows of {layers} attention layers in host memory")]
    DraftHead { layers: u64 },
    #[error(
        "the number of attention layers in host memory cannot change to {layers} while a sequence state exists"
    )]
    StatesExist { layers: u64 },
    #[error(
        "attention rows are reserved: they are not reserved again, and the number of layers in host memory cannot change to {layers}"
    )]
    RowsReserved { layers: u64 },
    #[error("a sequence state of {rows} rows does not fit the {reserved} rows reserved")]
    RowsTooSmall { rows: u64, reserved: u64 },
    #[error("the reserved attention rows are in use by another sequence state")]
    RowsInUse,
}
