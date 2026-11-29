use thiserror::Error;

#[derive(Clone, Copy, Debug, Error, Eq, PartialEq)]
pub enum ResidualStreamsError {
    #[error("residual stream count must be non-zero")]
    Zero,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ResidualStreams(u32);

impl ResidualStreams {
    pub const SINGLE: Self = Self(1);

    pub fn new(streams: u32) -> Result<Self, ResidualStreamsError> {
        if streams == 0 {
            return Err(ResidualStreamsError::Zero);
        }
        Ok(Self(streams))
    }

    #[must_use]
    pub const fn get(self) -> u32 {
        self.0
    }
}
