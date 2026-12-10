use serde::Deserialize;

use atlas_model_api::ModelError;

#[derive(Clone, Debug, Deserialize)]
pub struct SyntheticMoeConfig {
    layers: u32,
    experts: u32,
    top_k: u32,
    hidden_size: u32,
    vocabulary_size: u32,
}

impl SyntheticMoeConfig {
    #[must_use]
    pub const fn tiny() -> Self {
        Self {
            layers: 2,
            experts: 8,
            top_k: 2,
            hidden_size: 8,
            vocabulary_size: 16,
        }
    }

    pub fn validate(&self) -> Result<(), ModelError> {
        for (field, value) in [
            ("layers", self.layers),
            ("experts", self.experts),
            ("top_k", self.top_k),
            ("hidden_size", self.hidden_size),
            ("vocabulary_size", self.vocabulary_size),
        ] {
            if value == 0 {
                return Err(ModelError::InvalidZero { field });
            }
        }
        if self.top_k > self.experts {
            return Err(ModelError::InvalidTopK {
                top_k: self.top_k,
                experts: self.experts,
            });
        }
        Ok(())
    }

    #[must_use]
    pub const fn layers(&self) -> u32 {
        self.layers
    }
    #[must_use]
    pub const fn experts(&self) -> u32 {
        self.experts
    }
    #[must_use]
    pub const fn top_k(&self) -> u32 {
        self.top_k
    }
    #[must_use]
    pub const fn hidden_size(&self) -> u32 {
        self.hidden_size
    }
    #[must_use]
    pub const fn vocabulary_size(&self) -> u32 {
        self.vocabulary_size
    }
}
