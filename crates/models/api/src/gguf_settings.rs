use std::collections::BTreeSet;

use atlas_checkpoint::{GgufMetadata, GgufValue};
use thiserror::Error;

/// Why the metadata of a GGUF file does not give a model configuration.
#[derive(Clone, Debug, Eq, Error, PartialEq)]
pub enum GgufSettingsError {
    #[error("GGUF file has architecture {actual:?}, expected {expected}")]
    Architecture {
        expected: &'static str,
        actual: Option<String>,
    },
    #[error(
        "GGUF metadata lacks {}; put the model's config.json beside the file to supply them",
        keys.join(", ")
    )]
    Missing { keys: Vec<String> },
    #[error("GGUF metadata value {key} is {value}; {expected}")]
    Value {
        key: String,
        value: String,
        expected: &'static str,
    },
    #[error("GGUF metadata value {key} is {value}, but config.json beside the file says {config}")]
    Disagreement {
        key: String,
        value: String,
        config: String,
    },
    #[error("GGUF tensor {tensor} has shape {shape:?}; {expected}")]
    TensorShape {
        tensor: String,
        shape: Vec<u64>,
        expected: &'static str,
    },
}

/// Reads settings under one architecture prefix and remembers every key that is
/// absent, so that one error can name them all.
///
/// A key that is absent takes the value of `config`, the model's config.json, if
/// there is one. A key that both have must agree.
pub struct GgufSettings<'a> {
    metadata: &'a GgufMetadata,
    architecture: &'static str,
    missing: BTreeSet<String>,
}

impl<'a> GgufSettings<'a> {
    pub fn new(
        metadata: &'a GgufMetadata,
        architecture: &'static str,
    ) -> Result<Self, GgufSettingsError> {
        if metadata.architecture() != Some(architecture) {
            return Err(GgufSettingsError::Architecture {
                expected: architecture,
                actual: metadata.architecture().map(str::to_owned),
            });
        }
        Ok(Self {
            metadata,
            architecture,
            missing: BTreeSet::new(),
        })
    }

    /// Keys the metadata lacks among those read so far.
    #[must_use]
    pub const fn missing(&self) -> &BTreeSet<String> {
        &self.missing
    }

    /// Whether the metadata has the setting.
    #[must_use]
    pub fn has(&self, name: &str) -> bool {
        self.metadata
            .get(&format!("{}.{name}", self.architecture))
            .is_some()
    }

    fn read<T: PartialEq + std::fmt::Debug>(
        &mut self,
        name: &str,
        config: Option<T>,
        expected: &'static str,
        convert: impl FnOnce(&GgufValue) -> Option<T>,
    ) -> Result<Option<T>, GgufSettingsError> {
        let key = format!("{}.{name}", self.architecture);
        let stored = match self.metadata.get(&key) {
            Some(value) => value,
            None => {
                self.missing.insert(key);
                return Ok(config);
            }
        };
        let value = match convert(stored) {
            Some(value) => value,
            None => {
                return Err(GgufSettingsError::Value {
                    key,
                    value: describe(stored),
                    expected,
                });
            }
        };
        match config {
            Some(config) if config != value => Err(GgufSettingsError::Disagreement {
                key,
                value: format!("{value:?}"),
                config: format!("{config:?}"),
            }),
            Some(_) | None => Ok(Some(value)),
        }
    }

    pub fn count(
        &mut self,
        name: &str,
        config: Option<u32>,
    ) -> Result<Option<u32>, GgufSettingsError> {
        self.read(name, config, "expected a 32-bit count", |value| {
            value.as_u64().and_then(|value| u32::try_from(value).ok())
        })
    }

    /// A count that writers leave out when it is zero.
    pub fn count_or_zero(&mut self, name: &str) -> Result<u32, GgufSettingsError> {
        if !self.has(name) {
            return Ok(0);
        }
        match self.count(name, None) {
            Ok(value) => Ok(value.unwrap_or(0)),
            Err(error) => Err(error),
        }
    }

    pub fn number(
        &mut self,
        name: &str,
        config: Option<f32>,
    ) -> Result<Option<f32>, GgufSettingsError> {
        self.read(name, config, "expected an F32 number", GgufValue::as_f32)
    }

    pub fn flag(
        &mut self,
        name: &str,
        config: Option<bool>,
    ) -> Result<Option<bool>, GgufSettingsError> {
        self.read(name, config, "expected a boolean", GgufValue::as_bool)
    }

    pub fn text(
        &mut self,
        name: &str,
        config: Option<String>,
    ) -> Result<Option<String>, GgufSettingsError> {
        self.read(name, config, "expected text", |value| {
            value.as_text().map(str::to_owned)
        })
    }

    /// The counts of the first `layers` layers. Writers may append those of the
    /// draft layers, which are neither read nor compared.
    pub fn layer_counts(
        &mut self,
        name: &str,
        layers: usize,
        mut config: Option<Vec<u32>>,
    ) -> Result<Option<Vec<u32>>, GgufSettingsError> {
        if let Some(counts) = &mut config {
            counts.truncate(layers);
        }
        self.read(name, config, "expected an array of counts", |value| {
            value.as_array().and_then(|values| {
                values
                    .iter()
                    .take(layers)
                    .map(|value| value.as_u64().and_then(|value| u32::try_from(value).ok()))
                    .collect()
            })
        })
    }

    /// One number that the format stores once or once per layer. Layers that
    /// differ are refused, because no adapter plans them.
    pub fn uniform_number(
        &mut self,
        name: &str,
        config: Option<f32>,
    ) -> Result<Option<f32>, GgufSettingsError> {
        self.read(
            name,
            config,
            "expected one F32 number, equal in all layers",
            |value| match value.as_array() {
                None => value.as_f32(),
                Some(values) => {
                    let first = values.first().and_then(GgufValue::as_f32);
                    values
                        .iter()
                        .all(|value| value.as_f32() == first)
                        .then_some(first)
                        .flatten()
                }
            },
        )
    }

    /// The error that names every key nothing supplied.
    #[must_use]
    pub fn unresolved(&self) -> GgufSettingsError {
        GgufSettingsError::Missing {
            keys: self.missing.iter().cloned().collect(),
        }
    }
}

fn describe(value: &GgufValue) -> String {
    match value {
        GgufValue::Array(values) => format!("an array of {} values", values.len()),
        other => format!("{other:?}"),
    }
}
