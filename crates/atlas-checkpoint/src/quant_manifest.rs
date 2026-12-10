use std::{fs, io::ErrorKind, path::Path};

use serde::Deserialize;

use crate::CheckpointError;

const QUANT_MANIFEST_FILE: &str = "quant_manifest.json";

#[derive(Deserialize)]
struct QuantManifestDocument {
    schema: String,
    quantization: QuantizationDocument,
}

#[derive(Deserialize)]
struct QuantizationDocument {
    value_format: String,
    block_size: u32,
    scale_dtype: String,
    tensor_scale: bool,
}

/// The format description of a quantised expert pack, as written in
/// `quant_manifest.json`. Whether a combination is executable is the model
/// crate's decision.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct QuantManifest {
    schema: String,
    value_format: String,
    block_size: u32,
    scale_dtype: String,
    tensor_scale: bool,
}
impl QuantManifest {
    #[must_use]
    pub fn schema(&self) -> &str {
        &self.schema
    }
    #[must_use]
    pub fn value_format(&self) -> &str {
        &self.value_format
    }
    #[must_use]
    pub const fn block_size(&self) -> u32 {
        self.block_size
    }
    #[must_use]
    pub fn scale_dtype(&self) -> &str {
        &self.scale_dtype
    }
    #[must_use]
    pub const fn tensor_scale(&self) -> bool {
        self.tensor_scale
    }
}

/// Reads `quant_manifest.json` from a checkpoint directory; `None` when the
/// file is absent.
pub fn read_quant_manifest(root: &Path) -> Result<Option<QuantManifest>, CheckpointError> {
    let path = root.join(QUANT_MANIFEST_FILE);
    let bytes = match fs::read(&path) {
        Ok(value) => value,
        Err(source) if source.kind() == ErrorKind::NotFound => return Ok(None),
        Err(source) => return Err(CheckpointError::Io { path, source }),
    };
    let document: QuantManifestDocument = match serde_json::from_slice(&bytes) {
        Ok(value) => value,
        Err(source) => return Err(CheckpointError::MalformedJson { path, source }),
    };
    Ok(Some(QuantManifest {
        schema: document.schema,
        value_format: document.quantization.value_format,
        block_size: document.quantization.block_size,
        scale_dtype: document.quantization.scale_dtype,
        tensor_scale: document.quantization.tensor_scale,
    }))
}
