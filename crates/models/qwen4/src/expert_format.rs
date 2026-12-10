use std::path::Path;

use atlas_checkpoint::read_quant_manifest;
use atlas_model_api::ModelError;

/// How the routed expert weights are stored in a checkpoint.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Qwen4ExpertFormat {
    /// The original fused BF16 `gate_up_proj` and `down_proj` tensors.
    Bf16,
    /// The `qwen4-q4/v1` pack: E2M1 nibbles, one E4M3 scale per 16 input
    /// columns and one F32 tensor scale per expert and matrix.
    PackedE2m1,
}

const SUPPORTED_SCHEMA: &str = "atlas.qwen4-q4-pack/v1";

impl Qwen4ExpertFormat {
    /// Detects the format from `quant_manifest.json` in `root`: absent means
    /// BF16, present must describe the one supported pack configuration.
    pub fn detect(root: &Path) -> Result<Self, ModelError> {
        let manifest = match read_quant_manifest(root) {
            Ok(Some(value)) => value,
            Ok(None) => return Ok(Self::Bf16),
            Err(error) => return Err(ModelError::QuantManifest(error)),
        };
        if manifest.schema() != SUPPORTED_SCHEMA {
            return Err(unsupported("schema", manifest.schema(), SUPPORTED_SCHEMA));
        }
        if manifest.value_format() != "e2m1" {
            return Err(unsupported("value_format", manifest.value_format(), "e2m1"));
        }
        if manifest.block_size() != 16 {
            return Err(unsupported(
                "block_size",
                &manifest.block_size().to_string(),
                "16",
            ));
        }
        if manifest.scale_dtype() != "F8_E4M3" {
            return Err(unsupported(
                "scale_dtype",
                manifest.scale_dtype(),
                "F8_E4M3",
            ));
        }
        if !manifest.tensor_scale() {
            return Err(unsupported("tensor_scale", "false", "true"));
        }
        Ok(Self::PackedE2m1)
    }
}

fn unsupported(field: &'static str, value: &str, expected: &'static str) -> ModelError {
    ModelError::UnsupportedQuantManifest {
        field,
        value: value.to_owned(),
        expected,
    }
}
