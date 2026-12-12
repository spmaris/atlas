use atlas_core::WeightGroupKind;
use atlas_model_api::ModelError;

use crate::{Qwen4Config, Qwen4DenseInt8, Qwen4ExpertFormat, declare::Declaration};

/// Byte totals for capacity planning, computed from declared shapes alone.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Qwen4WeightSummary {
    /// Bytes of every group that is not a routed expert.
    pub always_resident_bytes: u64,
    /// Bytes of one routed expert group (all are the same size).
    pub expert_group_bytes: u64,
    pub expert_group_count: u64,
    /// Bytes of all routed expert groups.
    pub expert_total_bytes: u64,
    /// Bytes of the n-gram tables, which belong to no group.
    pub ngram_table_bytes: u64,
}

pub fn weight_summary(config: &Qwen4Config) -> Result<Qwen4WeightSummary, ModelError> {
    weight_summary_for(config, Qwen4ExpertFormat::Bf16)
}

/// [`weight_summary`] for a given expert storage format.
pub fn weight_summary_for(
    config: &Qwen4Config,
    format: Qwen4ExpertFormat,
) -> Result<Qwen4WeightSummary, ModelError> {
    weight_summary_with_int8(config, format, &Qwen4DenseInt8::none())
}

/// [`weight_summary_for`] with the `int8` dense matrices stored as I8 codes
/// and F32 row scales.
pub fn weight_summary_with_int8(
    config: &Qwen4Config,
    format: Qwen4ExpertFormat,
    int8: &Qwen4DenseInt8,
) -> Result<Qwen4WeightSummary, ModelError> {
    let declaration = match Declaration::with_int8(config, format, int8) {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    let specs = declaration.specs();
    let mut summary = Qwen4WeightSummary {
        always_resident_bytes: 0,
        expert_group_bytes: 0,
        expert_group_count: 0,
        expert_total_bytes: 0,
        ngram_table_bytes: 0,
    };
    for group in declaration.weight_groups() {
        let mut bytes = 0_u64;
        for member in group.members() {
            let spec = match specs.get(&member.tensor()) {
                Some(value) => value,
                None => {
                    return Err(ModelError::MissingTensor {
                        name: format!("{:?}", member.tensor()),
                    });
                }
            };
            match member.resolve(spec) {
                Ok(view) => bytes += view.byte_len(),
                Err(source) => {
                    return Err(ModelError::InvalidMember {
                        tensor: spec.name().to_owned(),
                        source,
                    });
                }
            }
        }
        if matches!(group.kind(), WeightGroupKind::Expert { .. }) {
            summary.expert_group_bytes = bytes;
            summary.expert_group_count += 1;
            summary.expert_total_bytes += bytes;
        } else {
            summary.always_resident_bytes += bytes;
        }
    }
    match config.ngram_geometries() {
        Ok(geometries) => {
            summary.ngram_table_bytes = geometries.iter().map(|value| value.table_bytes()).sum();
        }
        Err(error) => return Err(error),
    }
    Ok(summary)
}
