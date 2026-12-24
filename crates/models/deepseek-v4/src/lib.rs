#![allow(
    clippy::question_mark,
    reason = "Atlas requires explicit match-based Result propagation at subsystem boundaries"
)]

mod bindings;
mod config;
mod gguf;
mod indexer;
mod layers;
mod weight_bindings;

pub use atlas_model_api::DeepSeekScoringFunction;
pub use atlas_model_api::GgufTensorMap;
pub use config::{
    DeepSeekExpertDType, DeepSeekScaleFormat, DeepSeekV4FlashConfig, DeepSeekYarn,
    GgufConfiguration,
};
pub use gguf::{ARCHITECTURE as GGUF_ARCHITECTURE, map_gguf_tensors};

use atlas_checkpoint::CheckpointIndex;
use atlas_core::{
    ModelPlan, Operation, OperationKind, PlanExclusion, PlanExclusionReason, ResidualStreams,
    TensorRole, WeightGroupKind,
};

use self::{
    bindings::{matrix_binding, norm_binding},
    layers::{append_layer_groups, append_layer_operations},
    weight_bindings::{
        append_weight_group, head_bindings, stream_collapse_bindings, validate_mtp_namespaces,
    },
};
use atlas_model_api::{ModelAdapter, ModelError};

pub struct DeepSeekV4FlashAdapter;

impl ModelAdapter<DeepSeekV4FlashConfig> for DeepSeekV4FlashAdapter {
    fn build_plan(
        &self,
        config: &DeepSeekV4FlashConfig,
        checkpoint: &CheckpointIndex,
    ) -> Result<ModelPlan, ModelError> {
        if let Err(error) = config.validate() {
            return Err(error);
        }
        let mtp_count = match validate_mtp_namespaces(config, checkpoint) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        match (config.expert_dtype(), config.scale_format()) {
            (DeepSeekExpertDType::Fp4, Some(DeepSeekScaleFormat::Ue8m0)) => {}
            (DeepSeekExpertDType::Fp4, None) if config.typed_by_tensors() => {}
            (DeepSeekExpertDType::Fp4, None) => {
                return Err(ModelError::MissingExpertQuantizationConfig);
            }
        }
        let residual_streams = match ResidualStreams::new(config.hyper_connection_multiplier()) {
            Ok(value) => value,
            Err(source) => return Err(ModelError::ResidualStreams(source)),
        };

        let mut tensors = Vec::new();
        let mut groups = Vec::new();
        let mut operations = Vec::new();
        let mut next_group = 0_u64;

        let embedding = match matrix_binding(
            checkpoint,
            "embed.weight",
            [
                u64::from(config.vocabulary_size()),
                u64::from(config.hidden_size()),
            ],
            TensorRole::Weight,
        ) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        let embedding_group = match append_weight_group(
            vec![embedding],
            WeightGroupKind::Embedding,
            &mut next_group,
            &mut tensors,
            &mut groups,
        ) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        operations.push(Operation::new(
            OperationKind::Embedding,
            vec![embedding_group],
        ));

        for layer in 0..config.layers() {
            let layer_groups = match append_layer_groups(
                config,
                checkpoint,
                layer,
                &mut next_group,
                &mut tensors,
                &mut groups,
            ) {
                Ok(value) => value,
                Err(error) => return Err(error),
            };
            match append_layer_operations(config, layer, layer_groups, &mut operations) {
                Ok(()) => {}
                Err(error) => return Err(error),
            }
        }

        let collapse_bindings = match stream_collapse_bindings(config, checkpoint) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        let collapse_group = match append_weight_group(
            collapse_bindings,
            WeightGroupKind::StreamCollapse,
            &mut next_group,
            &mut tensors,
            &mut groups,
        ) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        let collapse = match atlas_core::StreamCollapsePlan::new(
            config.hyper_connection_multiplier(),
            u64::from(config.hidden_size()),
            config.rms_norm_eps(),
            config.hc_eps(),
        ) {
            Ok(value) => value,
            Err(source) => {
                return Err(ModelError::Plan(atlas_core::PlanError::HyperConnection {
                    operation: operations.len(),
                    source,
                }));
            }
        };
        operations.push(Operation::with_stream_collapse(collapse_group, collapse));

        let final_norm = match norm_binding(
            checkpoint,
            "norm.weight",
            u64::from(config.hidden_size()),
            TensorRole::Normalization,
        ) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        let norm_group = match append_weight_group(
            vec![final_norm],
            WeightGroupKind::Normalization,
            &mut next_group,
            &mut tensors,
            &mut groups,
        ) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        let final_normalization = match atlas_core::RmsNormalizationPlan::new(
            u64::from(config.hidden_size()),
            config.rms_norm_eps(),
        ) {
            Ok(value) => value,
            Err(source) => {
                return Err(ModelError::Plan(atlas_core::PlanError::Normalization {
                    operation: operations.len(),
                    source,
                }));
            }
        };
        operations.push(Operation::with_normalization(
            norm_group,
            atlas_core::NormalizationPlan::Rms(final_normalization),
        ));

        let head = match head_bindings(config, checkpoint) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        let head_group = match append_weight_group(
            head,
            WeightGroupKind::LanguageModelHead,
            &mut next_group,
            &mut tensors,
            &mut groups,
        ) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        operations.push(Operation::new(
            OperationKind::LanguageModelHead,
            vec![head_group],
        ));

        let exclusions = if mtp_count == 0 {
            Vec::new()
        } else {
            vec![PlanExclusion::new(
                "mtp.",
                mtp_count,
                PlanExclusionReason::UnsupportedExecutionScope,
            )]
        };
        match ModelPlan::new_with_exclusions(
            "deepseek-v4-flash",
            tensors,
            groups,
            operations,
            exclusions,
        ) {
            Ok(value) => Ok(value.with_residual_streams(residual_streams)),
            Err(source) => Err(ModelError::Plan(source)),
        }
    }
}
