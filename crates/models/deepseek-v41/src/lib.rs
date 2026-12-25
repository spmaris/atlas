#![allow(
    clippy::question_mark,
    reason = "Atlas requires explicit match-based Result propagation at subsystem boundaries"
)]

mod attention;
mod config;
mod declare;
mod engram;
mod exclusions;
mod gguf;
mod layers;
mod numpy_generator;

pub use config::{DeepSeekV41Config, GgufConfiguration, gguf_token_classes};
pub use exclusions::is_excluded_tensor;
pub use gguf::{
    ARCHITECTURE as GGUF_ARCHITECTURE, JOINED_TABLES as GGUF_ENGRAM_TABLES, map_gguf_tensors,
};

use atlas_checkpoint::CheckpointIndex;
use atlas_core::{
    CarriedCollapsePlan, ModelPlan, NormalizationPlan, Operation, OperationKind, PlanError,
    ResidualStreams, RmsNormalizationPlan, TensorRole, TokenId, WeightGroupKind,
};
use atlas_model_api::{ModelAdapter, ModelError};

use self::{
    declare::{Declaration, bf16, matrix},
    engram::bucket_ranges,
    exclusions::plan_exclusions,
    layers::append_layer,
};

/// Builds the text plan of a DeepSeek-V4.1 checkpoint. Image input and the
/// drafter are outside its scope and listed as plan exclusions.
pub struct DeepSeekV41Adapter;

impl ModelAdapter<DeepSeekV41Config> for DeepSeekV41Adapter {
    fn build_plan(
        &self,
        config: &DeepSeekV41Config,
        checkpoint: &CheckpointIndex,
    ) -> Result<ModelPlan, ModelError> {
        match config.validate() {
            Ok(()) => {}
            Err(error) => return Err(error),
        }
        let text = &config.text;
        let hidden = u64::from(text.hidden_size);
        let vocabulary = u64::from(text.vocab_size);
        let residual_streams = match ResidualStreams::new(text.hc_mult) {
            Ok(value) => value,
            Err(source) => return Err(ModelError::ResidualStreams(source)),
        };
        let mut declaration = Declaration::new(checkpoint);
        let mut operations = Vec::new();

        let embedding = match declaration.group(
            WeightGroupKind::Embedding,
            vec![matrix(
                "embed.weight".to_owned(),
                [vocabulary, hidden],
                TensorRole::Weight,
            )],
        ) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        operations.push(Operation::new(OperationKind::Embedding, vec![embedding]));

        let mut engram_buckets = match bucket_ranges(text) {
            Ok(tables) => text.engram_layer_ids.iter().zip(tables).peekable(),
            Err(error) => return Err(error),
        };
        for layer in 0..text.num_hidden_layers {
            let buckets = engram_buckets
                .next_if(|(engram_layer, _)| **engram_layer == layer)
                .map(|(_, buckets)| buckets);
            match append_layer(text, layer, buckets, &mut declaration, &mut operations) {
                Ok(()) => {}
                Err(error) => return Err(error),
            }
        }

        match CarriedCollapsePlan::new(text.hc_mult, hidden) {
            Ok(plan) => operations.push(Operation::with_carried_stream_collapse(plan)),
            Err(source) => {
                return Err(ModelError::Plan(PlanError::HyperConnection {
                    operation: operations.len(),
                    source,
                }));
            }
        }

        let norm = match declaration.group(
            WeightGroupKind::Normalization,
            vec![bf16(
                "norm.weight".to_owned(),
                &[hidden],
                TensorRole::Normalization,
            )],
        ) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        match RmsNormalizationPlan::new(hidden, text.rms_norm_eps) {
            Ok(plan) => operations.push(Operation::with_normalization(
                norm,
                NormalizationPlan::Rms(plan),
            )),
            Err(source) => {
                return Err(ModelError::Plan(PlanError::Normalization {
                    operation: operations.len(),
                    source,
                }));
            }
        }

        let head = match declaration.group(
            WeightGroupKind::LanguageModelHead,
            vec![matrix(
                "head.weight".to_owned(),
                [vocabulary, hidden],
                TensorRole::Weight,
            )],
        ) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        operations.push(Operation::new(OperationKind::LanguageModelHead, vec![head]));

        let exclusions = match plan_exclusions(text, checkpoint, &declaration.tensors) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        match ModelPlan::new_with_exclusions(
            "deepseek-v4.1-flash",
            declaration.tensors,
            declaration.groups,
            operations,
            exclusions,
        ) {
            Ok(plan) => Ok(plan
                .with_residual_streams(residual_streams)
                .with_excluded_tokens(vec![TokenId::new(u64::from(config.image_token_id))])),
            Err(source) => Err(ModelError::Plan(source)),
        }
    }
}
