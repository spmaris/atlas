use std::collections::{BTreeMap, BTreeSet};

use atlas_checkpoint::CheckpointIndex;
use atlas_core::{PlanExclusion, PlanExclusionReason, TensorId, TensorSpec};
use atlas_model_api::ModelError;

use crate::config::TextConfig;

/// Namespaces of the vision tower, the image framing embeddings and the
/// drafter.
const EXCLUDED_PREFIXES: [&str; 4] = ["vision.", "aligner.", "image_", DRAFT_PREFIX];
const DRAFT_PREFIX: &str = "mtp.";
/// The routing bias of image tokens, inside a text layer's router.
const IMAGE_ROUTING_BIAS: &str = "ffn.gate.bias_vl";

/// Whether the plan excludes the tensor, judged by its name alone. A shard that
/// holds only such tensors may be missing from the checkpoint directory.
#[must_use]
pub fn is_excluded_tensor(name: &str) -> bool {
    exclusion_namespace(name).is_some()
}

fn exclusion_namespace(name: &str) -> Option<&str> {
    if image_bias_layer(name).is_some() {
        return Some(name);
    }
    EXCLUDED_PREFIXES
        .into_iter()
        .find(|prefix| name.starts_with(prefix))
}

fn image_bias_layer(name: &str) -> Option<u32> {
    match name
        .strip_prefix("layers.")
        .and_then(|rest| rest.split_once('.'))
    {
        Some((layer, IMAGE_ROUTING_BIAS)) => layer.parse().ok(),
        _ => None,
    }
}

/// Counts the excluded tensors per namespace, those of absent shards included,
/// and refuses any tensor that is neither excluded nor in `claimed`.
pub(crate) fn plan_exclusions(
    config: &TextConfig,
    checkpoint: &CheckpointIndex,
    claimed: &[TensorSpec],
) -> Result<Vec<PlanExclusion>, ModelError> {
    let claimed: BTreeSet<TensorId> = claimed.iter().map(TensorSpec::id).collect();
    let mut counts: BTreeMap<&str, usize> = BTreeMap::new();
    let mut draft_layers = BTreeSet::new();
    let names = checkpoint
        .tensors()
        .map(|tensor| tensor.name())
        .chain(checkpoint.absent_tensors());
    for name in names {
        let namespace = match exclusion_namespace(name) {
            Some(value) => value,
            None if claimed.contains(&TensorId::from_name(name)) => continue,
            None => {
                return Err(ModelError::UnexpectedTensor {
                    name: name.to_owned(),
                });
            }
        };
        if image_bias_layer(name).is_some_and(|layer| layer >= config.num_hidden_layers) {
            return Err(ModelError::UnexpectedTensor {
                name: name.to_owned(),
            });
        }
        if let Some(rest) = name.strip_prefix(DRAFT_PREFIX) {
            match rest.split_once('.').map(|(layer, _)| layer.parse::<u32>()) {
                Some(Ok(layer)) => {
                    draft_layers.insert(layer);
                }
                _ => {
                    return Err(ModelError::InvalidMtpTensorName {
                        name: name.to_owned(),
                    });
                }
            }
        }
        *counts.entry(namespace).or_default() += 1;
    }
    // A checkpoint may leave the drafter out, but not hold a different one.
    if !draft_layers.is_empty()
        && !draft_layers
            .iter()
            .copied()
            .eq(0..config.num_nextn_predict_layers)
    {
        return Err(ModelError::MtpLayerSetMismatch {
            configured_layers: config.num_nextn_predict_layers,
            discovered_layers: draft_layers.into_iter().collect(),
        });
    }
    Ok(counts
        .into_iter()
        .map(|(namespace, count)| {
            PlanExclusion::new(
                namespace,
                count,
                PlanExclusionReason::UnsupportedExecutionScope,
            )
        })
        .collect())
}
