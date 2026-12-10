use std::collections::BTreeSet;

use atlas_checkpoint::CheckpointIndex;
use atlas_core::{
    HyperConnectionSite, StoredDType, TensorRole, TensorSpec, WeightGroup, WeightGroupId,
    WeightGroupKind, WeightGroupMember,
};

use super::{
    DeepSeekV4FlashConfig,
    bindings::{TensorBinding, fp4_pair, fp8_pair, plain_binding},
};
use atlas_model_api::ModelError;

pub(super) fn router_bindings(
    config: &DeepSeekV4FlashConfig,
    checkpoint: &CheckpointIndex,
    layer: u32,
) -> Result<Vec<TensorBinding>, ModelError> {
    let prefix = format!("layers.{layer}.ffn.gate");
    let mut bindings = Vec::new();
    match plain_binding(
        checkpoint,
        format!("{prefix}.weight"),
        vec![u64::from(config.experts()), u64::from(config.hidden_size())],
        StoredDType::Bf16,
        TensorRole::Weight,
    ) {
        Ok(value) => bindings.push(value),
        Err(error) => return Err(error),
    }
    let routing_state = if layer < config.hash_layers() {
        plain_binding(
            checkpoint,
            format!("{prefix}.tid2eid"),
            vec![
                u64::from(config.vocabulary_size()),
                u64::from(config.top_k()),
            ],
            StoredDType::I64,
            TensorRole::RouterHashTable,
        )
    } else {
        plain_binding(
            checkpoint,
            format!("{prefix}.bias"),
            vec![u64::from(config.experts())],
            StoredDType::F32,
            TensorRole::RouterSelectionBias,
        )
    };
    match routing_state {
        Ok(value) => bindings.push(value),
        Err(error) => return Err(error),
    }
    Ok(bindings)
}

pub(super) fn routed_expert_bindings(
    config: &DeepSeekV4FlashConfig,
    checkpoint: &CheckpointIndex,
    layer: u32,
    expert: u32,
) -> Result<Vec<TensorBinding>, ModelError> {
    let hidden = u64::from(config.hidden_size());
    let intermediate = u64::from(config.moe_intermediate_size());
    let prefix = format!("layers.{layer}.ffn.experts.{expert}");
    projection_bindings(
        checkpoint,
        &prefix,
        [intermediate, hidden],
        [hidden, intermediate],
        true,
        match config.weight_block_size() {
            Some(value) => value,
            None => return Err(ModelError::MissingExpertQuantizationConfig),
        },
    )
}

pub(super) fn shared_expert_bindings(
    config: &DeepSeekV4FlashConfig,
    checkpoint: &CheckpointIndex,
    layer: u32,
) -> Result<Vec<TensorBinding>, ModelError> {
    let hidden = u64::from(config.hidden_size());
    let intermediate = u64::from(config.moe_intermediate_size());
    projection_bindings(
        checkpoint,
        &format!("layers.{layer}.ffn.shared_experts"),
        [intermediate, hidden],
        [hidden, intermediate],
        false,
        match config.weight_block_size() {
            Some(value) => value,
            None => return Err(ModelError::MissingExpertQuantizationConfig),
        },
    )
}

fn projection_bindings(
    checkpoint: &CheckpointIndex,
    prefix: &str,
    input_projection_shape: [u64; 2],
    output_projection_shape: [u64; 2],
    packed: bool,
    fp8_block_size: [u32; 2],
) -> Result<Vec<TensorBinding>, ModelError> {
    let mut bindings = Vec::with_capacity(6);
    for (projection, shape, weight_role, scale_role) in [
        (
            "w1",
            input_projection_shape,
            TensorRole::ExpertGateWeight,
            TensorRole::ExpertGateScale,
        ),
        (
            "w3",
            input_projection_shape,
            TensorRole::ExpertUpWeight,
            TensorRole::ExpertUpScale,
        ),
        (
            "w2",
            output_projection_shape,
            TensorRole::ExpertDownWeight,
            TensorRole::ExpertDownScale,
        ),
    ] {
        let pair = if packed {
            fp4_pair(
                checkpoint,
                format!("{prefix}.{projection}.weight"),
                shape,
                weight_role,
                scale_role,
            )
        } else {
            fp8_pair(
                checkpoint,
                format!("{prefix}.{projection}.weight"),
                shape,
                weight_role,
                scale_role,
                fp8_block_size,
            )
        };
        match pair {
            Ok(mut value) => bindings.append(&mut value),
            Err(error) => return Err(error),
        }
    }
    Ok(bindings)
}

pub(super) fn hyper_connection_bindings(
    config: &DeepSeekV4FlashConfig,
    checkpoint: &CheckpointIndex,
    layer: u32,
    site: HyperConnectionSite,
) -> Result<Vec<TensorBinding>, ModelError> {
    let (label, norm) = match site {
        HyperConnectionSite::Attention => ("attn", "attn_norm"),
        HyperConnectionSite::FeedForward => ("ffn", "ffn_norm"),
    };
    let multiplier = u64::from(config.hyper_connection_multiplier());
    let mix = (2 + multiplier) * multiplier;
    let hidden = u64::from(config.hidden_size());
    let prefix = format!("layers.{layer}.hc_{label}");
    let mut bindings = Vec::new();
    for binding in [
        plain_binding(
            checkpoint,
            format!("{prefix}_base"),
            vec![mix],
            StoredDType::F32,
            TensorRole::Auxiliary,
        ),
        plain_binding(
            checkpoint,
            format!("{prefix}_fn"),
            vec![mix, multiplier * hidden],
            StoredDType::F32,
            TensorRole::Weight,
        ),
        plain_binding(
            checkpoint,
            format!("{prefix}_scale"),
            vec![3],
            StoredDType::F32,
            TensorRole::Auxiliary,
        ),
        plain_binding(
            checkpoint,
            format!("layers.{layer}.{norm}.weight"),
            vec![hidden],
            StoredDType::Bf16,
            TensorRole::Normalization,
        ),
    ] {
        match binding {
            Ok(value) => bindings.push(value),
            Err(error) => return Err(error),
        }
    }
    Ok(bindings)
}

pub(super) fn stream_collapse_bindings(
    config: &DeepSeekV4FlashConfig,
    checkpoint: &CheckpointIndex,
) -> Result<Vec<TensorBinding>, ModelError> {
    let multiplier = u64::from(config.hyper_connection_multiplier());
    let hidden = u64::from(config.hidden_size());
    let mut bindings = Vec::new();
    for binding in [
        plain_binding(
            checkpoint,
            "hc_head_base",
            vec![multiplier],
            StoredDType::F32,
            TensorRole::Auxiliary,
        ),
        plain_binding(
            checkpoint,
            "hc_head_fn",
            vec![multiplier, multiplier * hidden],
            StoredDType::F32,
            TensorRole::Weight,
        ),
        plain_binding(
            checkpoint,
            "hc_head_scale",
            vec![1],
            StoredDType::F32,
            TensorRole::Auxiliary,
        ),
    ] {
        match binding {
            Ok(value) => bindings.push(value),
            Err(error) => return Err(error),
        }
    }
    Ok(bindings)
}

pub(super) fn head_bindings(
    config: &DeepSeekV4FlashConfig,
    checkpoint: &CheckpointIndex,
) -> Result<Vec<TensorBinding>, ModelError> {
    match plain_binding(
        checkpoint,
        "head.weight",
        vec![
            u64::from(config.vocabulary_size()),
            u64::from(config.hidden_size()),
        ],
        StoredDType::Bf16,
        TensorRole::Weight,
    ) {
        Ok(value) => Ok(vec![value]),
        Err(error) => Err(error),
    }
}

pub(super) fn validate_mtp_namespaces(
    config: &DeepSeekV4FlashConfig,
    checkpoint: &CheckpointIndex,
) -> Result<usize, ModelError> {
    let mut discovered = BTreeSet::new();
    let mut tensor_count = 0_usize;
    for tensor in checkpoint
        .tensors()
        .filter(|tensor| tensor.name().starts_with("mtp."))
    {
        tensor_count += 1;
        let remainder = match tensor.name().strip_prefix("mtp.") {
            Some(value) => value,
            None => {
                return Err(ModelError::InvalidMtpTensorName {
                    name: tensor.name().to_owned(),
                });
            }
        };
        let (layer, suffix) = match remainder.split_once('.') {
            Some(value) if !value.0.is_empty() && !value.1.is_empty() => value,
            Some(_) | None => {
                return Err(ModelError::InvalidMtpTensorName {
                    name: tensor.name().to_owned(),
                });
            }
        };
        let layer = match layer.parse::<u32>() {
            Ok(value) => value,
            Err(_) => {
                return Err(ModelError::InvalidMtpTensorName {
                    name: tensor.name().to_owned(),
                });
            }
        };
        let _ = suffix;
        discovered.insert(layer);
    }
    let discovered_layers: Vec<u32> = discovered.into_iter().collect();
    let expected_layers: Vec<u32> = (0..config.nextn_predict_layers()).collect();
    if discovered_layers != expected_layers {
        return Err(ModelError::MtpLayerSetMismatch {
            configured_layers: config.nextn_predict_layers(),
            discovered_layers,
        });
    }
    Ok(tensor_count)
}

#[allow(
    clippy::too_many_arguments,
    reason = "the arguments make plan mutation and group ownership explicit"
)]
pub(super) fn append_weight_group(
    bindings: Vec<TensorBinding>,
    kind: WeightGroupKind,
    next_group: &mut u64,
    tensors: &mut Vec<TensorSpec>,
    groups: &mut Vec<WeightGroup>,
) -> Result<WeightGroupId, ModelError> {
    let group_id = WeightGroupId::new(*next_group);
    *next_group = match next_group.checked_add(1) {
        Some(value) => value,
        None => return Err(ModelError::WeightGroupIdOverflow),
    };
    let mut members = Vec::with_capacity(bindings.len());
    for binding in bindings {
        members.push(WeightGroupMember::new(binding.spec.id(), binding.role));
        tensors.push(binding.spec);
    }
    groups.push(WeightGroup::new(group_id, kind, members));
    Ok(group_id)
}
