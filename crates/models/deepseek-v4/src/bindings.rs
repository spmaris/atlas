use atlas_checkpoint::CheckpointIndex;
use atlas_core::{
    LogicalElementKind, PackedElementOrder, PackedTensorLayout, QuantizationMetadata, StoredDType,
    TensorId, TensorRole, TensorSpec,
};

use super::DeepSeekV4FlashConfig;
use atlas_model_api::{
    ModelError,
    tensor_spec::{ModelTensorDeclaration, resolve_tensor_spec},
};

pub(super) struct TensorBinding {
    pub(super) spec: TensorSpec,
    pub(super) role: TensorRole,
}

pub(super) fn plain_binding(
    checkpoint: &CheckpointIndex,
    name: impl Into<String>,
    shape: Vec<u64>,
    dtype: StoredDType,
    role: TensorRole,
) -> Result<TensorBinding, ModelError> {
    let declaration = ModelTensorDeclaration::new(name, shape, dtype, None);
    match resolve_tensor_spec(checkpoint, declaration) {
        Ok(spec) => Ok(TensorBinding { spec, role }),
        Err(error) => Err(error),
    }
}

/// A tensor published as BF16 that a GGUF file may hold in another of the types
/// `accepted`.
fn converted_binding(
    checkpoint: &CheckpointIndex,
    name: String,
    shape: Vec<u64>,
    role: TensorRole,
    accepted: impl Fn(StoredDType) -> bool,
) -> Result<TensorBinding, ModelError> {
    let dtype = match checkpoint.tensor_by_name(&name) {
        Some(tensor) if accepted(tensor.dtype()) => tensor.dtype(),
        // The declaration reports the mismatch or the absence.
        Some(_) | None => StoredDType::Bf16,
    };
    plain_binding(checkpoint, name, shape, dtype, role)
}

/// A normalization vector: BF16 as published, F32 in GGUF files.
pub(super) fn norm_binding(
    checkpoint: &CheckpointIndex,
    name: impl Into<String>,
    features: u64,
    role: TensorRole,
) -> Result<TensorBinding, ModelError> {
    converted_binding(checkpoint, name.into(), vec![features], role, |dtype| {
        dtype == StoredDType::F32
    })
}

/// The router matrix: BF16 as published, F32 or BF16 in GGUF files.
pub(super) fn router_binding(
    checkpoint: &CheckpointIndex,
    name: impl Into<String>,
    shape: [u64; 2],
    role: TensorRole,
) -> Result<TensorBinding, ModelError> {
    converted_binding(checkpoint, name.into(), shape.to_vec(), role, |dtype| {
        dtype == StoredDType::F32
    })
}

/// A matrix read by the linear or embedding kernels: BF16 as published, any
/// type those kernels read as stored in GGUF files.
pub(super) fn matrix_binding(
    checkpoint: &CheckpointIndex,
    name: impl Into<String>,
    shape: [u64; 2],
    role: TensorRole,
) -> Result<TensorBinding, ModelError> {
    converted_binding(
        checkpoint,
        name.into(),
        shape.to_vec(),
        role,
        StoredDType::is_lone_matrix,
    )
}

/// An FP8 weight with its block scales, or the same matrix stored without a
/// companion, as GGUF files hold it.
#[allow(
    clippy::too_many_arguments,
    reason = "the arguments keep physical layout, quantization, and semantic role explicit"
)]
pub(super) fn fp8_pair(
    checkpoint: &CheckpointIndex,
    weight_name: impl Into<String>,
    weight_shape: [u64; 2],
    weight_role: TensorRole,
    scale_role: TensorRole,
    block_size: Option<[u32; 2]>,
) -> Result<Vec<TensorBinding>, ModelError> {
    let weight_name = weight_name.into();
    let scale_name = match weight_name.strip_suffix(".weight") {
        Some(stem) => format!("{stem}.scale"),
        None => {
            return Err(ModelError::MissingQuantizationBlock {
                weight: weight_name,
            });
        }
    };
    let stored_alone = checkpoint.tensor_by_name(&scale_name).is_none()
        && checkpoint
            .tensor_by_name(&weight_name)
            .is_some_and(|tensor| tensor.dtype().is_lone_matrix());
    if stored_alone {
        return match matrix_binding(checkpoint, weight_name, weight_shape, weight_role) {
            Ok(value) => Ok(vec![value]),
            Err(error) => Err(error),
        };
    }
    let block_size = match block_size {
        Some(value) => value,
        None => {
            return Err(ModelError::MissingQuantizationBlock {
                weight: weight_name,
            });
        }
    };
    let scale_shape = scale_shape(weight_shape, block_size);
    let quantization = Some(QuantizationMetadata::new_block(
        block_size,
        Some(TensorId::from_name(&scale_name)),
    ));
    let weight = match resolve_tensor_spec(
        checkpoint,
        ModelTensorDeclaration::new(
            weight_name,
            weight_shape.to_vec(),
            StoredDType::F8E4M3,
            quantization,
        ),
    ) {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    let scale = match resolve_tensor_spec(
        checkpoint,
        ModelTensorDeclaration::new(scale_name, scale_shape.to_vec(), StoredDType::F8E8M0, None),
    ) {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    Ok(vec![
        TensorBinding {
            spec: weight,
            role: weight_role,
        },
        TensorBinding {
            spec: scale,
            role: scale_role,
        },
    ])
}

#[allow(
    clippy::too_many_arguments,
    reason = "the arguments keep physical layout, logical layout, and semantic role explicit"
)]
pub(super) fn fp4_pair(
    checkpoint: &CheckpointIndex,
    weight_name: impl Into<String>,
    logical_shape: [u64; 2],
    weight_role: TensorRole,
    scale_role: TensorRole,
) -> Result<Vec<TensorBinding>, ModelError> {
    let weight_name = weight_name.into();
    let scale_name = match weight_name.strip_suffix(".weight") {
        Some(stem) => format!("{stem}.scale"),
        None => {
            return Err(ModelError::MissingQuantizationBlock {
                weight: weight_name,
            });
        }
    };
    let stored_shape = [logical_shape[0], logical_shape[1] / 2];
    let block_size = [1, 32];
    let scale_shape = scale_shape(logical_shape, block_size);
    let quantization = Some(QuantizationMetadata::new_block(
        block_size,
        Some(TensorId::from_name(&scale_name)),
    ));
    let packed_layout = PackedTensorLayout::new(
        LogicalElementKind::Float4E2M1,
        logical_shape.to_vec(),
        1,
        2,
        PackedElementOrder::LowThenHigh,
    );
    let weight = match resolve_tensor_spec(
        checkpoint,
        ModelTensorDeclaration::new_packed(
            weight_name,
            stored_shape.to_vec(),
            StoredDType::I8,
            quantization,
            packed_layout,
        ),
    ) {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    let scale = match resolve_tensor_spec(
        checkpoint,
        ModelTensorDeclaration::new(scale_name, scale_shape.to_vec(), StoredDType::F8E8M0, None),
    ) {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    Ok(vec![
        TensorBinding {
            spec: weight,
            role: weight_role,
        },
        TensorBinding {
            spec: scale,
            role: scale_role,
        },
    ])
}

pub(super) fn attention_bindings(
    config: &DeepSeekV4FlashConfig,
    checkpoint: &CheckpointIndex,
    layer: u32,
) -> Result<Vec<TensorBinding>, ModelError> {
    let hidden = u64::from(config.hidden_size());
    let heads = u64::from(config.attention_heads());
    let head_dim = u64::from(config.head_dim());
    let query_rank = u64::from(config.q_lora_rank());
    let output_groups = u64::from(config.output_groups());
    let output_rank = u64::from(config.output_lora_rank());
    let block_size = config.weight_block_size();
    let prefix = format!("layers.{layer}.attn");
    let mut bindings = Vec::new();
    for binding in [
        plain_binding(
            checkpoint,
            format!("{prefix}.attn_sink"),
            vec![heads],
            StoredDType::F32,
            TensorRole::AttentionSink,
        ),
        norm_binding(
            checkpoint,
            format!("{prefix}.q_norm.weight"),
            query_rank,
            TensorRole::QueryNormalization,
        ),
        norm_binding(
            checkpoint,
            format!("{prefix}.kv_norm.weight"),
            head_dim,
            TensorRole::KeyValueNormalization,
        ),
    ] {
        match binding {
            Ok(value) => bindings.push(value),
            Err(error) => return Err(error),
        }
    }
    for pair in [
        fp8_pair(
            checkpoint,
            format!("{prefix}.wq_a.weight"),
            [query_rank, hidden],
            TensorRole::QueryDownWeight,
            TensorRole::QueryDownScale,
            block_size,
        ),
        fp8_pair(
            checkpoint,
            format!("{prefix}.wq_b.weight"),
            [heads * head_dim, query_rank],
            TensorRole::QueryUpWeight,
            TensorRole::QueryUpScale,
            block_size,
        ),
        fp8_pair(
            checkpoint,
            format!("{prefix}.wkv.weight"),
            [head_dim, hidden],
            TensorRole::KeyValueWeight,
            TensorRole::KeyValueScale,
            block_size,
        ),
        fp8_pair(
            checkpoint,
            format!("{prefix}.wo_a.weight"),
            [
                output_groups * output_rank,
                heads * head_dim / output_groups,
            ],
            TensorRole::OutputDownWeight,
            TensorRole::OutputDownScale,
            block_size,
        ),
        fp8_pair(
            checkpoint,
            format!("{prefix}.wo_b.weight"),
            [hidden, output_groups * output_rank],
            TensorRole::OutputUpWeight,
            TensorRole::OutputUpScale,
            block_size,
        ),
    ] {
        match pair {
            Ok(mut value) => bindings.append(&mut value),
            Err(error) => return Err(error),
        }
    }

    let ratio = match config.compression_ratio(layer) {
        Some(value) => value,
        None => {
            return Err(ModelError::InvalidCompressionRatioCount {
                expected: u64::from(config.layers()) + u64::from(config.nextn_predict_layers()),
                actual: layer as usize,
            });
        }
    };
    if ratio != 0 {
        let coefficient = if ratio == 4 { 2_u64 } else { 1_u64 };
        match append_compressor_bindings(
            checkpoint,
            &format!("{prefix}.compressor"),
            ratio,
            head_dim,
            hidden,
            coefficient,
            COMPRESSOR_ROLES,
            &mut bindings,
        ) {
            Ok(()) => {}
            Err(error) => return Err(error),
        }
        if ratio == 4 {
            let index_heads = u64::from(config.index_heads());
            let index_head_dim = u64::from(config.index_head_dim());
            let index_prefix = format!("{prefix}.indexer");
            match matrix_binding(
                checkpoint,
                format!("{index_prefix}.weights_proj.weight"),
                [index_heads, hidden],
                TensorRole::IndexerHeadWeight,
            ) {
                Ok(value) => bindings.push(value),
                Err(error) => return Err(error),
            }
            match fp8_pair(
                checkpoint,
                format!("{index_prefix}.wq_b.weight"),
                [index_heads * index_head_dim, query_rank],
                TensorRole::IndexerQueryUpWeight,
                TensorRole::IndexerQueryUpScale,
                block_size,
            ) {
                Ok(mut value) => bindings.append(&mut value),
                Err(error) => return Err(error),
            }
            match append_compressor_bindings(
                checkpoint,
                &format!("{index_prefix}.compressor"),
                ratio,
                index_head_dim,
                hidden,
                2,
                INDEXER_COMPRESSOR_ROLES,
                &mut bindings,
            ) {
                Ok(()) => {}
                Err(error) => return Err(error),
            }
        }
    }
    Ok(bindings)
}

const COMPRESSOR_ROLES: [TensorRole; 4] = [
    TensorRole::CompressorPositionBias,
    TensorRole::CompressorKeyValueWeight,
    TensorRole::CompressorGateWeight,
    TensorRole::CompressorNormalization,
];
const INDEXER_COMPRESSOR_ROLES: [TensorRole; 4] = [
    TensorRole::IndexerCompressorPositionBias,
    TensorRole::IndexerCompressorKeyValueWeight,
    TensorRole::IndexerCompressorGateWeight,
    TensorRole::IndexerCompressorNormalization,
];

#[allow(
    clippy::too_many_arguments,
    reason = "compressor tensor geometry and roles are fully explicit at the model boundary"
)]
fn append_compressor_bindings(
    checkpoint: &CheckpointIndex,
    prefix: &str,
    ratio: u32,
    head_dim: u64,
    hidden: u64,
    coefficient: u64,
    roles: [TensorRole; 4],
    bindings: &mut Vec<TensorBinding>,
) -> Result<(), ModelError> {
    let [position_bias, key_value, gate, normalization] = roles;
    for binding in [
        plain_binding(
            checkpoint,
            format!("{prefix}.ape"),
            vec![u64::from(ratio), coefficient * head_dim],
            StoredDType::F32,
            position_bias,
        ),
        norm_binding(
            checkpoint,
            format!("{prefix}.norm.weight"),
            head_dim,
            normalization,
        ),
        matrix_binding(
            checkpoint,
            format!("{prefix}.wgate.weight"),
            [coefficient * head_dim, hidden],
            gate,
        ),
        matrix_binding(
            checkpoint,
            format!("{prefix}.wkv.weight"),
            [coefficient * head_dim, hidden],
            key_value,
        ),
    ] {
        match binding {
            Ok(value) => bindings.push(value),
            Err(error) => return Err(error),
        }
    }
    Ok(())
}

pub(super) fn scale_shape(weight_shape: [u64; 2], block_size: [u32; 2]) -> [u64; 2] {
    [
        weight_shape[0].div_ceil(u64::from(block_size[0])),
        weight_shape[1].div_ceil(u64::from(block_size[1])),
    ]
}
