use std::{
    borrow::Cow,
    collections::{BTreeMap, BTreeSet},
};

use crate::{
    AttentionPlanError, BlockScaledFp8Error, BlockScaledFp8Pair, CompressedSource,
    CompressorPooling, SelectionSource, StoredDType, TensorId, TensorRole, TensorSpec, WeightGroup,
    WeightGroupKind, WeightGroupMember,
};

use super::{AttentionCompression, LatentSinkAttentionPlan};

impl LatentSinkAttentionPlan {
    pub(crate) fn validate_group(
        self,
        layer: u32,
        group: &WeightGroup,
        tensors: &BTreeMap<TensorId, TensorSpec>,
    ) -> Result<(), AttentionPlanError> {
        if group.kind() != &(WeightGroupKind::Attention { layer }) {
            return Err(AttentionPlanError::LatentWeightGroup);
        }
        let expected = self.expected_members();
        let expected_count: usize = expected
            .iter()
            .map(|member| match member {
                Expected::Float { .. } => 1,
                Expected::Fp8 { weight, scale, .. } => {
                    2 - usize::from(is_lone_matrix(group, tensors, *weight, *scale))
                }
            })
            .sum();
        if group.members().len() != expected_count {
            return Err(AttentionPlanError::LatentRoleCount {
                expected: expected_count,
                actual: group.members().len(),
            });
        }
        let mut by_role: BTreeMap<TensorRole, &WeightGroupMember> = BTreeMap::new();
        let mut identities = BTreeSet::new();
        for member in group.members() {
            if by_role.insert(member.role(), member).is_some()
                || !identities.insert(member.tensor())
            {
                return Err(AttentionPlanError::LatentTensorRole {
                    role: member.role(),
                });
            }
        }
        let find = |role: TensorRole| -> Result<Cow<'_, TensorSpec>, AttentionPlanError> {
            match by_role.get(&role) {
                Some(member) => match member.effective_spec(tensors) {
                    Some(spec) => Ok(spec),
                    None => Err(AttentionPlanError::LatentTensorShape { role }),
                },
                None => Err(AttentionPlanError::LatentTensorRole { role }),
            }
        };
        for member in expected {
            match member {
                Expected::Float { role, shape } => {
                    let spec = match find(role) {
                        Ok(value) => value,
                        Err(error) => return Err(error),
                    };
                    if spec.shape() != shape
                        || spec.quantization().is_some()
                        || spec.packed_layout().is_some()
                    {
                        return Err(AttentionPlanError::LatentTensorShape { role });
                    }
                    if !match spec.stored_dtype() {
                        StoredDType::F32 | StoredDType::Bf16 => true,
                        dtype => dtype.is_lone_matrix() && is_projection(role),
                    } {
                        return Err(AttentionPlanError::LatentTensorDType {
                            role,
                            dtype: spec.stored_dtype(),
                        });
                    }
                }
                Expected::Fp8 {
                    weight,
                    scale,
                    out_features,
                    in_features,
                } => {
                    let weight_spec = match find(weight) {
                        Ok(value) => value,
                        Err(error) => return Err(error),
                    };
                    if is_lone_matrix(group, tensors, weight, scale) {
                        if weight_spec.shape() != [out_features, in_features]
                            || weight_spec.quantization().is_some()
                            || weight_spec.packed_layout().is_some()
                        {
                            return Err(AttentionPlanError::LatentTensorShape { role: weight });
                        }
                        continue;
                    }
                    let scale_spec = match find(scale) {
                        Ok(value) => value,
                        Err(error) => return Err(error),
                    };
                    let pair = match BlockScaledFp8Pair::new(&weight_spec, &scale_spec) {
                        Ok(value) => value,
                        Err(source) => {
                            return Err(AttentionPlanError::LatentFp8 {
                                role: weight,
                                source,
                            });
                        }
                    };
                    if pair.block_edge() != self.block_edge {
                        let edge = pair.block_edge().get();
                        return Err(AttentionPlanError::LatentFp8 {
                            role: weight,
                            source: BlockScaledFp8Error::UnsupportedBlock {
                                block: [edge, edge],
                            },
                        });
                    }
                    if pair.out_features() != out_features || pair.in_features() != in_features {
                        return Err(AttentionPlanError::LatentTensorShape { role: weight });
                    }
                }
            }
        }
        Ok(())
    }

    fn expected_members(self) -> Vec<Expected> {
        use TensorRole::*;
        let float = |role, shape: Vec<u64>| Expected::Float { role, shape };
        let fp8 = |weight, scale, out_features, in_features| Expected::Fp8 {
            weight,
            scale,
            out_features,
            in_features,
        };
        let mut members = vec![
            float(AttentionSink, vec![self.heads]),
            fp8(
                QueryDownWeight,
                QueryDownScale,
                self.query_rank,
                self.hidden_size,
            ),
            float(QueryNormalization, vec![self.query_rank]),
            fp8(
                QueryUpWeight,
                QueryUpScale,
                self.query_width(),
                self.query_rank,
            ),
            fp8(
                KeyValueWeight,
                KeyValueScale,
                self.head_dimension,
                self.hidden_size,
            ),
            float(KeyValueNormalization, vec![self.head_dimension]),
            fp8(
                OutputDownWeight,
                OutputDownScale,
                self.latent_width(),
                self.group_width(),
            ),
            fp8(
                OutputUpWeight,
                OutputUpScale,
                self.hidden_size,
                self.latent_width(),
            ),
        ];
        if let AttentionCompression::Compressed {
            ratio,
            compressor,
            indexer,
        } = self.compression
        {
            let ratio = u64::from(ratio);
            let width = u64::from(compressor.coefficient) * compressor.head_dim;
            members.push(float(CompressorPositionBias, vec![ratio, width]));
            members.push(float(
                CompressorKeyValueWeight,
                vec![width, self.hidden_size],
            ));
            members.push(float(CompressorGateWeight, vec![width, self.hidden_size]));
            members.push(float(CompressorNormalization, vec![compressor.head_dim]));
            if let Some(indexer) = indexer {
                members.push(fp8(
                    IndexerQueryUpWeight,
                    IndexerQueryUpScale,
                    indexer.heads() * indexer.head_dim(),
                    self.query_rank,
                ));
                members.push(float(
                    IndexerHeadWeight,
                    vec![indexer.heads(), self.hidden_size],
                ));
                let inner = indexer.compressor();
                let inner_width = u64::from(inner.coefficient) * inner.head_dim;
                members.push(float(
                    IndexerCompressorPositionBias,
                    vec![ratio, inner_width],
                ));
                members.push(float(
                    IndexerCompressorKeyValueWeight,
                    vec![inner_width, self.hidden_size],
                ));
                members.push(float(
                    IndexerCompressorGateWeight,
                    vec![inner_width, self.hidden_size],
                ));
                members.push(float(IndexerCompressorNormalization, vec![inner.head_dim]));
            }
        }
        if let AttentionCompression::Shared {
            compressed,
            selection,
            ..
        } = self.compression
        {
            let owned = match compressed {
                CompressedSource::Own(compressor) => Some(compressor),
                CompressedSource::Layer(_) => None,
            };
            if let Some(compressor) = owned {
                let projection = vec![compressor.head_dim, self.hidden_size];
                members.push(float(CompressorKeyValueWeight, projection.clone()));
                if compressor.pooling == CompressorPooling::Gate {
                    members.push(float(CompressorGateWeight, projection));
                }
                members.push(float(CompressorNormalization, vec![compressor.head_dim]));
            }
            if let SelectionSource::Own { indexer, .. } = selection {
                members.push(fp8(
                    IndexerQueryUpWeight,
                    IndexerQueryUpScale,
                    indexer.heads() * indexer.head_dim(),
                    self.query_rank,
                ));
                members.push(float(
                    IndexerHeadWeight,
                    vec![indexer.heads(), self.hidden_size],
                ));
                if owned.is_some() {
                    members.push(float(
                        IndexerKeyWeight,
                        vec![indexer.head_dim(), self.head_dimension],
                    ));
                    members.push(float(IndexerKeyNormalization, vec![indexer.head_dim()]));
                }
            }
        }
        members
    }
}

/// Whether the group stores the projection as one dense matrix instead of the
/// block-scaled FP8 pair.
fn is_lone_matrix(
    group: &WeightGroup,
    tensors: &BTreeMap<TensorId, TensorSpec>,
    weight: TensorRole,
    scale: TensorRole,
) -> bool {
    let mut dense = false;
    for member in group.members() {
        if member.role() == scale {
            return false;
        }
        if member.role() == weight {
            dense = member
                .effective_spec(tensors)
                .is_some_and(|spec| spec.stored_dtype().is_lone_matrix());
        }
    }
    dense
}

/// Dense members read by a matrix-vector product; the others are vectors and
/// position tables that no kernel reads in blocks.
const fn is_projection(role: TensorRole) -> bool {
    matches!(
        role,
        TensorRole::CompressorKeyValueWeight
            | TensorRole::CompressorGateWeight
            | TensorRole::IndexerHeadWeight
            | TensorRole::IndexerKeyWeight
            | TensorRole::IndexerCompressorKeyValueWeight
            | TensorRole::IndexerCompressorGateWeight
    )
}

enum Expected {
    Float {
        role: TensorRole,
        shape: Vec<u64>,
    },
    Fp8 {
        weight: TensorRole,
        scale: TensorRole,
        out_features: u64,
        in_features: u64,
    },
}
