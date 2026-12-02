use atlas_core::*;

use atlas_testkit::ok;

const HIDDEN: u64 = 8;
const HEADS: u64 = 2;
const HEAD_DIM: u64 = 8;
const ROPE: u64 = 4;
const Q_RANK: u64 = 16;
const GROUPS: u64 = 2;
const O_RANK: u64 = 128;

fn rope() -> RopePlan {
    ok(RopePlan::new(10000., None))
}

fn yarn_rope() -> RopePlan {
    ok(RopePlan::new(
        160_000.,
        Some(ok(YarnPlan::new(16., 65_536, 32., 1.))),
    ))
}

fn ratio4_compression() -> AttentionCompression {
    ok(AttentionCompression::compressed(
        4,
        ok(CompressorGeometry::new(HEAD_DIM, 2)),
        Some(ok(IndexerGeometry::new(
            2,
            4,
            ok(CompressorGeometry::new(4, 2)),
            2,
        ))),
    ))
}

fn ratio128_compression() -> AttentionCompression {
    ok(AttentionCompression::compressed(
        128,
        ok(CompressorGeometry::new(HEAD_DIM, 1)),
        None,
    ))
}

fn plan_with(
    hidden: u64,
    rope_dims: u64,
    groups: u64,
    o_rank: u64,
    epsilon: f32,
    window: u64,
    compression: AttentionCompression,
) -> Result<LatentSinkAttentionPlan, AttentionPlanError> {
    LatentSinkAttentionPlan::new(
        hidden,
        HEADS,
        HEAD_DIM,
        rope_dims,
        Q_RANK,
        groups,
        o_rank,
        epsilon,
        window,
        rope(),
        compression,
    )
}

fn plan(compression: AttentionCompression) -> LatentSinkAttentionPlan {
    ok(plan_with(
        HIDDEN,
        ROPE,
        GROUPS,
        O_RANK,
        1e-6,
        4,
        compression,
    ))
}

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Float,
    Fp8Weight,
    Fp8Scale,
}

#[derive(Clone)]
struct Member {
    role: TensorRole,
    shape: Vec<u64>,
    kind: Kind,
    dtype: Option<StoredDType>,
}

fn float(role: TensorRole, shape: &[u64]) -> Member {
    Member {
        role,
        shape: shape.to_vec(),
        kind: Kind::Float,
        dtype: None,
    }
}

fn fp8(weight: TensorRole, scale: TensorRole, out: u64, input: u64) -> [Member; 2] {
    [
        Member {
            role: weight,
            shape: vec![out, input],
            kind: Kind::Fp8Weight,
            dtype: None,
        },
        Member {
            role: scale,
            shape: vec![out.div_ceil(128), input.div_ceil(128)],
            kind: Kind::Fp8Scale,
            dtype: None,
        },
    ]
}

fn members(compression: AttentionCompression) -> Vec<Member> {
    use TensorRole::*;
    let query = HEADS * HEAD_DIM;
    let mut all = vec![float(AttentionSink, &[HEADS])];
    all.extend(fp8(QueryDownWeight, QueryDownScale, Q_RANK, HIDDEN));
    all.push(float(QueryNormalization, &[Q_RANK]));
    all.extend(fp8(QueryUpWeight, QueryUpScale, query, Q_RANK));
    all.extend(fp8(KeyValueWeight, KeyValueScale, HEAD_DIM, HIDDEN));
    all.push(float(KeyValueNormalization, &[HEAD_DIM]));
    all.extend(fp8(
        OutputDownWeight,
        OutputDownScale,
        GROUPS * O_RANK,
        query / GROUPS,
    ));
    all.extend(fp8(OutputUpWeight, OutputUpScale, HIDDEN, GROUPS * O_RANK));
    if let AttentionCompression::Compressed {
        ratio,
        compressor,
        indexer,
    } = compression
    {
        let ratio = u64::from(ratio);
        let width = u64::from(compressor.coefficient()) * compressor.head_dim();
        all.push(float(CompressorPositionBias, &[ratio, width]));
        all.push(float(CompressorKeyValueWeight, &[width, HIDDEN]));
        all.push(float(CompressorGateWeight, &[width, HIDDEN]));
        all.push(float(CompressorNormalization, &[compressor.head_dim()]));
        if let Some(indexer) = indexer {
            all.extend(fp8(
                IndexerQueryUpWeight,
                IndexerQueryUpScale,
                indexer.heads() * indexer.head_dim(),
                Q_RANK,
            ));
            all.push(float(IndexerHeadWeight, &[indexer.heads(), HIDDEN]));
            let inner = indexer.compressor();
            let inner_width = u64::from(inner.coefficient()) * inner.head_dim();
            all.push(float(IndexerCompressorPositionBias, &[ratio, inner_width]));
            all.push(float(
                IndexerCompressorKeyValueWeight,
                &[inner_width, HIDDEN],
            ));
            all.push(float(IndexerCompressorGateWeight, &[inner_width, HIDDEN]));
            all.push(float(IndexerCompressorNormalization, &[inner.head_dim()]));
        }
    }
    all
}

fn build_model(
    members: &[Member],
    group_kind: WeightGroupKind,
    attention: LatentSinkAttentionPlan,
    layer: u32,
) -> Result<ModelPlan, PlanError> {
    let ids: Vec<TensorId> = (0..members.len())
        .map(|i| TensorId::new(i as u64))
        .collect();
    let scale_id_of = |index: usize| -> Option<TensorId> {
        if members[index].kind == Kind::Fp8Weight {
            Some(ids[index + 1])
        } else {
            None
        }
    };
    let tensors: Vec<TensorSpec> = members
        .iter()
        .enumerate()
        .map(|(i, m)| {
            let (dtype, quantization) = match m.kind {
                Kind::Float => (m.dtype.unwrap_or(StoredDType::F32), None),
                Kind::Fp8Weight => (
                    m.dtype.unwrap_or(StoredDType::F8E4M3),
                    Some(QuantizationMetadata::new_block([128, 128], scale_id_of(i))),
                ),
                Kind::Fp8Scale => (m.dtype.unwrap_or(StoredDType::F8E8M0), None),
            };
            TensorSpec::new(
                ids[i],
                format!("t{i}"),
                m.shape.clone(),
                dtype,
                quantization,
            )
        })
        .collect();
    let group = WeightGroup::new(
        WeightGroupId::new(1),
        group_kind,
        members
            .iter()
            .enumerate()
            .map(|(i, m)| WeightGroupMember::new(ids[i], m.role))
            .collect(),
    );
    ModelPlan::new(
        "latent",
        tensors,
        vec![group],
        vec![Operation::with_attention(
            layer,
            WeightGroupId::new(1),
            AttentionPlan::LatentSink(attention),
        )],
    )
}

fn build(members: &[Member], compression: AttentionCompression) -> Result<ModelPlan, PlanError> {
    build_model(
        members,
        WeightGroupKind::Attention { layer: 0 },
        plan(compression),
        0,
    )
}

fn attention_error(result: Result<ModelPlan, PlanError>) -> AttentionPlanError {
    match result {
        Err(PlanError::Attention { source, .. }) => source,
        Err(other) => panic!("expected an attention error, received {other:?}"),
        Ok(_) => panic!("expected a rejection, the plan was accepted"),
    }
}

fn all_compressions() -> [AttentionCompression; 3] {
    [
        AttentionCompression::None,
        ratio4_compression(),
        ratio128_compression(),
    ]
}

#[test]
fn valid_plans_exist_for_every_compression_variant() {
    for compression in all_compressions() {
        let model = ok(build(&members(compression), compression));
        let attention = match model.operations()[0].attention() {
            Some(AttentionPlan::LatentSink(value)) => value,
            other => panic!("unexpected attention plan {other:?}"),
        };
        assert_eq!(attention.compression(), compression);
    }
}

#[test]
fn member_counts_are_13_17_and_24() {
    assert_eq!(members(AttentionCompression::None).len(), 13);
    assert_eq!(members(ratio128_compression()).len(), 17);
    assert_eq!(members(ratio4_compression()).len(), 24);
}

#[test]
fn getters_expose_the_validated_geometry() {
    let compression = ratio4_compression();
    let p = ok(LatentSinkAttentionPlan::new(
        HIDDEN,
        HEADS,
        HEAD_DIM,
        ROPE,
        Q_RANK,
        GROUPS,
        O_RANK,
        1e-6,
        4,
        yarn_rope(),
        compression,
    ));
    assert_eq!(p.hidden_size(), HIDDEN);
    assert_eq!(p.heads(), HEADS);
    assert_eq!(p.head_dimension(), HEAD_DIM);
    assert_eq!(p.rotary_dimensions(), ROPE);
    assert_eq!(p.query_rank(), Q_RANK);
    assert_eq!(p.output_groups(), GROUPS);
    assert_eq!(p.output_rank(), O_RANK);
    assert_eq!(p.epsilon(), 1e-6);
    assert_eq!(p.window(), 4);
    assert_eq!(p.query_width(), 16);
    assert_eq!(p.group_width(), 8);
    assert_eq!(p.latent_width(), 256);
    assert_eq!(p.rope().base(), 160_000.);
    let yarn = ok(p.rope().yarn().ok_or("yarn"));
    assert_eq!(yarn.factor(), 16.);
    assert_eq!(yarn.original_sequence_length(), 65_536);
    assert_eq!(yarn.beta_fast(), 32.);
    assert_eq!(yarn.beta_slow(), 1.);
    assert_eq!(p.compression(), compression);
}

#[test]
fn scalar_geometry_rejects_every_invalid_field() {
    let none = AttentionCompression::None;
    let reject = |result: Result<LatentSinkAttentionPlan, AttentionPlanError>,
                  expected: AttentionPlanError| {
        assert_eq!(result.err(), Some(expected));
    };
    use AttentionPlanError::*;
    reject(
        plan_with(0, ROPE, GROUPS, O_RANK, 1e-6, 4, none),
        LatentGeometry,
    );
    reject(
        plan_with(HIDDEN, ROPE, 0, O_RANK, 1e-6, 4, none),
        LatentGeometry,
    );
    reject(
        plan_with(HIDDEN, ROPE, GROUPS, 0, 1e-6, 4, none),
        LatentGeometry,
    );
    reject(
        plan_with(HIDDEN, ROPE, GROUPS, O_RANK, 1e-6, 0, none),
        LatentGeometry,
    );
    reject(
        plan_with(HIDDEN, ROPE, 3, O_RANK, 1e-6, 4, none),
        LatentGeometry,
    );
    for (heads, head_dim, rank, groups) in [
        (0, HEAD_DIM, Q_RANK, GROUPS),
        (HEADS, 0, Q_RANK, GROUPS),
        (HEADS, HEAD_DIM, 0, GROUPS),
        (u64::MAX, 2, Q_RANK, GROUPS),
        (HEADS, HEAD_DIM, u64::MAX, GROUPS),
    ] {
        reject(
            LatentSinkAttentionPlan::new(
                HIDDEN,
                heads,
                head_dim,
                ROPE,
                rank,
                groups,
                O_RANK,
                1e-6,
                4,
                rope(),
                none,
            ),
            LatentGeometry,
        );
    }
    for rope_dims in [0, 3, HEAD_DIM + 2, 1] {
        reject(
            plan_with(HIDDEN, rope_dims, GROUPS, O_RANK, 1e-6, 4, none),
            LatentRotary,
        );
    }
    for epsilon in [0., -1e-6, f32::NAN, f32::INFINITY] {
        reject(
            plan_with(HIDDEN, ROPE, GROUPS, O_RANK, epsilon, 4, none),
            LatentNumericalParameters,
        );
    }
    for rank in [1, 64, 127, 129, 200] {
        reject(
            plan_with(HIDDEN, ROPE, GROUPS, rank, 1e-6, 4, none),
            OutputRankAlignment { output_rank: rank },
        );
    }
    reject(
        plan_with(u64::MAX, ROPE, GROUPS, O_RANK, 1e-6, 4, none),
        LatentGeometry,
    );
    reject(
        plan_with(HIDDEN, ROPE, GROUPS, 1 << 62, 1e-6, 4, none),
        LatentGeometry,
    );
}

#[test]
fn rope_and_yarn_parameters_are_validated() {
    for base in [1., 0.5, 0., -1., f64::NAN, f64::INFINITY] {
        assert_eq!(
            RopePlan::new(base, None).err(),
            Some(AttentionPlanError::LatentNumericalParameters),
            "base {base}"
        );
    }
    assert!(RopePlan::new(1.000_001, None).is_ok());
    for (factor, length, fast, slow) in [
        (0., 100, 32., 1.),
        (-1., 100, 32., 1.),
        (f64::NAN, 100, 32., 1.),
        (16., 0, 32., 1.),
        (16., 100, 0., 1.),
        (16., 100, f64::INFINITY, 1.),
        (16., 100, 32., 0.),
        (16., 100, 32., -1.),
        (16., 100, 32., f64::NAN),
    ] {
        assert_eq!(
            YarnPlan::new(factor, length, fast, slow).err(),
            Some(AttentionPlanError::LatentNumericalParameters),
            "yarn {factor} {length} {fast} {slow}"
        );
    }
    assert!(YarnPlan::new(16., 65_536, 32., 1.).is_ok());
}

#[test]
fn compression_geometry_is_validated() {
    use AttentionPlanError::CompressionGeometry;
    let compressor = |head_dim, coefficient| CompressorGeometry::new(head_dim, coefficient);
    assert_eq!(compressor(0, 1).err(), Some(CompressionGeometry));
    assert_eq!(compressor(8, 0).err(), Some(CompressionGeometry));
    assert_eq!(compressor(8, 3).err(), Some(CompressionGeometry));
    assert!(compressor(8, 1).is_ok());
    assert!(compressor(8, 2).is_ok());
    let inner = ok(compressor(4, 2));
    assert_eq!(
        IndexerGeometry::new(0, 4, inner, 2).err(),
        Some(CompressionGeometry)
    );
    assert_eq!(
        IndexerGeometry::new(2, 0, inner, 2).err(),
        Some(CompressionGeometry)
    );
    assert_eq!(
        IndexerGeometry::new(2, 8, inner, 2).err(),
        Some(CompressionGeometry)
    );
    assert_eq!(
        IndexerGeometry::new(2, 4, inner, 0).err(),
        Some(CompressionGeometry)
    );
    assert_eq!(ok(IndexerGeometry::new(2, 4, inner, 7)).top_k(), 7);
    let main = ok(compressor(8, 2));
    for ratio in [0, 1] {
        assert_eq!(
            AttentionCompression::compressed(ratio, main, None).err(),
            Some(CompressionGeometry),
            "ratio {ratio}"
        );
    }
    let wrong_width = ok(compressor(16, 2));
    let compression = ok(AttentionCompression::compressed(4, wrong_width, None));
    assert_eq!(
        plan_with(HIDDEN, ROPE, GROUPS, O_RANK, 1e-6, 4, compression).err(),
        Some(CompressionGeometry)
    );
}

#[test]
fn only_latent_sink_requires_sequence_state() {
    assert!(AttentionPlan::LatentSink(plan(AttentionCompression::None)).requires_sequence_state());
    assert!(AttentionPlan::LatentSink(plan(ratio4_compression())).requires_sequence_state());
    assert!(!AttentionPlan::Unsupported.requires_sequence_state());
    let dense = ok(DenseAttentionPlan::new(4, 2, 2, 2, 1e-5, 10000.));
    assert!(!AttentionPlan::DensePrefix(dense).requires_sequence_state());
}

#[test]
fn every_missing_role_is_rejected_for_every_variant() {
    for compression in all_compressions() {
        let all = members(compression);
        for missing in 0..all.len() {
            let removed = &all[missing];
            let error = attention_error(build_redirected(
                &all,
                compression,
                &|i| i + 1,
                &|i| i,
                Some(missing),
            ));
            assert!(
                matches!(
                    error,
                    AttentionPlanError::LatentRoleCount { .. }
                        | AttentionPlanError::LatentTensorRole { .. }
                ),
                "missing {:?}: {error:?}",
                removed.role
            );
        }
    }
}

#[test]
fn extra_and_duplicate_roles_are_rejected() {
    let compression = ratio4_compression();
    let all = members(compression);
    let mut extra = all.clone();
    extra.push(float(TensorRole::Auxiliary, &[1]));
    assert_eq!(
        attention_error(build(&extra, compression)),
        AttentionPlanError::LatentRoleCount {
            expected: 24,
            actual: 25
        }
    );
    let mut duplicate = all.clone();
    duplicate[0].role = TensorRole::QueryNormalization;
    assert!(matches!(
        attention_error(build(&duplicate, compression)),
        AttentionPlanError::LatentTensorRole { .. }
    ));
}

#[test]
fn every_role_rejects_a_wrong_shape() {
    for compression in all_compressions() {
        let all = members(compression);
        for index in 0..all.len() {
            let role = all[index].role;
            let mut changed = all.clone();
            changed[index].shape.push(1);
            match all[index].kind {
                Kind::Float => assert_eq!(
                    attention_error(build(&changed, compression)),
                    AttentionPlanError::LatentTensorShape { role },
                    "float role {role:?}"
                ),
                // A rank change of an FP8 weight or scale is already refused by
                // the model plan's generic quantization checks.
                Kind::Fp8Weight | Kind::Fp8Scale => assert!(
                    matches!(
                        build(&changed, compression),
                        Err(PlanError::QuantizationRankMismatch { .. }
                            | PlanError::QuantizationScaleRankMismatch { .. })
                    ),
                    "fp8 role {role:?}"
                ),
            }
            // A weight that is self-consistent with its scale (one more block row)
            // but has the wrong size for its role is refused by the attention plan.
            if all[index].kind == Kind::Fp8Weight {
                let mut resized = all.clone();
                resized[index].shape[0] += 128;
                resized[index + 1].shape[0] += 1;
                assert_eq!(
                    attention_error(build(&resized, compression)),
                    AttentionPlanError::LatentTensorShape { role },
                    "resized fp8 role {role:?}"
                );
            }
        }
    }
}

#[test]
fn every_float_role_requires_f32_or_bf16() {
    for compression in all_compressions() {
        let all = members(compression);
        for index in 0..all.len() {
            if all[index].kind != Kind::Float {
                continue;
            }
            for dtype in [StoredDType::F32, StoredDType::Bf16] {
                let mut changed = all.clone();
                changed[index].dtype = Some(dtype);
                assert!(
                    build(&changed, compression).is_ok(),
                    "{:?} {dtype:?}",
                    all[index].role
                );
            }
            for dtype in [StoredDType::F16, StoredDType::I8, StoredDType::F8E4M3] {
                let mut changed = all.clone();
                changed[index].dtype = Some(dtype);
                assert_eq!(
                    attention_error(build(&changed, compression)),
                    AttentionPlanError::LatentTensorDType {
                        role: all[index].role,
                        dtype
                    },
                    "{:?}",
                    all[index].role
                );
            }
        }
    }
}

#[test]
fn every_fp8_pair_rejects_wrong_dtypes_scale_links_and_missing_quantization() {
    let compression = ratio4_compression();
    let all = members(compression);
    for index in 0..all.len() {
        if all[index].kind != Kind::Fp8Weight {
            continue;
        }
        let role = all[index].role;
        let mut bad_weight = all.clone();
        bad_weight[index].dtype = Some(StoredDType::F32);
        assert!(
            matches!(
                attention_error(build(&bad_weight, compression)),
                AttentionPlanError::LatentFp8 {
                    role: actual,
                    source: BlockScaledFp8Error::WeightDType { .. },
                } if actual == role
            ),
            "weight dtype {role:?}"
        );
        let mut bad_scale = all.clone();
        bad_scale[index + 1].dtype = Some(StoredDType::F32);
        assert!(
            matches!(
                attention_error(build(&bad_scale, compression)),
                AttentionPlanError::LatentFp8 {
                    role: actual,
                    source: BlockScaledFp8Error::ScaleDType { .. },
                } if actual == role
            ),
            "scale dtype {role:?}"
        );
        // A scale of the right rank but the wrong extent is refused by the model
        // plan's generic quantization check.
        let mut bad_shape = all.clone();
        bad_shape[index + 1].shape[0] += 1;
        assert!(
            matches!(
                build(&bad_shape, compression),
                Err(PlanError::QuantizationScaleShapeMismatch { .. })
            ),
            "scale shape {role:?}"
        );
    }
}

fn build_redirected(
    all: &[Member],
    compression: AttentionCompression,
    scale_of: &dyn Fn(usize) -> usize,
    tensor_of: &dyn Fn(usize) -> usize,
    omit: Option<usize>,
) -> Result<ModelPlan, PlanError> {
    let tensors: Vec<TensorSpec> = all
        .iter()
        .enumerate()
        .map(|(i, m)| {
            let (dtype, quantization) = match m.kind {
                Kind::Float => (StoredDType::F32, None),
                Kind::Fp8Weight => (
                    StoredDType::F8E4M3,
                    Some(QuantizationMetadata::new_block(
                        [128, 128],
                        Some(TensorId::new(scale_of(i) as u64)),
                    )),
                ),
                Kind::Fp8Scale => (StoredDType::F8E8M0, None),
            };
            TensorSpec::new(
                TensorId::new(i as u64),
                format!("t{i}"),
                m.shape.clone(),
                dtype,
                quantization,
            )
        })
        .collect();
    let group = WeightGroup::new(
        WeightGroupId::new(1),
        WeightGroupKind::Attention { layer: 0 },
        all.iter()
            .enumerate()
            .filter(|(i, _)| Some(*i) != omit)
            .map(|(i, m)| WeightGroupMember::new(TensorId::new(tensor_of(i) as u64), m.role))
            .collect(),
    );
    ModelPlan::new(
        "redirected",
        tensors,
        vec![group],
        vec![Operation::with_attention(
            0,
            WeightGroupId::new(1),
            AttentionPlan::LatentSink(plan(compression)),
        )],
    )
}

#[test]
fn a_weight_declaring_another_scale_than_its_member_is_rejected() {
    let compression = AttentionCompression::None;
    let all = members(compression);
    // Members: 1 QueryDownWeight, 2 its scale, 4 QueryUpWeight, 5 its scale.
    // QueryUpWeight declares the QueryDown scale (also [1, 1]) instead of its own.
    let result = build_redirected(
        &all,
        compression,
        &|i| if i == 4 { 2 } else { i + 1 },
        &|i| i,
        None,
    );
    assert!(matches!(
        attention_error(result),
        AttentionPlanError::LatentFp8 {
            role: TensorRole::QueryUpWeight,
            source: BlockScaledFp8Error::ScaleLinkMismatch { .. },
        }
    ));
}

#[test]
fn an_fp8_weight_without_quantization_metadata_is_rejected() {
    let compression = AttentionCompression::None;
    let all = members(compression);
    let ids: Vec<TensorId> = (0..all.len()).map(|i| TensorId::new(i as u64)).collect();
    let tensors: Vec<TensorSpec> = all
        .iter()
        .enumerate()
        .map(|(i, m)| {
            let (dtype, quantization) = match m.kind {
                Kind::Float => (StoredDType::F32, None),
                Kind::Fp8Weight => (StoredDType::F8E4M3, None),
                Kind::Fp8Scale => (StoredDType::F8E8M0, None),
            };
            TensorSpec::new(
                ids[i],
                format!("t{i}"),
                m.shape.clone(),
                dtype,
                quantization,
            )
        })
        .collect();
    let group = WeightGroup::new(
        WeightGroupId::new(1),
        WeightGroupKind::Attention { layer: 0 },
        all.iter()
            .enumerate()
            .map(|(i, m)| WeightGroupMember::new(ids[i], m.role))
            .collect(),
    );
    let result = ModelPlan::new(
        "bare",
        tensors,
        vec![group],
        vec![Operation::with_attention(
            0,
            WeightGroupId::new(1),
            AttentionPlan::LatentSink(plan(compression)),
        )],
    );
    assert!(matches!(
        attention_error(result),
        AttentionPlanError::LatentFp8 {
            source: BlockScaledFp8Error::MissingQuantization,
            ..
        }
    ));
}

#[test]
fn one_tensor_cannot_fill_two_roles() {
    let compression = AttentionCompression::None;
    let all = members(compression);
    // QueryDown (out 16, in 8) and KeyValue (out 8, in 8) scales are both
    // [1, 1]. Both weights declare the QueryDown scale, and the KeyValueScale
    // role is filled by that same tensor, so every pair is individually valid.
    let result = build_redirected(
        &all,
        compression,
        &|i| if i == 6 { 2 } else { i + 1 },
        &|i| if i == 7 { 2 } else { i },
        None,
    );
    assert!(matches!(
        attention_error(result),
        AttentionPlanError::LatentTensorRole {
            role: TensorRole::KeyValueScale
        }
    ));
}

#[test]
fn group_kind_layer_and_operation_contract_are_enforced() {
    let compression = AttentionCompression::None;
    let all = members(compression);
    for kind in [
        WeightGroupKind::Attention { layer: 1 },
        WeightGroupKind::Embedding,
        WeightGroupKind::Normalization,
    ] {
        assert_eq!(
            attention_error(build_model(&all, kind, plan(compression), 0)),
            AttentionPlanError::LatentWeightGroup
        );
    }
    assert_eq!(
        attention_error(build_model(
            &all,
            WeightGroupKind::Attention { layer: 0 },
            plan(compression),
            1
        )),
        AttentionPlanError::LatentWeightGroup
    );
}
