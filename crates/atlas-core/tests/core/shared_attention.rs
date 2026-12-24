use atlas_core::{
    AttentionCompression, AttentionPlan, AttentionPlanError, BlockScaledFp8Error, CandidateRole,
    CompressedSource, CompressorGeometry, CompressorPooling, Fp8BlockEdge, LatentIndexer,
    LatentSinkAttentionPlan, ModelPlan, Operation, PlanError, QuantizationMetadata, RopePlan,
    SelectionSource, StoredDType, TensorId, TensorRole, TensorSpec, WeightGroup, WeightGroupId,
    WeightGroupKind, WeightGroupMember,
};
use atlas_testkit::ok;

const HIDDEN: u64 = 64;
const HEADS: u64 = 2;
const HEAD_DIM: u64 = 32;
const ROPE: u64 = 8;
const Q_RANK: u64 = 32;
const GROUPS: u64 = 2;
const O_RANK: u64 = 32;

fn own(ratio: u32) -> CompressedSource {
    let pooling = if ratio == 1 {
        CompressorPooling::Single
    } else {
        CompressorPooling::Gate
    };
    CompressedSource::Own(ok(CompressorGeometry::new(HEAD_DIM, 1)).with_pooling(pooling))
}

fn select(head_dim: u64, candidates: CandidateRole) -> SelectionSource {
    SelectionSource::Own {
        indexer: ok(LatentIndexer::new(2, head_dim, 4)),
        candidates,
    }
}

fn shared(
    ratio: u32,
    compressed: CompressedSource,
    selection: SelectionSource,
) -> AttentionCompression {
    ok(AttentionCompression::shared(ratio, compressed, selection))
}

fn latent(
    compression: AttentionCompression,
    rope_base: f64,
    edge: Fp8BlockEdge,
) -> Result<LatentSinkAttentionPlan, AttentionPlanError> {
    LatentSinkAttentionPlan::with_block_edge(
        HIDDEN,
        HEADS,
        HEAD_DIM,
        ROPE,
        Q_RANK,
        GROUPS,
        O_RANK,
        1e-20,
        4,
        ok(RopePlan::new(rope_base, None)),
        compression,
        edge,
    )
}

/// Role, shape and scale role of every tensor the layer must hold.
fn roles(compression: AttentionCompression) -> Vec<(TensorRole, Vec<u64>, Option<TensorRole>)> {
    use TensorRole::*;
    let query = HEADS * HEAD_DIM;
    let mut list = vec![
        (AttentionSink, vec![HEADS], None),
        (QueryNormalization, vec![Q_RANK], None),
        (KeyValueNormalization, vec![HEAD_DIM], None),
        (QueryDownWeight, vec![Q_RANK, HIDDEN], Some(QueryDownScale)),
        (QueryUpWeight, vec![query, Q_RANK], Some(QueryUpScale)),
        (KeyValueWeight, vec![HEAD_DIM, HIDDEN], Some(KeyValueScale)),
        (
            OutputDownWeight,
            vec![GROUPS * O_RANK, query / GROUPS],
            Some(OutputDownScale),
        ),
        (
            OutputUpWeight,
            vec![HIDDEN, GROUPS * O_RANK],
            Some(OutputUpScale),
        ),
    ];
    let AttentionCompression::Shared {
        ratio,
        compressed,
        selection,
    } = compression
    else {
        return list;
    };
    let owns_rows = matches!(compressed, CompressedSource::Own(_));
    if owns_rows {
        list.push((CompressorKeyValueWeight, vec![HEAD_DIM, HIDDEN], None));
        list.push((CompressorNormalization, vec![HEAD_DIM], None));
        if ratio > 1 {
            list.push((CompressorGateWeight, vec![HEAD_DIM, HIDDEN], None));
        }
    }
    if let SelectionSource::Own { indexer, .. } = selection {
        let (heads, head_dim) = (indexer.heads(), indexer.head_dim());
        list.push((
            IndexerQueryUpWeight,
            vec![heads * head_dim, Q_RANK],
            Some(IndexerQueryUpScale),
        ));
        list.push((IndexerHeadWeight, vec![heads, HIDDEN], None));
        if owns_rows {
            list.push((IndexerKeyWeight, vec![head_dim, HEAD_DIM], None));
            list.push((IndexerKeyNormalization, vec![head_dim], None));
        }
    }
    list
}

fn build_with(
    layers: &[(u32, LatentSinkAttentionPlan)],
    edge: u32,
    skip: Option<TensorRole>,
) -> Result<ModelPlan, PlanError> {
    let (mut tensors, mut groups, mut operations) = (Vec::new(), Vec::new(), Vec::new());
    for (layer, plan) in layers {
        let mut members = Vec::new();
        for (role, shape, scale) in roles(plan.compression()) {
            if skip == Some(role) {
                continue;
            }
            let id = TensorId::new(tensors.len() as u64);
            let name = format!("t{}", tensors.len());
            members.push(WeightGroupMember::new(id, role));
            let Some(scale) = scale else {
                tensors.push(TensorSpec::new(id, name, shape, StoredDType::Bf16, None));
                continue;
            };
            let scale_id = TensorId::new(tensors.len() as u64 + 1);
            let blocks = shape
                .iter()
                .map(|size| size.div_ceil(u64::from(edge)))
                .collect();
            tensors.push(TensorSpec::new(
                id,
                name.clone(),
                shape,
                StoredDType::F8E4M3,
                Some(QuantizationMetadata::new(edge, Some(scale_id))),
            ));
            tensors.push(TensorSpec::new(
                scale_id,
                format!("{name}.scale"),
                blocks,
                StoredDType::F8E8M0,
                None,
            ));
            members.push(WeightGroupMember::new(scale_id, scale));
        }
        groups.push(WeightGroup::new(
            WeightGroupId::new(u64::from(*layer)),
            WeightGroupKind::Attention { layer: *layer },
            members,
        ));
        operations.push(Operation::with_attention(
            *layer,
            WeightGroupId::new(u64::from(*layer)),
            AttentionPlan::LatentSink(*plan),
        ));
    }
    ModelPlan::new("shared", tensors, groups, operations)
}

/// Builds a plan of the given layers, all rotated alike.
fn build(layers: &[(u32, AttentionCompression)]) -> Result<ModelPlan, PlanError> {
    let layers: Vec<_> = layers
        .iter()
        .map(|(layer, compression)| {
            let plan = latent(*compression, 160_000.0, Fp8BlockEdge::Edge32);
            (*layer, ok(plan))
        })
        .collect();
    build_with(&layers, 32, None)
}

fn rejected(result: Result<ModelPlan, PlanError>) -> AttentionPlanError {
    match result {
        Err(PlanError::Attention { source, .. }) => source,
        Err(other) => panic!("expected an attention error, received {other:?}"),
        Ok(_) => panic!("the plan was accepted"),
    }
}

const PRODUCE: CandidateRole = CandidateRole::Produce {
    blocks: 2,
    block: 4,
};

fn source(ratio: u32) -> AttentionCompression {
    shared(ratio, own(ratio), select(16, CandidateRole::None))
}

fn reader(ratio: u32, rows: u32, selection: SelectionSource) -> AttentionCompression {
    shared(ratio, CompressedSource::Layer(rows), selection)
}

#[test]
fn every_layer_role_forms_a_valid_plan() {
    ok(build(&[
        (0, AttentionCompression::None),
        (1, source(2)),
        (2, reader(2, 1, SelectionSource::Layer(1))),
        (3, shared(1, own(1), select(16, PRODUCE))),
        (4, reader(1, 3, SelectionSource::Layer(3))),
        (
            5,
            reader(1, 3, select(16, CandidateRole::Restrict { from: 3 })),
        ),
        (6, reader(1, 3, SelectionSource::Layer(5))),
    ]));
}

#[test]
fn a_source_must_be_an_earlier_latent_layer() {
    let not_earlier = |layer, source_layer| AttentionPlanError::SourceNotEarlier {
        layer,
        source_layer,
    };
    let selection = SelectionSource::Layer(1);
    for (layers, expected) in [
        // Itself, a later layer, a layer that does not exist.
        (vec![(1, reader(2, 1, selection))], not_earlier(1, 1)),
        (
            vec![(1, reader(2, 2, selection)), (2, source(2))],
            not_earlier(1, 2),
        ),
        (
            vec![(1, source(2)), (2, reader(2, 0, selection))],
            not_earlier(2, 0),
        ),
        // A lower number that runs later is not earlier, nor the reverse.
        (
            vec![(2, reader(2, 1, selection)), (1, source(2))],
            not_earlier(2, 1),
        ),
        (
            vec![(2, source(2)), (1, reader(2, 2, selection))],
            not_earlier(1, 2),
        ),
        (
            vec![(1, source(2)), (2, reader(2, 1, SelectionSource::Layer(3)))],
            not_earlier(2, 3),
        ),
    ] {
        assert_eq!(rejected(build(&layers)), expected);
    }
}

#[test]
fn a_source_must_own_what_is_read() {
    let relay = reader(2, 1, SelectionSource::Layer(1));
    let expected = AttentionPlanError::SourceNotOwner {
        layer: 3,
        source_layer: 2,
    };
    // Compressed rows through a reader, a window-only layer as source, and a
    // selection through a layer that made none.
    let through_reader = reader(2, 2, SelectionSource::Layer(1));
    let through_selection = reader(2, 1, SelectionSource::Layer(2));
    for (second, third) in [
        (relay, through_reader),
        (AttentionCompression::None, through_reader),
        (relay, through_selection),
    ] {
        assert_eq!(
            rejected(build(&[(1, source(2)), (2, second), (3, third)])),
            expected
        );
    }
}

#[test]
fn a_reader_has_the_ratio_and_geometry_of_its_source() {
    let reading = reader(1, 1, SelectionSource::Layer(1));
    assert_eq!(
        rejected(build(&[(1, source(2)), (2, reading)])),
        AttentionPlanError::SourceRatio {
            layer: 2,
            source_layer: 1,
            ratio: 1,
            source_ratio: 2
        }
    );
    let geometry = AttentionPlanError::SourceGeometry {
        layer: 2,
        source_layer: 1,
    };
    // Another index-key width.
    let other_keys = reader(2, 1, select(8, CandidateRole::None));
    assert_eq!(
        rejected(build(&[(1, source(2)), (2, other_keys)])),
        geometry
    );
    // Another rotation.
    let reading = reader(2, 1, SelectionSource::Layer(1));
    let edge = Fp8BlockEdge::Edge32;
    let layers = [
        (1, ok(latent(source(2), 160_000.0, edge))),
        (2, ok(latent(reading, 10_000.0, edge))),
    ];
    assert_eq!(rejected(build_with(&layers, 32, None)), geometry);
}

#[test]
fn a_source_without_an_indexer_has_no_keys_to_score() {
    // Layer 2 owns rows but takes the choice of layer 1, over other rows.
    let keyless = shared(2, own(2), SelectionSource::Layer(1));
    assert_eq!(
        rejected(build(&[(1, source(2)), (2, keyless)])),
        AttentionPlanError::SelectionRows {
            layer: 2,
            source_layer: 1
        }
    );
}

#[test]
fn a_restricted_reader_needs_a_producer_over_the_same_rows() {
    let restricted = |rows, from| reader(1, rows, select(16, CandidateRole::Restrict { from }));
    let missing = |layer, source_layer| AttentionPlanError::MissingCandidates {
        layer,
        source_layer,
    };
    let producer = shared(1, own(1), select(16, PRODUCE));
    assert_eq!(
        rejected(build(&[(1, source(1)), (2, restricted(1, 1))])),
        missing(2, 1)
    );
    assert_eq!(
        rejected(build(&[(1, producer), (2, restricted(1, 2))])),
        missing(2, 2)
    );
    assert_eq!(
        rejected(build(&[(1, producer), (2, restricted(1, 7))])),
        missing(2, 7)
    );
    assert_eq!(
        rejected(build(&[
            (1, producer),
            (2, source(1)),
            (3, restricted(2, 1))
        ])),
        AttentionPlanError::SelectionRows {
            layer: 3,
            source_layer: 1
        }
    );
}

#[test]
fn ratio_and_pooling_must_agree() {
    let selection = select(16, CandidateRole::None);
    let pooled = |pooling, coefficient| {
        let geometry = ok(CompressorGeometry::new(HEAD_DIM, coefficient));
        CompressedSource::Own(geometry.with_pooling(pooling))
    };
    use CompressorPooling::{BiasedGate, Gate, Single};
    for (ratio, compressed) in [
        (0, CompressedSource::Layer(1)),
        (0, pooled(Gate, 1)),
        (1, pooled(Gate, 1)),
        (2, pooled(Single, 1)),
        (2, pooled(BiasedGate, 1)),
        (2, pooled(Gate, 2)),
    ] {
        assert_eq!(
            AttentionCompression::shared(ratio, compressed, selection),
            Err(AttentionPlanError::CompressionGeometry),
            "ratio {ratio} {compressed:?}"
        );
    }
    // The layer-local form keeps its position bias.
    let gated = ok(CompressorGeometry::new(HEAD_DIM, 1)).with_pooling(Gate);
    assert_eq!(
        AttentionCompression::compressed(4, gated, None),
        Err(AttentionPlanError::CompressionGeometry)
    );
    for candidates in [
        CandidateRole::Produce {
            blocks: 0,
            block: 4,
        },
        CandidateRole::Produce {
            blocks: 2,
            block: 0,
        },
    ] {
        assert!(AttentionCompression::shared(1, own(1), select(16, candidates)).is_err());
    }
}

#[test]
fn indexer_and_compressor_must_fit_the_attention() {
    for (heads, head_dim, top_k) in [(0, 16, 4), (2, 0, 4), (2, 16, 0), (u64::MAX, 2, 4)] {
        assert_eq!(
            LatentIndexer::new(heads, head_dim, top_k),
            Err(AttentionPlanError::CompressionGeometry)
        );
    }
    let narrow_keys = shared(2, own(2), select(4, CandidateRole::None));
    let wide = ok(CompressorGeometry::new(HEAD_DIM * 2, 1)).with_pooling(CompressorPooling::Gate);
    let wide_rows = shared(
        2,
        CompressedSource::Own(wide),
        select(16, CandidateRole::None),
    );
    for compression in [narrow_keys, wide_rows] {
        assert_eq!(
            latent(compression, 160_000.0, Fp8BlockEdge::Edge32),
            Err(AttentionPlanError::CompressionGeometry)
        );
    }
}

#[test]
fn shared_layers_are_neither_window_only_nor_layer_local() {
    let plan = ok(latent(source(2), 160_000.0, Fp8BlockEdge::Edge32));
    assert!(!plan.is_window_only());
    assert_eq!(plan.compressor_only(), None);
    assert_eq!(plan.indexed_compressor(), None);
}

#[test]
fn each_role_of_an_owning_layer_is_required() {
    let compression = shared(2, own(2), select(16, CandidateRole::None));
    let plan = ok(latent(compression, 160_000.0, Fp8BlockEdge::Edge32));
    ok(build_with(&[(0, plan)], 32, None));
    for (role, _, _) in roles(compression) {
        assert!(
            matches!(
                rejected(build_with(&[(0, plan)], 32, Some(role))),
                AttentionPlanError::LatentRoleCount { .. }
            ),
            "{role:?}"
        );
    }
}

#[test]
fn weights_are_scaled_in_the_blocks_the_plan_names() {
    let small = ok(latent(
        AttentionCompression::None,
        10_000.0,
        Fp8BlockEdge::Edge32,
    ));
    ok(build_with(&[(0, small)], 32, None));
    assert!(matches!(
        rejected(build_with(&[(0, small)], 128, None)),
        AttentionPlanError::LatentFp8 {
            source: BlockScaledFp8Error::UnsupportedBlock { block: [128, 128] },
            ..
        }
    ));
    // Output groups of rank 32 split a 128-wide block.
    assert_eq!(
        latent(AttentionCompression::None, 10_000.0, Fp8BlockEdge::Edge128),
        Err(AttentionPlanError::OutputRankAlignment { output_rank: 32 })
    );
}

#[test]
fn query_head_normalization_is_on_unless_declared_off() {
    let plan = ok(latent(
        AttentionCompression::None,
        10_000.0,
        Fp8BlockEdge::Edge32,
    ));
    assert!(plan.normalizes_query_heads());
    assert!(
        !plan
            .without_query_head_normalization()
            .normalizes_query_heads()
    );
}
