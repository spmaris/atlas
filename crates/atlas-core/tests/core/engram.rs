use atlas_core::{
    EngramPlan, ModelPlan, NgramPlanError, Operation, PlanError, QuantizationMetadata, StoredDType,
    TensorId, TensorRole, TensorSpec, WeightGroup, WeightGroupId, WeightGroupKind,
    WeightGroupMember,
};
use atlas_testkit::ok;

const TABLE: TensorId = TensorId::new(0);
const TABLE_SCALE: TensorId = TensorId::new(1);
const PROJECTION: TensorId = TensorId::new(2);
const PROJECTION_SCALE: TensorId = TensorId::new(3);
const GROUP: WeightGroupId = WeightGroupId::new(0);

/// Two streams of width 32, 2- and 3-grams with two heads each.
fn engram(buckets: Vec<u64>) -> Result<EngramPlan, NgramPlanError> {
    hashed(buckets, vec![3, 5, 7])
}

fn hashed(buckets: Vec<u64>, multipliers: Vec<i64>) -> Result<EngramPlan, NgramPlanError> {
    EngramPlan::new(
        2,
        32,
        3,
        2,
        32,
        buckets,
        multipliers,
        50,
        2,
        1e-20,
        TABLE,
        Some(TABLE_SCALE),
    )
}

fn plan() -> EngramPlan {
    ok(engram(vec![5, 7, 11, 13]))
}

fn scaled(id: TensorId, shape: [u64; 2], block: [u32; 2], scale: TensorId) -> TensorSpec {
    TensorSpec::new(
        id,
        format!("t{}", id.value()),
        shape.to_vec(),
        StoredDType::F8E4M3,
        Some(QuantizationMetadata::new_block(block, Some(scale))),
    )
}

fn plain(id: u64, shape: &[u64], dtype: StoredDType) -> TensorSpec {
    TensorSpec::new(
        TensorId::new(id),
        format!("t{id}"),
        shape.to_vec(),
        dtype,
        None,
    )
}

fn tensors() -> Vec<TensorSpec> {
    vec![
        scaled(TABLE, [36, 32], [1, 32], TABLE_SCALE),
        plain(1, &[36, 1], StoredDType::F8E8M0),
        scaled(PROJECTION, [96, 128], [32, 32], PROJECTION_SCALE),
        plain(3, &[3, 4], StoredDType::F8E8M0),
        plain(4, &[2, 32], StoredDType::Bf16),
        plain(5, &[2, 32], StoredDType::Bf16),
        plain(6, &[2, 32], StoredDType::Bf16),
    ]
}

fn members() -> Vec<WeightGroupMember> {
    [
        (2, TensorRole::EngramKeyValueWeight),
        (3, TensorRole::EngramKeyValueScale),
        (4, TensorRole::EngramQueryWeight),
        (5, TensorRole::EngramKeyWeight),
    ]
    .map(|(id, role)| WeightGroupMember::new(TensorId::new(id), role))
    .into()
}

fn build(
    tensors: Vec<TensorSpec>,
    members: Vec<WeightGroupMember>,
    plan: EngramPlan,
) -> Result<ModelPlan, PlanError> {
    ModelPlan::new(
        "engram",
        tensors,
        vec![WeightGroup::new(
            GROUP,
            WeightGroupKind::NgramEmbedding { layer: 1 },
            members,
        )],
        vec![Operation::with_engram(1, GROUP, plan)],
    )
}

fn rejected(result: Result<ModelPlan, PlanError>) -> NgramPlanError {
    match result {
        Err(PlanError::Ngram { source, .. }) => source,
        Err(other) => panic!("expected an n-gram error, received {other:?}"),
        Ok(_) => panic!("the plan was accepted"),
    }
}

#[test]
fn the_table_spans_all_bucket_ranges_and_stays_out_of_the_group() {
    let engram = plan();
    assert_eq!(engram.table_rows(), 36);
    assert_eq!(engram.embed_dim(), 128);
    let model = ok(build(tensors(), members(), engram.clone()));
    let operation = &model.operations()[0];
    assert_eq!(operation.engram(), Some(&engram));
    // The other n-gram form is a different operation payload.
    assert_eq!(operation.ngram_embedding(), None);
}

#[test]
fn geometry_is_validated() {
    use NgramPlanError::EngramGeometry;
    for buckets in [
        vec![5, 7, 11],
        vec![5, 7, 11, 0],
        vec![u64::MAX, 1, 1, 1],
        Vec::new(),
    ] {
        assert_eq!(engram(buckets).err(), Some(EngramGeometry));
    }
    let with = |streams, hidden, ngram, heads, row_width, classes, epsilon| {
        EngramPlan::new(
            streams,
            hidden,
            ngram,
            heads,
            row_width,
            vec![5, 7, 11, 13],
            vec![1; ngram as usize],
            classes,
            2,
            epsilon,
            TABLE,
            Some(TABLE_SCALE),
        )
        .err()
    };
    assert_eq!(with(0, 32, 3, 2, 32, 50, 1e-6), Some(EngramGeometry));
    assert_eq!(with(2, 0, 3, 2, 32, 50, 1e-6), Some(EngramGeometry));
    assert_eq!(with(2, 32, 1, 2, 32, 50, 1e-6), Some(EngramGeometry));
    assert_eq!(with(2, 32, 3, 0, 32, 50, 1e-6), Some(EngramGeometry));
    assert_eq!(with(2, 32, 3, 2, 48, 50, 1e-6), Some(EngramGeometry));
    assert_eq!(with(2, 32, 3, 2, 32, 0, 1e-6), Some(EngramGeometry));
    assert_eq!(
        with(2, 32, 3, 2, 32, 50, 0.0),
        Some(NgramPlanError::Epsilon)
    );
}

#[test]
fn every_look_back_distance_has_a_multiplier_that_cannot_overflow() {
    let with = |multipliers| hashed(vec![5, 7, 11, 13], multipliers).err();
    let refused = Some(NgramPlanError::EngramMultipliers);
    assert_eq!(with(vec![3, 5]), refused);
    assert_eq!(with(vec![3, 5, 7, 9]), refused);
    assert_eq!(with(vec![3, 0, 7]), refused);
    assert_eq!(with(vec![3, 5, -7]), refused);
    // 50 classes: the largest class is 49.
    assert_eq!(with(vec![3, 5, i64::MAX / 49]), None);
    assert_eq!(with(vec![3, 5, i64::MAX / 49 + 1]), refused);
}

#[test]
fn a_table_of_another_form_is_refused() {
    let table_error = |tensor| NgramPlanError::TableTensor { tensor };
    let mut fewer_rows = tensors();
    fewer_rows[0] = scaled(TABLE, [35, 32], [1, 32], TABLE_SCALE);
    fewer_rows[1] = plain(1, &[35, 1], StoredDType::F8E8M0);
    assert_eq!(
        rejected(build(fewer_rows, members(), plan())),
        table_error(TABLE)
    );
    let mut other_scale_type = tensors();
    other_scale_type[1] = plain(1, &[36, 1], StoredDType::F8E4M3);
    assert_eq!(
        rejected(build(other_scale_type, members(), plan())),
        table_error(TABLE_SCALE)
    );
}

#[test]
fn the_projection_group_holds_exactly_its_roles() {
    let role_error = |role| NgramPlanError::TensorRole { role };
    for missing in 0..4 {
        let mut fewer = members();
        let role = fewer.remove(missing).role();
        assert_eq!(rejected(build(tensors(), fewer, plan())), role_error(role));
    }
    let mut extra = members();
    extra.push(WeightGroupMember::new(
        TensorId::new(6),
        TensorRole::Auxiliary,
    ));
    assert_eq!(
        rejected(build(tensors(), extra, plan())),
        role_error(TensorRole::Auxiliary)
    );
    let mut wide = tensors();
    wide[4] = plain(4, &[2, 64], StoredDType::Bf16);
    assert_eq!(
        rejected(build(wide, members(), plan())),
        role_error(TensorRole::EngramQueryWeight)
    );
}
