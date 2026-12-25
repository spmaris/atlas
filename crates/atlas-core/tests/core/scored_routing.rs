use atlas_core::*;

use atlas_testkit::ok;
fn ids(n: u64) -> Vec<WeightGroupId> {
    (0..n).map(|i| WeightGroupId::new(100 + i)).collect()
}
fn scored(
    candidates: u64,
    top_k: usize,
    score: RoutingScore,
    bias: bool,
    normalization: RoutingWeightNormalization,
    scale: f32,
) -> ScoredRoutingPlan {
    ok(ScoredRoutingPlan::new(
        4,
        ids(candidates),
        top_k,
        score,
        bias,
        normalization,
        scale,
    ))
}
fn hashed(
    candidates: u64,
    top_k: usize,
    vocabulary: u64,
    score: RoutingScore,
    normalization: RoutingWeightNormalization,
    scale: f32,
) -> HashedRoutingPlan {
    ok(HashedRoutingPlan::new(
        4,
        ids(candidates),
        top_k,
        vocabulary,
        score,
        normalization,
        scale,
    ))
}
fn selections(d: &RoutingDecision) -> Vec<ExpertSelection> {
    d.selections().collect()
}
fn expert(group: WeightGroupId) -> u64 {
    group.value() - 100
}
fn experts(d: &RoutingDecision) -> Vec<u64> {
    d.selections().map(|e| expert(e.group())).collect()
}
fn sigmoid(x: f32) -> f32 {
    1. / (1. + (-x).exp())
}
fn weight_bits(e: &ExpertSelection) -> Option<u32> {
    e.normalized_weight().map(f32::to_bits)
}

#[test]
fn scored_plan_validates_every_field_and_keeps_the_declaration() {
    let p = scored(
        4,
        2,
        RoutingScore::SqrtSoftplus,
        true,
        RoutingWeightNormalization::Sum,
        1.5,
    );
    assert_eq!(p.hidden_size(), 4);
    assert_eq!(p.candidates(), ids(4));
    assert_eq!(p.top_k(), 2);
    assert_eq!(p.score(), RoutingScore::SqrtSoftplus);
    assert!(p.selection_bias());
    assert_eq!(p.normalization(), RoutingWeightNormalization::Sum);
    assert_eq!(p.scale().to_bits(), 1.5_f32.to_bits());
    let build = |hidden, candidates: Vec<WeightGroupId>, top_k, scale| {
        ScoredRoutingPlan::new(
            hidden,
            candidates,
            top_k,
            RoutingScore::Sigmoid,
            false,
            RoutingWeightNormalization::None,
            scale,
        )
    };
    assert_eq!(build(0, ids(2), 1, 1.), Err(RoutingError::Geometry));
    assert_eq!(build(4, vec![], 1, 1.), Err(RoutingError::Geometry));
    assert_eq!(build(u64::MAX, ids(2), 1, 1.), Err(RoutingError::Geometry));
    assert_eq!(build(4, ids(2), 0, 1.), Err(RoutingError::TopK));
    assert_eq!(build(4, ids(2), 3, 1.), Err(RoutingError::TopK));
    let duplicate = vec![WeightGroupId::new(1), WeightGroupId::new(1)];
    assert_eq!(
        build(4, duplicate, 1, 1.),
        Err(RoutingError::DuplicateCandidate {
            group: WeightGroupId::new(1)
        })
    );
    for scale in [0., -1., f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        assert_eq!(build(4, ids(2), 1, scale), Err(RoutingError::Scale));
    }
    assert!(build(4, ids(2), 2, 1e-30).is_ok());
}

#[test]
fn hashed_plan_validates_every_field_and_maps_tokens_to_rows() {
    let p = hashed(
        4,
        2,
        10,
        RoutingScore::SqrtSoftplus,
        RoutingWeightNormalization::Sum,
        1.5,
    );
    assert_eq!(p.hidden_size(), 4);
    assert_eq!(p.candidates(), ids(4));
    assert_eq!(p.top_k(), 2);
    assert_eq!(p.vocabulary(), 10);
    assert_eq!(p.score(), RoutingScore::SqrtSoftplus);
    assert_eq!(p.normalization(), RoutingWeightNormalization::Sum);
    assert_eq!(p.scale().to_bits(), 1.5_f32.to_bits());
    assert_eq!(ok(p.row_index(TokenId::new(0))), 0);
    assert_eq!(ok(p.row_index(TokenId::new(9))), 9);
    for token in [10, 11, u64::MAX] {
        assert_eq!(
            p.row_index(TokenId::new(token)),
            Err(RoutingError::TokenOutOfVocabulary {
                token,
                vocabulary: 10
            })
        );
    }
    let build = |hidden, candidates: Vec<WeightGroupId>, top_k, vocabulary, scale| {
        HashedRoutingPlan::new(
            hidden,
            candidates,
            top_k,
            vocabulary,
            RoutingScore::Sigmoid,
            RoutingWeightNormalization::None,
            scale,
        )
    };
    assert_eq!(build(0, ids(2), 1, 4, 1.), Err(RoutingError::Geometry));
    assert_eq!(build(4, vec![], 1, 4, 1.), Err(RoutingError::Geometry));
    assert_eq!(build(4, ids(2), 1, 0, 1.), Err(RoutingError::Geometry));
    assert_eq!(
        build(4, ids(2), 2, u64::MAX / 8, 1.),
        Err(RoutingError::Geometry)
    );
    assert_eq!(build(4, ids(2), 0, 4, 1.), Err(RoutingError::TopK));
    assert_eq!(build(4, ids(2), 3, 4, 1.), Err(RoutingError::TopK));
    assert_eq!(
        build(
            4,
            vec![WeightGroupId::new(1), WeightGroupId::new(1)],
            1,
            4,
            1.
        ),
        Err(RoutingError::DuplicateCandidate {
            group: WeightGroupId::new(1)
        })
    );
    assert_eq!(build(4, ids(2), 1, 4, 0.), Err(RoutingError::Scale));
    assert_eq!(build(4, ids(2), 1, 4, f32::NAN), Err(RoutingError::Scale));
}

#[test]
fn sqrt_softplus_scores_follow_the_torch_threshold_and_rank_by_score() {
    let p = scored(
        5,
        5,
        RoutingScore::SqrtSoftplus,
        false,
        RoutingWeightNormalization::None,
        1.,
    );
    let just_above = f32::from_bits(20.0_f32.to_bits() + 1);
    // 100.0 would overflow exp() to infinity; above the threshold softplus is
    // the identity, so the score is exactly sqrt(100) = 10.
    let logits = [0.0, 20.0, just_above, 100.0, -1000.0];
    let d = ok(RoutingDecision::from_scored(&p, &logits, None));
    let s = selections(&d);
    let by_expert = |id: u64| -> ExpertSelection {
        match s.iter().find(|e| expert(e.group()) == id) {
            Some(e) => *e,
            None => panic!("expert {id} was not selected"),
        }
    };
    // Neighbouring logits can collapse to one score after the square root (the
    // spacing of f32 near 4.47 is wider than half the change), so the tie goes
    // to the lower candidate: the order below is pinned, not assumed.
    assert_eq!(experts(&d), [3, 1, 2, 0, 4]);
    assert_eq!(by_expert(3).raw_score().to_bits(), 10.0_f32.to_bits());
    assert_eq!(
        by_expert(2).raw_score().to_bits(),
        just_above.sqrt().to_bits()
    );
    let at_threshold = 20.0_f32.exp().ln_1p().sqrt();
    assert_eq!(by_expert(1).raw_score().to_bits(), at_threshold.to_bits());
    assert_eq!(
        by_expert(0).raw_score().to_bits(),
        std::f32::consts::LN_2.sqrt().to_bits()
    );
    assert!((by_expert(0).raw_score() - 0.832_554_6).abs() < 1e-7);
    assert_eq!(by_expert(4).raw_score(), 0.);
    for (rank, e) in s.iter().enumerate() {
        assert_eq!(e.rank(), rank);
        assert_eq!(weight_bits(e), Some(e.raw_score().to_bits()));
        assert_eq!(e.selection_key().to_bits(), e.raw_score().to_bits());
    }
}

#[test]
fn sigmoid_and_softmax_scores_match_their_definitions() {
    let sigmoid_plan = scored(
        3,
        3,
        RoutingScore::Sigmoid,
        false,
        RoutingWeightNormalization::None,
        1.,
    );
    let d = ok(RoutingDecision::from_scored(
        &sigmoid_plan,
        &[0., 2., -3.],
        None,
    ));
    let s = selections(&d);
    assert_eq!(s.len(), 3);
    assert_eq!(s[0].raw_score().to_bits(), sigmoid(2.).to_bits());
    assert_eq!(s[1].raw_score(), 0.5);
    assert_eq!(s[2].raw_score().to_bits(), sigmoid(-3.).to_bits());
    let softmax = scored(
        3,
        3,
        RoutingScore::Softmax,
        false,
        RoutingWeightNormalization::None,
        1.,
    );
    let d = ok(RoutingDecision::from_scored(&softmax, &[1., 3., 2.], None));
    let s = selections(&d);
    assert_eq!(s.len(), 3);
    let exps: Vec<f32> = [1_f32, 3., 2.].iter().map(|v| (v - 3.).exp()).collect();
    let mut total = 0_f32;
    for e in &exps {
        total += e;
    }
    assert_eq!(s[0].raw_score().to_bits(), (exps[1] / total).to_bits());
    assert_eq!(s[1].raw_score().to_bits(), (exps[2] / total).to_bits());
    assert_eq!(s[2].raw_score().to_bits(), (exps[0] / total).to_bits());
}

#[test]
fn bias_changes_selection_but_never_the_weights() {
    let p = scored(
        4,
        2,
        RoutingScore::Sigmoid,
        true,
        RoutingWeightNormalization::Sum,
        1.,
    );
    let logits = [3., 2., 1., 0.];
    let unbiased = ok(RoutingDecision::from_scored(
        &scored(
            4,
            2,
            RoutingScore::Sigmoid,
            false,
            RoutingWeightNormalization::Sum,
            1.,
        ),
        &logits,
        None,
    ));
    assert_eq!(experts(&unbiased), [0, 1]);
    let bias = [0., 0., 5., 10.];
    let d = ok(RoutingDecision::from_scored(&p, &logits, Some(&bias)));
    assert_eq!(experts(&d), [3, 2]);
    let s = selections(&d);
    let (a, b) = (sigmoid(0.), sigmoid(1.));
    assert_eq!(s[0].raw_score().to_bits(), a.to_bits());
    assert_eq!(s[1].raw_score().to_bits(), b.to_bits());
    assert_eq!(s[0].selection_key().to_bits(), (a + 10.).to_bits());
    assert_eq!(s[1].selection_key().to_bits(), (b + 5.).to_bits());
    let total = a + b;
    assert_eq!(weight_bits(&s[0]), Some((a / total).to_bits()));
    assert_eq!(weight_bits(&s[1]), Some((b / total).to_bits()));
}

#[test]
fn ties_select_the_lower_candidate_index() {
    let p = scored(
        4,
        2,
        RoutingScore::Sigmoid,
        false,
        RoutingWeightNormalization::None,
        1.,
    );
    let d = ok(RoutingDecision::from_scored(&p, &[1., 1., 1., 1.], None));
    assert_eq!(experts(&d), [0, 1]);
    let d = ok(RoutingDecision::from_scored(&p, &[0., 5., 5., 5.], None));
    assert_eq!(experts(&d), [1, 2]);
    let biased = scored(
        4,
        2,
        RoutingScore::Sigmoid,
        true,
        RoutingWeightNormalization::None,
        1.,
    );
    let d = ok(RoutingDecision::from_scored(
        &biased,
        &[0., 0., 0., 0.],
        Some(&[0., 1., 1., 1.]),
    ));
    assert_eq!(experts(&d), [1, 2]);
}

#[test]
fn sum_normalization_and_scale_apply_in_rank_order() {
    let p = scored(
        4,
        2,
        RoutingScore::Sigmoid,
        false,
        RoutingWeightNormalization::Sum,
        1.5,
    );
    let d = ok(RoutingDecision::from_scored(&p, &[0., 0., -9., -9.], None));
    assert_eq!(d.selections().len(), 2);
    for e in selections(&d) {
        assert_eq!(e.raw_score(), 0.5);
        assert_eq!(e.normalized_weight(), Some(0.75));
    }
    let d = ok(RoutingDecision::from_scored(&p, &[1., 3., -9., -9.], None));
    let s = selections(&d);
    assert_eq!(s.len(), 2);
    let (a, b) = (s[0].raw_score(), s[1].raw_score());
    let total = a + b;
    assert_eq!(weight_bits(&s[0]), Some(((a / total) * 1.5).to_bits()));
    assert_eq!(weight_bits(&s[1]), Some(((b / total) * 1.5).to_bits()));
}

#[test]
fn softmax_without_sum_keeps_the_full_softmax_score_times_scale() {
    let p = scored(
        4,
        2,
        RoutingScore::Softmax,
        false,
        RoutingWeightNormalization::None,
        2.,
    );
    let d = ok(RoutingDecision::from_scored(&p, &[0., 0., 0., 0.], None));
    assert_eq!(d.selections().len(), 2);
    for e in selections(&d) {
        assert_eq!(e.raw_score(), 0.25);
        assert_eq!(e.normalized_weight(), Some(0.5));
    }
    let sum = scored(
        4,
        2,
        RoutingScore::Softmax,
        false,
        RoutingWeightNormalization::Sum,
        1.,
    );
    let d = ok(RoutingDecision::from_scored(&sum, &[0., 0., 0., 0.], None));
    assert_eq!(d.selections().len(), 2);
    for e in selections(&d) {
        assert_eq!(e.normalized_weight(), Some(0.5));
    }
}

#[test]
fn hashed_ids_follow_table_order_and_weights_gather_unbiased_scores() {
    let p = hashed(
        4,
        2,
        8,
        RoutingScore::Sigmoid,
        RoutingWeightNormalization::Sum,
        1.5,
    );
    // The table row [2, 0] puts the lower-scoring expert first; the selection is
    // not re-sorted by score.
    let logits = [4., 0., 1., 9.];
    let d = ok(RoutingDecision::from_hashed(
        &p,
        TokenId::new(3),
        &logits,
        &[2, 0],
    ));
    assert_eq!(experts(&d), [2, 0]);
    let s = selections(&d);
    assert_eq!(s[0].rank(), 0);
    assert_eq!(s[1].rank(), 1);
    let (a, b) = (sigmoid(1.), sigmoid(4.));
    assert!(a < b);
    assert_eq!(s[0].raw_score().to_bits(), a.to_bits());
    assert_eq!(s[1].raw_score().to_bits(), b.to_bits());
    let total = a + b;
    assert_eq!(weight_bits(&s[0]), Some(((a / total) * 1.5).to_bits()));
    assert_eq!(weight_bits(&s[1]), Some(((b / total) * 1.5).to_bits()));
    assert_eq!(s[0].selection_key().to_bits(), a.to_bits());
}

#[test]
fn hashed_rows_with_bad_experts_or_tokens_are_typed_errors() {
    let p = hashed(
        4,
        2,
        8,
        RoutingScore::Sigmoid,
        RoutingWeightNormalization::Sum,
        1.,
    );
    let logits = [0.; 4];
    let run = |token: u64, row: &[i64]| {
        RoutingDecision::from_hashed(&p, TokenId::new(token), &logits, row)
    };
    assert_eq!(
        run(0, &[1, -1]),
        Err(RoutingError::HashedNegativeExpert { slot: 1, value: -1 })
    );
    assert_eq!(
        run(0, &[1, 4]),
        Err(RoutingError::HashedExpertOutOfRange {
            slot: 1,
            value: 4,
            candidates: 4
        })
    );
    assert_eq!(
        run(0, &[i64::MAX, 0]),
        Err(RoutingError::HashedExpertOutOfRange {
            slot: 0,
            value: i64::MAX,
            candidates: 4
        })
    );
    assert_eq!(
        run(0, &[2, 2]),
        Err(RoutingError::HashedDuplicateExpert { candidate: 2 })
    );
    assert_eq!(
        run(0, &[1]),
        Err(RoutingError::HashedRowLength {
            expected: 2,
            actual: 1
        })
    );
    assert_eq!(
        run(0, &[0, 1, 2]),
        Err(RoutingError::HashedRowLength {
            expected: 2,
            actual: 3
        })
    );
    assert_eq!(
        run(8, &[0, 1]),
        Err(RoutingError::TokenOutOfVocabulary {
            token: 8,
            vocabulary: 8
        })
    );
    assert_eq!(
        RoutingDecision::from_hashed(&p, TokenId::new(0), &[0.; 3], &[0, 1]),
        Err(RoutingError::ScoreCount)
    );
    assert!(run(7, &[3, 0]).is_ok());
}

#[test]
fn non_finite_inputs_are_rejected_before_any_decision_exists() {
    let p = scored(
        3,
        2,
        RoutingScore::SqrtSoftplus,
        true,
        RoutingWeightNormalization::Sum,
        1.,
    );
    for x in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        assert_eq!(
            RoutingDecision::from_scored(&p, &[0., x, 1.], Some(&[0.; 3])),
            Err(RoutingError::NonFiniteScore { candidate: 1 })
        );
        assert_eq!(
            RoutingDecision::from_scored(&p, &[0., 0., 1.], Some(&[0., 0., x])),
            Err(RoutingError::NonFiniteBias { candidate: 2 })
        );
    }
    let h = hashed(
        3,
        2,
        4,
        RoutingScore::SqrtSoftplus,
        RoutingWeightNormalization::Sum,
        1.,
    );
    assert_eq!(
        RoutingDecision::from_hashed(&h, TokenId::new(0), &[0., f32::NAN, 0.], &[0, 1]),
        Err(RoutingError::NonFiniteScore { candidate: 1 })
    );
    // All selected sigmoid scores underflow to zero: 0 / 0 is not a weight.
    let underflow = scored(
        2,
        2,
        RoutingScore::Sigmoid,
        false,
        RoutingWeightNormalization::Sum,
        1.,
    );
    assert_eq!(
        RoutingDecision::from_scored(&underflow, &[-200., -200.], None),
        Err(RoutingError::NonFiniteWeight { rank: 0 })
    );
}

#[test]
fn bias_declaration_and_length_are_checked() {
    let with_bias = scored(
        3,
        2,
        RoutingScore::Sigmoid,
        true,
        RoutingWeightNormalization::None,
        1.,
    );
    let without_bias = scored(
        3,
        2,
        RoutingScore::Sigmoid,
        false,
        RoutingWeightNormalization::None,
        1.,
    );
    assert_eq!(
        RoutingDecision::from_scored(&with_bias, &[0.; 3], None),
        Err(RoutingError::SelectionBias)
    );
    assert_eq!(
        RoutingDecision::from_scored(&without_bias, &[0.; 3], Some(&[0.; 3])),
        Err(RoutingError::SelectionBias)
    );
    assert_eq!(
        RoutingDecision::from_scored(&with_bias, &[0.; 3], Some(&[0.; 2])),
        Err(RoutingError::BiasCount {
            expected: 3,
            actual: 2
        })
    );
    assert_eq!(
        RoutingDecision::from_scored(&with_bias, &[0.; 2], Some(&[0.; 3])),
        Err(RoutingError::ScoreCount)
    );
}

fn entry(source: &ExpertSelection, rank: usize, weight: Option<Option<f32>>) -> ExpertSelection {
    ExpertSelection::new(
        source.group(),
        rank,
        source.raw_score(),
        match weight {
            Some(w) => w,
            None => source.normalized_weight(),
        },
    )
    .with_selection_key(source.selection_key())
}

#[test]
fn scored_evidence_validation_enforces_biased_key_order_and_exact_weights() {
    let p = scored(
        4,
        2,
        RoutingScore::Sigmoid,
        true,
        RoutingWeightNormalization::Sum,
        1.5,
    );
    let order = ids(4);
    let d = ok(RoutingDecision::from_scored(
        &p,
        &[3., 2., 1., 0.],
        Some(&[0., 0., 5., 10.]),
    ));
    let s = selections(&d);
    // The raw scores ascend (expert 3 scores below expert 2) while the biased
    // keys descend: accepted.
    assert!(s[0].raw_score() < s[1].raw_score());
    assert_eq!(d.validate_scored(&order, &p), Ok(()));
    let bad = Err(RoutingError::DecisionContract);
    let check =
        |entries: Vec<ExpertSelection>| RoutingDecision::new(entries).validate_scored(&order, &p);
    assert_eq!(
        check(vec![entry(&s[1], 0, None), entry(&s[0], 1, None)]),
        bad
    );
    let nudged = s[0]
        .normalized_weight()
        .map(|w| f32::from_bits(w.to_bits() + 1));
    assert_eq!(check(vec![entry(&s[0], 0, Some(nudged)), s[1]]), bad);
    assert_eq!(check(vec![entry(&s[0], 0, Some(None)), s[1]]), bad);
    assert_eq!(
        check(vec![entry(&s[0], 0, Some(Some(f32::NAN))), s[1]]),
        bad
    );
    assert_eq!(check(vec![s[0]]), bad);
    let foreign = ExpertSelection::new(
        WeightGroupId::new(9),
        1,
        s[1].raw_score(),
        s[1].normalized_weight(),
    )
    .with_selection_key(s[1].selection_key());
    assert_eq!(check(vec![s[0], foreign]), bad);
    assert_eq!(check(vec![s[0], entry(&s[0], 1, None)]), bad);
    assert_eq!(check(vec![s[0], entry(&s[1], 5, None)]), bad);
    let tie_plan = scored(
        4,
        2,
        RoutingScore::Sigmoid,
        false,
        RoutingWeightNormalization::None,
        1.,
    );
    let good = ok(RoutingDecision::from_scored(&tie_plan, &[1.; 4], None));
    assert_eq!(good.validate_scored(&order, &tie_plan), Ok(()));
    let g = selections(&good);
    let reversed = RoutingDecision::new(vec![entry(&g[1], 0, None), entry(&g[0], 1, None)]);
    assert_eq!(reversed.validate_scored(&order, &tie_plan), bad);
    let keyed = RoutingDecision::new(vec![g[0].with_selection_key(g[0].raw_score() + 1.), g[1]]);
    assert_eq!(keyed.validate_scored(&order, &tie_plan), bad);
}

#[test]
fn hashed_evidence_validation_never_requires_descending_scores() {
    let p = hashed(
        4,
        2,
        8,
        RoutingScore::Sigmoid,
        RoutingWeightNormalization::Sum,
        1.5,
    );
    let order = ids(4);
    let d = ok(RoutingDecision::from_hashed(
        &p,
        TokenId::new(1),
        &[4., 0., 1., 9.],
        &[2, 0],
    ));
    let s = selections(&d);
    assert!(
        s[0].raw_score() < s[1].raw_score(),
        "table order, not score order"
    );
    assert_eq!(d.validate_hashed(&order, &p), Ok(()));
    let bad = Err(RoutingError::DecisionContract);
    let check =
        |entries: Vec<ExpertSelection>| RoutingDecision::new(entries).validate_hashed(&order, &p);
    let nudged = s[1]
        .normalized_weight()
        .map(|w| f32::from_bits(w.to_bits() + 1));
    assert_eq!(check(vec![s[0], entry(&s[1], 1, Some(nudged))]), bad);
    assert_eq!(check(vec![s[0], entry(&s[0], 1, None)]), bad);
    assert_eq!(check(vec![s[0]]), bad);
    assert_eq!(check(vec![s[0].with_selection_key(1e9), s[1]]), bad);
}

#[test]
fn hashed_rows_validate_without_any_router_scores() {
    let p = hashed(
        4,
        2,
        8,
        RoutingScore::Sigmoid,
        RoutingWeightNormalization::Sum,
        1.,
    );
    assert_eq!(p.expert_ids(TokenId::new(0), &[3, 1]), Ok(vec![3, 1]));
    assert_eq!(
        p.expert_ids(TokenId::new(8), &[3, 1]),
        Err(RoutingError::TokenOutOfVocabulary {
            token: 8,
            vocabulary: 8
        })
    );
    assert_eq!(
        p.expert_ids(TokenId::new(0), &[3, -1]),
        Err(RoutingError::HashedNegativeExpert { slot: 1, value: -1 })
    );
    assert_eq!(
        p.expert_ids(TokenId::new(0), &[4, 1]),
        Err(RoutingError::HashedExpertOutOfRange {
            slot: 0,
            value: 4,
            candidates: 4
        })
    );
    assert_eq!(
        p.expert_ids(TokenId::new(0), &[1, 1]),
        Err(RoutingError::HashedDuplicateExpert { candidate: 1 })
    );
    assert_eq!(
        p.expert_ids(TokenId::new(0), &[1]),
        Err(RoutingError::HashedRowLength {
            expected: 2,
            actual: 1
        })
    );
}

#[test]
fn a_sum_epsilon_makes_vanishing_scores_weigh_nothing_instead_of_failing() {
    let epsilon = ok(SumEpsilon::new(1e-20));
    let with = |normalization| scored(3, 2, RoutingScore::SqrtSoftplus, false, normalization, 1.5);
    let plain = with(RoutingWeightNormalization::Sum);
    let guarded = with(RoutingWeightNormalization::SumWithEpsilon(epsilon));
    // softplus underflows to zero below about -104.
    let vanishing = [-200.0, -300.0, -400.0];
    assert_eq!(
        RoutingDecision::from_scored(&plain, &vanishing, None),
        Err(RoutingError::NonFiniteWeight { rank: 0 })
    );
    let decision = ok(RoutingDecision::from_scored(&guarded, &vanishing, None));
    let zero = Some(0.0_f32.to_bits());
    assert!(selections(&decision).iter().all(|e| weight_bits(e) == zero));
    ok(decision.validate_scored(guarded.candidates(), &guarded));
    // Ordinary scores do not notice it.
    let logits = [0.5, -1.0, 2.0];
    assert_eq!(
        ok(RoutingDecision::from_scored(&plain, &logits, None)),
        ok(RoutingDecision::from_scored(&guarded, &logits, None))
    );
    for value in [0.0, -1.0, f32::NAN, f32::INFINITY] {
        assert_eq!(SumEpsilon::new(value), Err(RoutingError::SumEpsilon));
    }
}
