use atlas_core::*;
fn ok<T, E: std::fmt::Debug>(r: Result<T, E>) -> T {
    match r {
        Ok(v) => v,
        Err(e) => panic!("{e:?}"),
    }
}
fn plan(normalization: RoutingNormalization) -> DenseRoutingPlan {
    ok(DenseRoutingPlan::new(
        3,
        vec![
            WeightGroupId::new(91),
            WeightGroupId::new(12),
            WeightGroupId::new(44),
        ],
        2,
        normalization,
    ))
}
#[test]
fn stable_top_k_preserves_candidate_identity_raw_scores_and_rank() {
    let p = plan(RoutingNormalization::None);
    for scores in [[4., 4., -1.], [-0., 0., -1.]] {
        let d = ok(RoutingDecision::from_scores(&p, &scores));
        let entries: Vec<_> = d.selections().collect();
        assert_eq!(entries.len(), 2);
        assert_eq!(entries[0].group(), WeightGroupId::new(91));
        assert_eq!(entries[1].group(), WeightGroupId::new(12));
        for (i, e) in entries.iter().enumerate() {
            assert_eq!(e.rank(), i);
            assert_eq!(e.raw_score().to_bits(), scores[i].to_bits());
            assert_eq!(e.normalized_weight(), None);
        }
    }
}
#[test]
fn declared_selected_softmax_is_the_only_source_of_normalized_weights() {
    let d = ok(RoutingDecision::from_scores(
        &plan(RoutingNormalization::SelectedSoftmax),
        &[1., 3., 2.],
    ));
    let v: Vec<_> = d.selections().collect();
    assert_eq!(v[0].group(), WeightGroupId::new(12));
    assert_eq!(v[1].group(), WeightGroupId::new(44));
    assert_eq!(v[0].raw_score(), 3.);
    assert!((v[0].normalized_weight().expect("weight") - 0.7310586).abs() < 1e-6);
    assert!((v[1].normalized_weight().expect("weight") - 0.26894143).abs() < 1e-6);
}
#[test]
fn invalid_geometry_candidates_scores_and_nonfinite_values_are_typed_errors() {
    for (hidden, ids, k) in [
        (0, vec![1, 2], 1),
        (3, vec![], 1),
        (3, vec![1, 1], 1),
        (3, vec![1, 2], 0),
        (3, vec![1, 2], 3),
        (u64::MAX, vec![1, 2], 1),
    ] {
        assert!(
            DenseRoutingPlan::new(
                hidden,
                ids.into_iter().map(WeightGroupId::new).collect(),
                k,
                RoutingNormalization::None
            )
            .is_err()
        );
    }
    let p = plan(RoutingNormalization::None);
    assert!(RoutingDecision::from_scores(&p, &[1., 2.]).is_err());
    for x in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        assert!(matches!(
            RoutingDecision::from_scores(&p, &[1., x, 2.]),
            Err(RoutingError::NonFiniteScore { candidate: 1 })
        ));
    }
}
