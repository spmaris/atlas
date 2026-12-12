use crate::bench::streams_alone::{Divergence, describe, first_divergence};

#[test]
fn equal_tokens_do_not_diverge() {
    assert_eq!(first_divergence(0, &[1, 2, 3], &[1, 2, 3]), None);
    assert_eq!(first_divergence(0, &[], &[]), None);
}

#[test]
fn the_first_differing_token_is_reported() {
    let found = first_divergence(3, &[5, 6, 7, 8], &[5, 6, 9, 0]);
    assert_eq!(
        found,
        Some(Divergence {
            stream: 3,
            index: 2,
            batched: Some(7),
            alone: Some(9),
        })
    );
}

#[test]
fn a_run_that_ends_early_diverges_where_it_ends() {
    let short = first_divergence(1, &[5, 6], &[5, 6, 7]);
    assert_eq!(
        short.map(|found| (found.index, found.batched, found.alone)),
        Some((2, None, Some(7)))
    );
    let long = first_divergence(1, &[5, 6, 7], &[5]);
    assert_eq!(
        long.map(|found| (found.index, found.batched, found.alone)),
        Some((1, Some(6), None))
    );
}

#[test]
fn the_description_names_stream_index_and_both_ids() {
    let found = first_divergence(2, &[1, 4], &[1, 9]);
    assert_eq!(
        found.as_ref().map(describe).as_deref(),
        Some("stream 2: diverged from alone run at generated token 1: batched 4 alone 9")
    );
}

#[test]
fn a_run_serialises_its_alone_verdict_or_null() {
    use crate::bench::streams_run::StreamRun;
    let run = |alone_equal, first_divergence| StreamRun {
        prompt_tokens: 1,
        token_ids: vec![2],
        token_digest: "d".to_owned(),
        alone_equal,
        first_divergence,
    };
    let diverged = serde_json::to_value(run(Some(false), Some(4))).unwrap();
    assert_eq!(diverged["alone_equal"], false);
    assert_eq!(diverged["first_divergence"], 4);
    let skipped = serde_json::to_value(run(None, None)).unwrap();
    assert!(skipped["alone_equal"].is_null() && skipped["first_divergence"].is_null());
}
