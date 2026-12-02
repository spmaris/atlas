use atlas_core::*;
use atlas_testkit::ok;

fn plan(compression: AttentionCompression) -> LatentSinkAttentionPlan {
    ok(LatentSinkAttentionPlan::new(
        8,
        2,
        8,
        4,
        16,
        2,
        128,
        1e-6,
        4,
        ok(RopePlan::new(10000., None)),
        compression,
    ))
}

#[test]
fn only_the_uncompressed_layer_is_window_only() {
    assert!(plan(AttentionCompression::None).is_window_only());
    let compressed = ok(AttentionCompression::compressed(
        128,
        ok(CompressorGeometry::new(8, 1)),
        None,
    ));
    assert!(!plan(compressed).is_window_only());
}

#[test]
fn window_only_layers_still_require_sequence_state() {
    let window_only = AttentionPlan::LatentSink(plan(AttentionCompression::None));
    assert!(window_only.requires_sequence_state());
}
