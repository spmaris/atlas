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

#[test]
fn only_a_compressor_without_an_indexer_is_compressor_only() {
    assert_eq!(plan(AttentionCompression::None).compressor_only(), None);
    let compressor = ok(CompressorGeometry::new(8, 1));
    let pooled = ok(AttentionCompression::compressed(128, compressor, None));
    assert_eq!(plan(pooled).compressor_only(), Some((128, compressor)));
    let indexer = ok(IndexerGeometry::new(
        2,
        4,
        ok(CompressorGeometry::new(4, 2)),
        2,
    ));
    let indexed = ok(AttentionCompression::compressed(
        4,
        ok(CompressorGeometry::new(8, 2)),
        Some(indexer),
    ));
    assert_eq!(plan(indexed).compressor_only(), None);
}
