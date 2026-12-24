use atlas_core::*;

fn weight_spec(shape: Vec<u64>, dtype: StoredDType, block: [u32; 2]) -> TensorSpec {
    TensorSpec::new(
        TensorId::new(1),
        "layer.wq_a.weight",
        shape,
        dtype,
        Some(QuantizationMetadata::new_block(
            block,
            Some(TensorId::new(2)),
        )),
    )
}

fn scale_spec(shape: Vec<u64>, dtype: StoredDType) -> TensorSpec {
    TensorSpec::new(TensorId::new(2), "layer.wq_a.scale", shape, dtype, None)
}

#[test]
fn valid_pair_exposes_geometry_and_scale_shape() {
    let pair = BlockScaledFp8Pair::new(
        &weight_spec(vec![130, 200], StoredDType::F8E4M3, [128, 128]),
        &scale_spec(vec![2, 2], StoredDType::F8E8M0),
    )
    .unwrap();
    assert_eq!(pair.weight(), TensorId::new(1));
    assert_eq!(pair.scale(), TensorId::new(2));
    assert_eq!(pair.out_features(), 130);
    assert_eq!(pair.in_features(), 200);
    assert_eq!(pair.scale_shape(), [2, 2]);
}

#[test]
fn exact_multiples_and_single_block_pairs_are_valid() {
    let pair = BlockScaledFp8Pair::new(
        &weight_spec(vec![1024, 4096], StoredDType::F8E4M3, [128, 128]),
        &scale_spec(vec![8, 32], StoredDType::F8E8M0),
    )
    .unwrap();
    assert_eq!(pair.scale_shape(), [8, 32]);
    let tiny = BlockScaledFp8Pair::new(
        &weight_spec(vec![1, 1], StoredDType::F8E4M3, [128, 128]),
        &scale_spec(vec![1, 1], StoredDType::F8E8M0),
    )
    .unwrap();
    assert_eq!(tiny.scale_shape(), [1, 1]);
}

#[test]
fn weight_dtype_must_be_e4m3() {
    for dtype in [
        StoredDType::F32,
        StoredDType::Bf16,
        StoredDType::F8E5M2,
        StoredDType::F8E8M0,
        StoredDType::I8,
    ] {
        assert_eq!(
            BlockScaledFp8Pair::new(
                &weight_spec(vec![4, 4], dtype, [128, 128]),
                &scale_spec(vec![1, 1], StoredDType::F8E8M0),
            ),
            Err(BlockScaledFp8Error::WeightDType { dtype })
        );
    }
}

#[test]
fn scale_dtype_must_be_e8m0() {
    for dtype in [StoredDType::F32, StoredDType::F8E4M3, StoredDType::U8] {
        assert_eq!(
            BlockScaledFp8Pair::new(
                &weight_spec(vec![4, 4], StoredDType::F8E4M3, [128, 128]),
                &scale_spec(vec![1, 1], dtype),
            ),
            Err(BlockScaledFp8Error::ScaleDType { dtype })
        );
    }
}

#[test]
fn weight_must_be_rank_two_nonzero_and_unpacked() {
    for shape in [vec![4], vec![2, 2, 2], vec![0, 4], vec![4, 0]] {
        assert_eq!(
            BlockScaledFp8Pair::new(
                &weight_spec(shape, StoredDType::F8E4M3, [128, 128]),
                &scale_spec(vec![1, 1], StoredDType::F8E8M0),
            ),
            Err(BlockScaledFp8Error::WeightShape)
        );
    }
    let packed = TensorSpec::new_packed(
        TensorId::new(1),
        "w",
        vec![4, 2],
        StoredDType::F8E4M3,
        Some(QuantizationMetadata::new_block(
            [128, 128],
            Some(TensorId::new(2)),
        )),
        PackedTensorLayout::new(
            LogicalElementKind::Float4E2M1,
            vec![4, 4],
            1,
            2,
            PackedElementOrder::LowThenHigh,
        ),
    );
    assert_eq!(
        BlockScaledFp8Pair::new(&packed, &scale_spec(vec![1, 1], StoredDType::F8E8M0)),
        Err(BlockScaledFp8Error::PackedWeight)
    );
}

#[test]
fn quantization_metadata_must_link_this_scale_with_128_blocks() {
    let scale = scale_spec(vec![1, 1], StoredDType::F8E8M0);
    let no_quantization =
        TensorSpec::new(TensorId::new(1), "w", vec![4, 4], StoredDType::F8E4M3, None);
    assert_eq!(
        BlockScaledFp8Pair::new(&no_quantization, &scale),
        Err(BlockScaledFp8Error::MissingQuantization)
    );
    let unlinked = TensorSpec::new(
        TensorId::new(1),
        "w",
        vec![4, 4],
        StoredDType::F8E4M3,
        Some(QuantizationMetadata::new_block([128, 128], None)),
    );
    assert_eq!(
        BlockScaledFp8Pair::new(&unlinked, &scale),
        Err(BlockScaledFp8Error::ScaleLinkMismatch {
            declared: None,
            actual: TensorId::new(2)
        })
    );
    let wrong_link = TensorSpec::new(
        TensorId::new(1),
        "w",
        vec![4, 4],
        StoredDType::F8E4M3,
        Some(QuantizationMetadata::new_block(
            [128, 128],
            Some(TensorId::new(9)),
        )),
    );
    assert_eq!(
        BlockScaledFp8Pair::new(&wrong_link, &scale),
        Err(BlockScaledFp8Error::ScaleLinkMismatch {
            declared: Some(TensorId::new(9)),
            actual: TensorId::new(2)
        })
    );
    for block in [[1, 32], [64, 64], [128, 64], [0, 0]] {
        assert_eq!(
            BlockScaledFp8Pair::new(&weight_spec(vec![4, 4], StoredDType::F8E4M3, block), &scale),
            Err(BlockScaledFp8Error::UnsupportedBlock { block })
        );
    }
}

#[test]
fn scale_shape_must_be_the_ceiling_block_grid() {
    for shape in [vec![1], vec![1, 1, 1], vec![2, 1], vec![1, 2], vec![0, 0]] {
        let result = BlockScaledFp8Pair::new(
            &weight_spec(vec![128, 128], StoredDType::F8E4M3, [128, 128]),
            &scale_spec(shape.clone(), StoredDType::F8E8M0),
        );
        assert_eq!(
            result,
            Err(BlockScaledFp8Error::ScaleShape {
                expected: [1, 1],
                actual: shape
            })
        );
    }
    assert!(matches!(
        BlockScaledFp8Pair::new(
            &weight_spec(vec![129, 128], StoredDType::F8E4M3, [128, 128]),
            &scale_spec(vec![1, 1], StoredDType::F8E8M0),
        ),
        Err(BlockScaledFp8Error::ScaleShape {
            expected: [2, 1],
            ..
        })
    ));
}

#[test]
fn both_block_edges_shape_the_scale_grid() {
    for (block, edge, grid) in [
        (32, Fp8BlockEdge::Edge32, [5, 4]),
        (128, Fp8BlockEdge::Edge128, [2, 1]),
    ] {
        let pair = atlas_testkit::ok(BlockScaledFp8Pair::new(
            &weight_spec(vec![129, 128], StoredDType::F8E4M3, [block, block]),
            &scale_spec(grid.to_vec(), StoredDType::F8E8M0),
        ));
        assert_eq!(pair.block_edge(), edge);
        assert_eq!(edge.get(), block);
        assert_eq!(pair.scale_shape(), grid);
    }
}
