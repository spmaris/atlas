use std::{fs, path::PathBuf};

use atlas_checkpoint::{CheckpointIndex, CheckpointSource};
use atlas_core::{LogicalElementKind, PackedElementOrder, StoredDType};
use atlas_models::{
    ModelAdapter,
    deepseek_v4::{DeepSeekV4FlashAdapter, DeepSeekV4FlashConfig},
};

fn require_ok<T, E: std::fmt::Debug>(result: Result<T, E>) -> T {
    match result {
        Ok(value) => value,
        Err(error) => panic!("unexpected error: {error:?}"),
    }
}

#[test]
#[ignore = "requires the local 149 GiB DeepSeek-V4-Flash checkpoint"]
fn official_checkpoint_preserves_fp4_expert_and_fp8_attention_layouts() {
    let model_root =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../models/DeepSeek-V4-Flash");
    let checkpoint = require_ok(CheckpointIndex::open(CheckpointSource::Manifest(
        model_root.join("model.safetensors.index.json"),
    )));
    let config_bytes = require_ok(fs::read(model_root.join("config.json")));
    let config: DeepSeekV4FlashConfig = require_ok(serde_json::from_slice(&config_bytes));
    let plan = require_ok(DeepSeekV4FlashAdapter.build_plan(&config, &checkpoint));

    let expert = match plan
        .tensors()
        .find(|tensor| tensor.name() == "layers.0.ffn.experts.0.w1.weight")
    {
        Some(value) => value,
        None => panic!("official routed expert w1 is absent from the plan"),
    };
    assert_eq!(expert.stored_dtype(), StoredDType::I8);
    assert_eq!(expert.shape(), &[2048, 2048]);
    assert_eq!(
        expert.logical_element_kind(),
        LogicalElementKind::Float4E2M1
    );
    assert_eq!(expert.logical_shape(), &[2048, 4096]);
    assert_eq!(
        expert.quantization().map(|value| value.block_size()),
        Some([1, 32])
    );
    let packing = match expert.packed_layout() {
        Some(value) => value,
        None => panic!("official routed expert w1 has no packed layout"),
    };
    assert_eq!(packing.packed_axis(), 1);
    assert_eq!(packing.elements_per_storage_element(), 2);
    assert_eq!(packing.element_order(), PackedElementOrder::LowThenHigh);
    let expert_scale = match plan
        .tensors()
        .find(|tensor| tensor.name() == "layers.0.ffn.experts.0.w1.scale")
    {
        Some(value) => value,
        None => panic!("official routed expert w1 scale is absent from the plan"),
    };
    assert_eq!(expert_scale.stored_dtype(), StoredDType::F8E8M0);
    assert_eq!(expert_scale.shape(), &[2048, 128]);

    let attention = match plan
        .tensors()
        .find(|tensor| tensor.name() == "layers.0.attn.wkv.weight")
    {
        Some(value) => value,
        None => panic!("official attention wkv is absent from the plan"),
    };
    assert_eq!(attention.stored_dtype(), StoredDType::F8E4M3);
    assert_eq!(attention.shape(), &[512, 4096]);
    assert_eq!(attention.logical_shape(), &[512, 4096]);
    assert_eq!(attention.packed_layout(), None);
    assert_eq!(
        attention.quantization().map(|value| value.block_size()),
        Some([128, 128])
    );
    let attention_scale = match plan
        .tensors()
        .find(|tensor| tensor.name() == "layers.0.attn.wkv.scale")
    {
        Some(value) => value,
        None => panic!("official attention wkv scale is absent from the plan"),
    };
    assert_eq!(attention_scale.stored_dtype(), StoredDType::F8E8M0);
    assert_eq!(attention_scale.shape(), &[4, 32]);
}

fn official_plan() -> atlas_core::ModelPlan {
    let model_root =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../models/DeepSeek-V4-Flash");
    let checkpoint = require_ok(CheckpointIndex::open(CheckpointSource::Manifest(
        model_root.join("model.safetensors.index.json"),
    )));
    let config_bytes = require_ok(fs::read(model_root.join("config.json")));
    let config: DeepSeekV4FlashConfig = require_ok(serde_json::from_slice(&config_bytes));
    require_ok(DeepSeekV4FlashAdapter.build_plan(&config, &checkpoint))
}

#[test]
#[ignore = "requires the local 149 GiB DeepSeek-V4-Flash checkpoint"]
fn official_checkpoint_plan_has_the_position_zero_operation_shape() {
    use atlas_core::{
        AttentionCompression, AttentionPlan, HyperConnectionSite, OperationKind, RoutingPlan,
        RoutingScore, RoutingWeightNormalization, WeightGroupKind,
    };
    let plan = official_plan();
    let operations = plan.operations();
    assert_eq!(operations.len(), 1 + 43 * 7 + 3);
    assert_eq!(plan.residual_streams().get(), 4);
    assert_eq!(operations[0].kind(), &OperationKind::Embedding);
    assert_eq!(
        operations[operations.len() - 3].kind(),
        &OperationKind::StreamCollapse
    );
    assert_eq!(
        operations[operations.len() - 2].kind(),
        &OperationKind::FinalNormalization
    );
    assert_eq!(
        operations[operations.len() - 1].kind(),
        &OperationKind::LanguageModelHead
    );
    require_ok(plan.validate_stream_topology());
    assert!(
        plan.weight_groups()
            .all(|group| !matches!(group.kind(), WeightGroupKind::FeedForwardAuxiliary { .. }))
    );

    for layer in 0..43_u32 {
        let base = 1 + layer as usize * 7;
        let kinds: Vec<&OperationKind> = operations[base..base + 7]
            .iter()
            .map(|operation| operation.kind())
            .collect();
        assert_eq!(
            kinds,
            vec![
                &OperationKind::StreamMix {
                    layer,
                    site: HyperConnectionSite::Attention
                },
                &OperationKind::Attention { layer },
                &OperationKind::StreamCombine {
                    layer,
                    site: HyperConnectionSite::Attention
                },
                &OperationKind::StreamMix {
                    layer,
                    site: HyperConnectionSite::FeedForward
                },
                &OperationKind::Routing { layer },
                &OperationKind::SparseExperts { layer },
                &OperationKind::StreamCombine {
                    layer,
                    site: HyperConnectionSite::FeedForward
                },
            ],
            "layer {layer}"
        );
        let expected_ratio = match layer {
            0 | 1 => 0,
            42 => 4,
            even if even % 2 == 0 => 4,
            _ => 128,
        };
        let attention = match operations[base + 1].attention() {
            Some(AttentionPlan::LatentSink(plan)) => plan,
            other => panic!("layer {layer} attention is {other:?}"),
        };
        assert_eq!(attention.hidden_size(), 4096);
        assert_eq!(attention.heads(), 64);
        assert_eq!(attention.head_dimension(), 512);
        assert_eq!(attention.rotary_dimensions(), 64);
        assert_eq!(attention.query_rank(), 1024);
        assert_eq!(attention.output_groups(), 8);
        assert_eq!(attention.output_rank(), 1024);
        assert_eq!(attention.window(), 128);
        assert_eq!(attention.epsilon(), 1e-6);
        match (expected_ratio, attention.compression()) {
            (0, AttentionCompression::None) => {
                assert_eq!(attention.rope().base(), 10000.0);
                assert!(attention.rope().yarn().is_none(), "layer {layer}");
            }
            (
                ratio,
                AttentionCompression::Compressed {
                    ratio: actual,
                    indexer,
                    ..
                },
            ) => {
                assert_eq!(actual, ratio, "layer {layer}");
                assert_eq!(indexer.is_some(), ratio == 4, "layer {layer}");
                assert_eq!(attention.rope().base(), 160000.0);
                let yarn = match attention.rope().yarn() {
                    Some(value) => value,
                    None => panic!("layer {layer} compressed rope has no YaRN"),
                };
                assert_eq!(yarn.factor(), 16.0);
                assert_eq!(yarn.original_sequence_length(), 65536);
                assert_eq!(yarn.beta_fast(), 32.0);
                assert_eq!(yarn.beta_slow(), 1.0);
            }
            (ratio, other) => panic!("layer {layer}: ratio {ratio} but compression {other:?}"),
        }

        match (layer < 3, operations[base + 4].routing()) {
            (true, Some(RoutingPlan::Hashed(hashed))) => {
                assert_eq!(hashed.vocabulary(), 129280);
                assert_eq!(hashed.top_k(), 6);
                assert_eq!(hashed.candidates().len(), 256);
                assert_eq!(hashed.score(), RoutingScore::SqrtSoftplus);
                assert_eq!(hashed.normalization(), RoutingWeightNormalization::Sum);
                assert_eq!(hashed.scale(), 1.5);
            }
            (false, Some(RoutingPlan::Scored(scored))) => {
                assert!(scored.selection_bias());
                assert_eq!(scored.top_k(), 6);
                assert_eq!(scored.candidates().len(), 256);
                assert_eq!(scored.score(), RoutingScore::SqrtSoftplus);
                assert_eq!(scored.normalization(), RoutingWeightNormalization::Sum);
                assert_eq!(scored.scale(), 1.5);
            }
            (hash, other) => panic!("layer {layer} (hash layer: {hash}) routing is {other:?}"),
        }

        let sparse = &operations[base + 5];
        let routed = match sparse.routed_weight_groups() {
            Some(value) => value,
            None => panic!("layer {layer} has no routed candidates"),
        };
        let experts: Vec<u32> = routed
            .candidates()
            .map(|id| match plan.weight_group(id).map(|g| g.kind()) {
                Some(WeightGroupKind::Expert { expert, .. }) => *expert,
                other => panic!("candidate is {other:?}"),
            })
            .collect();
        assert_eq!(experts, (0..256).collect::<Vec<u32>>(), "layer {layer}");
        let expert_plan = match sparse.expert_execution() {
            Some(value) => value,
            None => panic!("layer {layer} has no expert plan"),
        };
        assert_eq!(expert_plan.clamp_limit(), 10.0);
        assert!(expert_plan.shared_group().is_some());
    }
}
