use std::collections::BTreeSet;

use atlas_core::{
    AttentionCompression, AttentionPlan, CandidateRole, CompressedSource, CompressorPooling,
    Fp8BlockEdge, HyperConnectionSite, KvQuantizationSpan, LatentSinkAttentionPlan, ModelPlan,
    OperationKind, OutputRounding, PreMixTiming, QuantizedInputPolicy, SelectionSource,
    StoredDType, TensorId, TokenId,
};
use atlas_model_api::{ModelAdapter, ModelError};
use atlas_model_deepseek_v41::{DeepSeekV41Adapter, is_excluded_tensor};
use atlas_testkit::{
    deepseek_v41_fixture::{Layout, TensorEntry},
    ok,
};

fn stored(dtype: StoredDType) -> &'static str {
    match dtype {
        StoredDType::F32 => "F32",
        StoredDType::Bf16 => "BF16",
        StoredDType::I8 => "I8",
        StoredDType::F8E4M3 => "F8_E4M3",
        StoredDType::F8E8M0 => "F8_E8M0",
        other => panic!("unexpected dtype {other:?}"),
    }
}

fn attention(plan: &ModelPlan, layer: u32) -> LatentSinkAttentionPlan {
    let operation = plan
        .operations()
        .iter()
        .find(|operation| operation.kind() == &OperationKind::Attention { layer });
    match operation.and_then(|operation| operation.attention()) {
        Some(AttentionPlan::LatentSink(latent)) => latent,
        other => panic!("layer {layer} has attention {other:?}"),
    }
}

fn plan_error(layout: &Layout) -> ModelError {
    match layout.plan() {
        Ok(_) => panic!("the plan was accepted"),
        Err(error) => error,
    }
}

#[test]
fn every_official_tensor_is_claimed_or_excluded_exactly_once() {
    let layout = Layout::official();
    assert_eq!(layout.tensors.len(), 96_085);
    let plan = ok(layout.plan());

    let mut claimed = 0;
    for (name, tensor) in &layout.tensors {
        match (
            plan.tensor(TensorId::from_name(name)),
            is_excluded_tensor(name),
        ) {
            (Some(spec), false) => {
                assert_eq!(spec.name(), name);
                assert_eq!(spec.shape(), tensor.shape, "{name}");
                assert_eq!(stored(spec.stored_dtype()), tensor.dtype, "{name}");
                claimed += 1;
            }
            (None, true) => {}
            (found, excluded) => panic!("{name}: claimed {found:?}, excluded {excluded}"),
        }
    }
    assert_eq!(claimed, 93_378);
    assert_eq!(plan.tensors().len(), claimed);

    // Everything claimed is one member of one group, except the Engram tables.
    let mut grouped = BTreeSet::new();
    for tensor in plan.weight_groups().flat_map(|group| group.tensors()) {
        assert!(grouped.insert(tensor), "{tensor:?} is in two groups");
    }
    let loose: Vec<&str> = plan
        .tensors()
        .filter(|tensor| !grouped.contains(&tensor.id()))
        .map(|tensor| tensor.name())
        .collect();
    assert_eq!(loose.len(), 4);
    assert!(loose.iter().all(|name| name.contains(".engram.embed.")));

    let counts: Vec<(&str, usize)> = plan
        .exclusions()
        .iter()
        .map(|exclusion| (exclusion.namespace_prefix(), exclusion.tensor_count()))
        .collect();
    let (bias, rest): (Vec<_>, Vec<_>) = counts
        .into_iter()
        .partition(|(namespace, _)| namespace.ends_with("ffn.gate.bias_vl"));
    assert_eq!(bias.len(), 40);
    assert!(bias.iter().all(|(_, count)| *count == 1));
    assert_eq!(
        rest,
        [
            ("aligner.", 4),
            ("image_", 3),
            ("mtp.", 2_401),
            ("vision.", 259)
        ]
    );
    assert_eq!(plan.excluded_tokens(), [TokenId::new(129_264)]);
}

#[test]
fn layer_roles_follow_the_configured_sources() {
    let plan = ok(Layout::reduced().plan());
    for layer in 0..40_u32 {
        let latent = attention(&plan, layer);
        assert_eq!(latent.block_edge(), Fp8BlockEdge::Edge32);
        assert!(!latent.normalizes_query_heads());
        let AttentionCompression::Shared {
            ratio,
            compressed,
            selection,
        } = latent.compression()
        else {
            assert!(layer < 2 && latent.is_window_only(), "layer {layer}");
            assert_eq!(latent.rope().base(), 10_000.0);
            assert_eq!(latent.rope().yarn(), None);
            continue;
        };
        assert_eq!(latent.rope().base(), 160_000.0);
        assert!(latent.rope().yarn().is_some());
        let (rows, choice, expected_ratio) = match layer {
            2..=7 => (2, 2, 2),
            8..=13 => (8, 8, 2),
            14..=19 => (14, 14, 2),
            _ => (20, layer / 4 * 4, 1),
        };
        assert_eq!(ratio, expected_ratio);
        match compressed {
            CompressedSource::Own(compressor) => {
                assert_eq!(layer, rows);
                let pooling = if ratio == 1 {
                    CompressorPooling::Single
                } else {
                    CompressorPooling::Gate
                };
                assert_eq!(compressor.pooling(), pooling);
            }
            CompressedSource::Layer(source) => assert_eq!(source, rows),
        }
        match selection {
            SelectionSource::Own {
                indexer,
                candidates,
            } => {
                assert_eq!(layer, choice);
                assert_eq!(
                    (indexer.heads(), indexer.head_dim(), indexer.top_k()),
                    (32, 128, 512)
                );
                let expected = match layer {
                    20 => CandidateRole::Produce {
                        blocks: 2048,
                        block: 8,
                    },
                    24.. => CandidateRole::Restrict { from: 20 },
                    _ => CandidateRole::None,
                };
                assert_eq!(candidates, expected, "layer {layer}");
            }
            SelectionSource::Layer(source) => assert_eq!(source, choice),
        }
    }
}

#[test]
fn operations_run_in_the_reference_order() {
    let plan = ok(Layout::reduced().plan());
    let mut expected = vec![OperationKind::Embedding];
    for layer in 0..40 {
        if layer == 1 || layer == 14 {
            expected.push(OperationKind::NgramEmbedding { layer });
        }
        let (attention, ffn) = (
            HyperConnectionSite::Attention,
            HyperConnectionSite::FeedForward,
        );
        expected.extend([
            OperationKind::StreamMix {
                layer,
                site: attention,
            },
            OperationKind::Attention { layer },
            OperationKind::StreamCombine {
                layer,
                site: attention,
            },
            OperationKind::StreamMix { layer, site: ffn },
            OperationKind::Routing { layer },
            OperationKind::SparseExperts { layer },
            OperationKind::StreamCombine { layer, site: ffn },
        ]);
    }
    expected.extend([
        OperationKind::StreamCollapse,
        OperationKind::FinalNormalization,
        OperationKind::LanguageModelHead,
    ]);
    let kinds: Vec<OperationKind> = plan
        .operations()
        .iter()
        .map(|operation| operation.kind().clone())
        .collect();
    assert_eq!(kinds, expected);

    ok(plan.validate_stream_topology());
    assert_eq!(plan.residual_streams().get(), 4);
    for operation in plan.operations() {
        if let Some(streams) = operation.hyper_connection() {
            assert_eq!(streams.pre_mix_timing(), PreMixTiming::PreviousSublayer);
            assert_eq!(streams.sinkhorn_iterations(), 20);
            assert_eq!((streams.norm_eps(), streams.hc_eps()), (1e-20, 1e-6));
        }
    }
    let collapse = &plan.operations()[plan.operations().len() - 3];
    assert!(collapse.carried_stream_collapse().is_some());
    assert_eq!(collapse.required_weight_groups().len(), 0);
}

#[test]
fn engram_layers_hold_the_published_bucket_ranges() {
    let plan = ok(Layout::reduced().plan());
    let engrams: Vec<_> = plan
        .operations()
        .iter()
        .filter_map(|operation| operation.engram())
        .collect();
    let [first, second] = engrams[..] else {
        panic!("expected two Engram layers, found {}", engrams.len());
    };
    // `compute_hash_multipliers` of the official engram.py for layers 1 and 14.
    assert_eq!(
        first.multipliers(),
        [
            76_632_096_046_245,
            4_839_876_093_313,
            35_959_672_319_349,
            73_987_337_458_391
        ]
    );
    assert_eq!(
        second.multipliers(),
        [
            67_716_810_739_261,
            51_510_806_800_915,
            30_921_347_202_721,
            82_619_226_485_591
        ]
    );
    for engram in [first, second] {
        assert_eq!(engram.buckets().len(), 24);
        assert_eq!(engram.embed_dim(), 6144);
        assert_eq!((engram.ngram_size(), engram.heads()), (4, 8));
        assert_eq!((engram.token_classes(), engram.pad_token()), (99_092, 2));
    }
    // First and last primes of each table in the reference's own layout.
    assert_eq!(first.buckets()[..3], [16_000_057, 16_000_079, 16_000_081]);
    assert_eq!(first.buckets()[23], 16_000_463);
    assert_eq!(second.buckets()[0], 16_000_477);
    assert_eq!(second.buckets()[23], 16_000_889);
    assert_eq!(first.table_rows(), 384_006_168);
    assert_eq!(second.table_rows(), 384_016_682);
}

#[test]
fn numerics_are_plain_until_the_caller_chooses_the_reference_policy() {
    let layout = Layout::reduced();
    let plan = ok(layout.plan());
    assert_eq!(plan.quantized_input_policy(), QuantizedInputPolicy::NoneF32);
    let policy = ok(layout.parsed_config().quantized_input_policy());
    assert_eq!(policy.activation_block(), 32);
    assert_eq!(policy.kv_non_rope_block(), 32);
    assert_eq!(policy.kv_span(), KvQuantizationSpan::WholeRow);
    assert!(policy.quantizes_output_down_input());
    assert_eq!(policy.output_rounding(), OutputRounding::Bf16);
}

#[test]
fn shards_of_excluded_tensors_may_be_absent_and_others_may_not() {
    let layout = Layout::reduced();
    let droppable = layout.excluded_shards();
    assert_eq!(droppable, [1, 44, 45, 46]);
    let complete = ok(layout.plan());

    let checkpoint = layout.write(&droppable);
    let index = ok(checkpoint.index());
    assert_eq!(index.shards().len(), 44);
    assert_eq!(index.absent_tensors().len(), 2_401 + 7);
    let plan = ok(DeepSeekV41Adapter.build_plan(&layout.parsed_config(), &index));
    assert_eq!(plan.exclusions(), complete.exclusions());
    assert!(plan.tensors().eq(complete.tensors()));

    // Shard 2 also holds the embedding, shard 5 a text layer.
    for shard in [2, 5] {
        assert!(layout.write(&[shard]).index().is_err(), "shard {shard}");
    }
}

#[test]
fn checkpoints_that_do_not_match_the_config_are_refused() {
    let entry = |shape: &[u64]| TensorEntry {
        dtype: "BF16",
        shape: shape.to_vec(),
        shard: 2,
    };

    for name in [
        "layers.3.attn.compressor.wkv.weight",
        "layers.20.attn.compressor.wgate.weight",
        "layers.40.ffn.gate.bias_vl",
        "hc_head_fn",
    ] {
        let mut layout = Layout::reduced();
        layout.tensors.insert(name.to_owned(), entry(&[8]));
        assert!(
            matches!(plan_error(&layout), ModelError::UnexpectedTensor { name: found } if found == name)
        );
    }

    let mut layout = Layout::reduced();
    let removed = "layers.24.attn.indexer.wq_b.scale";
    assert!(layout.tensors.remove(removed).is_some());
    assert!(matches!(plan_error(&layout), ModelError::MissingTensor { name } if name == removed));

    let mut layout = Layout::reduced();
    layout
        .tensors
        .insert("norm.weight".to_owned(), entry(&[4096]));
    assert!(matches!(
        plan_error(&layout),
        ModelError::UnexpectedTensorShape { .. }
    ));

    let mut layout = Layout::reduced();
    layout.tensors.retain(|name, _| !name.starts_with("mtp.1."));
    assert!(matches!(
        plan_error(&layout),
        ModelError::MtpLayerSetMismatch {
            configured_layers: 3,
            discovered_layers
        } if discovered_layers == [0, 2]
    ));

    let mut layout = Layout::reduced();
    layout.tensors.insert("mtp.norm".to_owned(), entry(&[8]));
    assert!(matches!(
        plan_error(&layout),
        ModelError::InvalidMtpTensorName { .. }
    ));

    // Without any drafter tensor there is nothing to exclude.
    let mut layout = Layout::reduced();
    layout.tensors.retain(|name, _| !name.starts_with("mtp."));
    let plan = ok(layout.plan());
    assert!(
        plan.exclusions()
            .iter()
            .all(|exclusion| exclusion.namespace_prefix() != "mtp.")
    );
}
