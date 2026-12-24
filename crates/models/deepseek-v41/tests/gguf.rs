//! Tensor names of a V4.1 GGUF file.

use std::collections::BTreeSet;

use atlas_checkpoint::{CheckpointIndex, Gguf};
use atlas_core::StoredDType;
use atlas_model_deepseek_v41::map_gguf_tensors;
use atlas_testkit::{
    gguf_writer::{F32, GgufWriter, MXFP4, Q8_0},
    ok,
};

#[test]
fn names_map_to_the_published_checkpoint_and_engram_tables_are_left_over() {
    let q8 = |name: &str, writer: GgufWriter| writer.tensor(name, Q8_0, &[2, 32], vec![1; 68]);
    let mut writer = q8("token_embd.weight", GgufWriter::default());
    for name in [
        "blk.1.indexer.attn_k.weight",
        "blk.1.engram_kv.weight",
        "blk.1.ffn_up_shexp.weight",
        "blk.2.attn_q_a.weight",
        "per_layer_token_embd.weight",
    ] {
        writer = q8(name, writer);
    }
    let file = writer
        .tensor("blk.1.engram_gate.weight", F32, &[4, 1], vec![0; 16])
        .tensor(
            "blk.1.ffn_down_exps.weight",
            MXFP4,
            &[2, 1, 32],
            vec![2; 34],
        )
        .build();
    let directory = ok(tempfile::tempdir());
    let path = directory.path().join("m.gguf");
    ok(std::fs::write(&path, file));

    let gguf = ok(Gguf::open(&path));
    let map = ok(map_gguf_tensors(&gguf, 2, 2));
    let unused: BTreeSet<&str> = map.unused.iter().map(String::as_str).collect();
    assert_eq!(
        unused,
        BTreeSet::from([
            "blk.1.engram_gate.weight",
            "blk.2.attn_q_a.weight",
            "per_layer_token_embd.weight",
        ])
    );
    let index = ok(CheckpointIndex::from_gguf(gguf, &map.views));
    let found: Vec<(&str, StoredDType)> = index
        .tensors()
        .map(|tensor| (tensor.name(), tensor.dtype()))
        .collect();
    assert_eq!(
        found,
        [
            ("embed.weight", StoredDType::Q8Block32),
            ("layers.1.attn.indexer.wk.weight", StoredDType::Q8Block32),
            ("layers.1.engram.wkv.weight", StoredDType::Q8Block32),
            ("layers.1.ffn.experts.0.w2.scale", StoredDType::F8E8M0),
            ("layers.1.ffn.experts.0.w2.weight", StoredDType::I8),
            ("layers.1.ffn.experts.1.w2.scale", StoredDType::F8E8M0),
            ("layers.1.ffn.experts.1.w2.weight", StoredDType::I8),
            (
                "layers.1.ffn.shared_experts.w3.weight",
                StoredDType::Q8Block32
            ),
        ]
    );
}
