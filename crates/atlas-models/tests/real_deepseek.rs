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
