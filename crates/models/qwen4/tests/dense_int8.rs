#![recursion_limit = "512"]

mod common;

use std::collections::BTreeSet;

use atlas_core::{StoredDType, TensorRole};
use atlas_model_api::{ModelAdapter, ModelError};
use atlas_model_qwen4::{
    Qwen4Adapter, Qwen4DenseInt8, Qwen4ExpertFormat, tensor_inventory, tensor_inventory_for,
    tensor_inventory_with_int8, weight_groups, weight_groups_for, weight_summary,
    weight_summary_with_int8,
};
use atlas_testkit::ok as require_ok;

use common::{checkpoint, tiny_config};

const DENSE_FRAGMENTS: [&str; 14] = [
    "in_proj_qkv",
    "in_proj_z",
    "linear_attn.out_proj",
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "index_qk_proj",
    "input_mix_weight",
    "mlp.gate",
    "shared_expert.",
    "key_proj",
    "value_proj",
    "lm_head",
];

fn all_dense() -> Qwen4DenseInt8 {
    Qwen4DenseInt8::from_bases(
        require_ok(tensor_inventory(&tiny_config()))
            .iter()
            .filter_map(|entry| entry.name().strip_suffix(".weight"))
            .filter(|base| DENSE_FRAGMENTS.iter().any(|part| base.contains(part)))
            .map(str::to_owned),
    )
}

fn tensors_of(int8: &Qwen4DenseInt8) -> Vec<(String, &'static str, Vec<u64>)> {
    require_ok(tensor_inventory_with_int8(
        &tiny_config(),
        Qwen4ExpertFormat::Bf16,
        int8,
    ))
    .iter()
    .map(|entry| {
        let dtype = match entry.dtype() {
            StoredDType::I64 => "I64",
            StoredDType::I8 => "I8",
            StoredDType::F32 => "F32",
            _ => "BF16",
        };
        (entry.name().to_owned(), dtype, entry.shape().to_vec())
    })
    .collect()
}

#[test]
fn an_empty_selection_declares_exactly_the_bf16_model() {
    let config = tiny_config();
    let none = Qwen4DenseInt8::none();
    assert_eq!(
        require_ok(tensor_inventory_with_int8(
            &config,
            Qwen4ExpertFormat::Bf16,
            &none
        )),
        require_ok(tensor_inventory_for(&config, Qwen4ExpertFormat::Bf16)),
    );
    assert_eq!(
        format!("{:?}", require_ok(weight_groups(&config))),
        format!(
            "{:?}",
            require_ok(weight_groups_for(&config, Qwen4ExpertFormat::Bf16))
        ),
    );
    let (_directory, index) = checkpoint(&tensors_of(&none));
    assert!(require_ok(Qwen4DenseInt8::detect(&config, &index)).is_empty());
}

#[test]
fn detection_selects_the_eligible_matrices_stored_as_qweight() {
    let selection = all_dense();
    // 3 linear mixers * 3, 1 indexed layer * 5, 8 hyper connections * 2 plus
    // the mixer's 2, 4 routers, 4 * 3 shared, 2 n-gram, lm_head.
    assert_eq!(selection.len(), 9 + 5 + 18 + 4 + 12 + 2 + 1);
    let (_directory, index) = checkpoint(&tensors_of(&selection));
    let detected = require_ok(Qwen4DenseInt8::detect(&tiny_config(), &index));
    assert_eq!(detected, selection);
}

#[test]
fn a_plan_with_int8_matrices_declares_codes_and_row_scales_in_the_same_group() {
    let config = tiny_config();
    let selection = all_dense();
    let (_directory, index) = checkpoint(&tensors_of(&selection));
    let plan = require_ok(Qwen4Adapter.build_plan(&config, &index));
    let bf16: Vec<_> = require_ok(tensor_inventory(&config));
    for base in selection.bases() {
        let original = bf16
            .iter()
            .find(|entry| entry.name() == format!("{base}.weight"))
            .map(|entry| (entry.shape().to_vec(), entry.role()));
        let (shape, role) = require_ok(original.ok_or("no bf16 tensor"));
        let find = |name: String| plan.tensors().find(|tensor| tensor.name() == name);
        assert!(find(format!("{base}.weight")).is_none());
        let weight = require_ok(find(format!("{base}.qweight")).ok_or("no qweight"));
        let scale = require_ok(find(format!("{base}.scales")).ok_or("no scales"));
        assert_eq!(weight.stored_dtype(), StoredDType::I8);
        assert_eq!(weight.shape(), shape);
        assert_eq!(scale.stored_dtype(), StoredDType::F32);
        assert_eq!(scale.shape(), [shape[0]]);
        let quantization = require_ok(weight.quantization().ok_or("no quantization"));
        assert_eq!(quantization.block_size(), [1, shape[1] as u32]);
        assert_eq!(quantization.scale(), Some(scale.id()));
        let group = require_ok(
            plan.weight_groups()
                .find(|group| group.members().any(|member| member.tensor() == weight.id()))
                .ok_or("weight is in no group"),
        );
        let weight_member = require_ok(
            group
                .members()
                .find(|member| member.tensor() == weight.id())
                .ok_or("no member"),
        );
        assert_eq!(weight_member.role(), role);
        assert!(
            group.members().any(
                |member| member.tensor() == scale.id() && member.role() == TensorRole::RowScale
            )
        );
    }
}

#[test]
fn a_partial_selection_leaves_the_other_matrices_bf16() {
    let config = tiny_config();
    let head = "lm_head".to_owned();
    let selection = Qwen4DenseInt8::from_bases([head.clone()]);
    let (_directory, index) = checkpoint(&tensors_of(&selection));
    let plan = require_ok(Qwen4Adapter.build_plan(&config, &index));
    let names: BTreeSet<_> = plan
        .tensors()
        .map(|tensor| tensor.name().to_owned())
        .collect();
    assert!(names.contains("lm_head.qweight") && names.contains("lm_head.scales"));
    assert!(!names.contains("lm_head.weight"));
    assert_eq!(names.len(), require_ok(tensor_inventory(&config)).len() + 1);
}

#[test]
fn a_missing_or_mis_shaped_scale_fails_the_plan() {
    let config = tiny_config();
    let selection = Qwen4DenseInt8::from_bases(["lm_head".to_owned()]);
    let mut tensors = tensors_of(&selection);
    tensors.retain(|(name, _, _)| name != "lm_head.scales");
    let (_directory, index) = checkpoint(&tensors);
    assert!(matches!(
        Qwen4Adapter.build_plan(&config, &index),
        Err(ModelError::MissingTensor { .. })
    ));
    let mut tensors = tensors_of(&selection);
    for (name, _, shape) in &mut tensors {
        if name == "lm_head.scales" {
            *shape = vec![shape[0] + 1];
        }
    }
    let (_directory, index) = checkpoint(&tensors);
    assert!(matches!(
        Qwen4Adapter.build_plan(&config, &index),
        Err(ModelError::UnexpectedTensorShape { .. })
    ));
}

#[test]
fn a_stray_bf16_weight_next_to_its_qweight_is_refused() {
    let config = tiny_config();
    let selection = Qwen4DenseInt8::from_bases(["lm_head".to_owned()]);
    let mut tensors = tensors_of(&selection);
    tensors.push(("lm_head.weight".to_owned(), "BF16", vec![16, 8]));
    let (_directory, index) = checkpoint(&tensors);
    assert!(matches!(
        Qwen4Adapter.build_plan(&config, &index),
        Err(ModelError::UnexpectedTensor { .. })
    ));
}

#[test]
fn the_summary_counts_codes_at_one_byte_and_scales_at_four() {
    let config = tiny_config();
    let plain = require_ok(weight_summary(&config));
    let selection = Qwen4DenseInt8::from_bases(["lm_head".to_owned()]);
    let int8 = require_ok(weight_summary_with_int8(
        &config,
        Qwen4ExpertFormat::Bf16,
        &selection,
    ));
    // vocabulary 16 by hidden 8: 256 bytes of BF16 become 128 of codes + 64 of scales.
    assert_eq!(
        plain.always_resident_bytes - int8.always_resident_bytes,
        256 - 128 - 64
    );
    assert_eq!(plain.expert_total_bytes, int8.expert_total_bytes);
}
