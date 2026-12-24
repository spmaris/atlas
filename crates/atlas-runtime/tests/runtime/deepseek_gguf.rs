use atlas_backend_cpu::ReferenceDeviceMemory;
use atlas_checkpoint::{CheckpointSource, Gguf};
use atlas_models::{
    GgufSettingsError, ModelError,
    deepseek_v4::{DeepSeekV4FlashConfig, map_gguf_tensors},
};
use atlas_testkit::{
    deepseek_adapter_fixture::adapter_tiny, deepseek_gguf_fixture::DenseStorage, latent_fixture::ok,
};

use super::deepseek_gguf_cases as cases;

fn memory() -> ReferenceDeviceMemory {
    ReferenceDeviceMemory::with_reported_capacity(1 << 28)
}

#[test]
fn lossless_gguf_equals_safetensors() {
    cases::lossless_gguf_equals_safetensors(memory, |m, a, offset, length| {
        m.read_allocation_bytes(a, offset, length)
    });
}

#[test]
fn q8_0_gguf_equals_its_dequantized_values() {
    cases::q8_0_gguf_equals_its_dequantized_values(memory, |m, a, offset, length| {
        m.read_allocation_bytes(a, offset, length)
    });
}

#[test]
fn the_index_serves_the_same_expert_and_table_bytes_as_safetensors() {
    let t = adapter_tiny(1);
    let (index, plan) = t.as_gguf(DenseStorage::Bf16, 2).load();
    let published = ok(atlas_checkpoint::CheckpointIndex::open(
        CheckpointSource::Manifest(t.dir.path().join("model.safetensors.index.json")),
    ));
    let mut compared = 0;
    for tensor in plan.tensors() {
        let name = tensor.name();
        if name.contains(".experts.") || name.ends_with("tid2eid") {
            let [here, there] = [&index, &published].map(|index| {
                let Some(entry) = index.tensor_by_name(name) else {
                    panic!("{name} is not indexed");
                };
                let bytes = entry.shape().iter().product::<u64>()
                    * u64::from(entry.dtype().bits_per_element())
                    / 8;
                ok(index.read_tensor_payload_exact(name, bytes))
                    .bytes()
                    .to_vec()
            });
            assert_eq!(here, there, "{name}");
            compared += 1;
        }
    }
    // Three layers of eight experts of six tensors, and one hash table.
    assert_eq!(compared, 3 * 8 * 6 + 1);
}

#[test]
fn missing_settings_are_all_named_and_config_json_supplies_them() {
    let t = adapter_tiny(1);
    let gaps = [
        "deepseek4.hyper_connection.epsilon",
        "deepseek4.attention.sliding_window",
    ];
    let written = t.as_gguf_with(DenseStorage::Bf16, 1, |key| !gaps.contains(&key));
    let gguf = ok(Gguf::open(&written.path));
    match DeepSeekV4FlashConfig::from_gguf(&gguf, None) {
        Err(ModelError::GgufSettings(GgufSettingsError::Missing { keys })) => {
            assert_eq!(keys.len(), 2, "{keys:?}");
            assert!(gaps.iter().all(|gap| keys.iter().any(|key| key == gap)));
        }
        other => panic!("expected the missing keys, got {other:?}"),
    }
    let read = ok(DeepSeekV4FlashConfig::from_gguf(&gguf, Some(&t.config)));
    assert_eq!(read.supplied_by_config.len(), 2);
    let map = ok(map_gguf_tensors(&gguf, read.config.layers(), 8));
    assert!(map.unused.is_empty());
}

#[test]
fn a_config_json_that_contradicts_the_metadata_is_refused() {
    let t = adapter_tiny(1);
    let written = t.as_gguf(DenseStorage::Bf16, 1);
    let gguf = ok(Gguf::open(&written.path));
    let path = t.dir.path().join("inference").join("config.json");
    let mut inference: serde_json::Value = ok(serde_json::from_slice(&ok(std::fs::read(path))));
    inference["window_size"] = serde_json::json!(16);
    let other = ok(serde_json::from_value(
        atlas_testkit::deepseek_adapter_fixture::hf_config(&inference, 3),
    ));
    assert!(matches!(
        DeepSeekV4FlashConfig::from_gguf(&gguf, Some(&other)),
        Err(ModelError::GgufSettings(
            GgufSettingsError::Disagreement { .. }
        ))
    ));
}
