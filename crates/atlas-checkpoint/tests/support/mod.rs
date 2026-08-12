use std::{fs, path::Path};

pub struct TwoShardFixture {
    pub manifest: std::path::PathBuf,
    _directory: tempfile::TempDir,
}

pub fn require_ok<T, E: std::fmt::Debug>(result: Result<T, E>) -> T {
    match result {
        Ok(value) => value,
        Err(error) => panic!("unexpected error: {error:?}"),
    }
}

pub fn write_safetensors(path: &Path, tensors: &[(&str, &str, &[u64], &[u8])]) {
    let mut offset = 0_u64;
    let mut entries = serde_json::Map::new();
    let mut payload = Vec::new();
    for (name, dtype, shape, bytes) in tensors {
        let end = offset + bytes.len() as u64;
        entries.insert(
            (*name).to_owned(),
            serde_json::json!({"dtype": dtype, "shape": shape, "data_offsets": [offset, end]}),
        );
        offset = end;
        payload.extend_from_slice(bytes);
    }
    let header = require_ok(serde_json::to_vec(&entries));
    let mut file = (header.len() as u64).to_le_bytes().to_vec();
    file.extend_from_slice(&header);
    file.extend_from_slice(&payload);
    require_ok(fs::write(path, file));
}

pub fn two_shard_checkpoint() -> TwoShardFixture {
    let directory = require_ok(tempfile::tempdir());
    write_safetensors(
        &directory.path().join("model-00001-of-00002.safetensors"),
        &[(
            "model.layers.0.experts.0.down.weight",
            "F16",
            &[2_u64],
            &[0, 0, 0, 0],
        )],
    );
    write_safetensors(
        &directory.path().join("model-00002-of-00002.safetensors"),
        &[("model.embed_tokens.weight", "F32", &[1_u64], &[0, 0, 0, 0])],
    );
    let manifest = directory.path().join("model.safetensors.index.json");
    require_ok(fs::write(
        &manifest,
        r#"{"weight_map":{"model.embed_tokens.weight":"model-00002-of-00002.safetensors","model.layers.0.experts.0.down.weight":"model-00001-of-00002.safetensors"}}"#,
    ));
    TwoShardFixture {
        manifest,
        _directory: directory,
    }
}
