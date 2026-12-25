//! The tensor map of a V4.1 GGUF file.

use std::path::Path;

use atlas_checkpoint::{CheckpointIndex, Gguf};
use atlas_core::StoredDType;
use atlas_model_api::{GgufSettingsError, ModelError};
use atlas_model_deepseek_v41::{DeepSeekV41Config, map_gguf_tensors};
use atlas_testkit::{
    deepseek_gguf_fixture::DenseStorage,
    deepseek_v41_engine_fixture::{EngineTiny, exact_config, with_engram},
    deepseek_v41_gguf_fixture::{GgufForm, TablePlace, TableStorage, V41Gguf},
    gguf_writer::{F32, GgufWriter, MXFP4, Q8_0},
    ok,
};

const TABLES: &str = "per_layer_token_embd.weight";
/// The Engram layers of the tiny model with the rows of their tables, and the
/// width of a row.
const TABLE_ROWS: [(u64, u64); 2] = [(1, 384), (4, 552)];
const ROW_WIDTH: u64 = 64;

fn tiny() -> V41Gguf {
    EngineTiny::new(with_engram(exact_config())).as_gguf(GgufForm {
        dense: DenseStorage::Q8_0,
        table: TableStorage::Dense(DenseStorage::Q8_0),
        place: TablePlace::Apart,
    })
}

fn config(file: &V41Gguf) -> DeepSeekV41Config {
    ok(DeepSeekV41Config::from_gguf(&file.open(), None)).config
}

#[test]
fn every_tensor_has_its_published_name_and_the_joined_table_is_split_by_layer() {
    let file = tiny();
    let config = config(&file);
    let map = ok(map_gguf_tensors(&file.open(), &config));
    assert!(map.unused.is_empty(), "{:?}", map.unused);
    let index = ok(CheckpointIndex::from_gguf(file.open(), &map.views));
    let of = |name: &str| match index.tensors().find(|tensor| tensor.name() == name) {
        Some(tensor) => (tensor.dtype(), tensor.shape().to_vec()),
        None => panic!("no {name}"),
    };
    for (layer, rows) in TABLE_ROWS {
        assert_eq!(
            of(&format!("layers.{layer}.engram.embed.weight")),
            (StoredDType::F32, vec![rows, ROW_WIDTH])
        );
        let (gate, _) = of(&format!("layers.{layer}.engram.gate_weight"));
        assert_eq!(gate, StoredDType::F32);
        let (projection, _) = of(&format!("layers.{layer}.engram.wkv.weight"));
        assert_eq!(projection, StoredDType::Q8Block32);
    }
    assert_eq!(of("layers.0.hc_attn_fn").0, StoredDType::F32);
    assert_eq!(of("embed.weight").0, StoredDType::Q8Block32);
    assert_eq!(of("layers.1.ffn.experts.0.w2.weight").0, StoredDType::I8);
    assert_eq!(of("layers.1.ffn.experts.0.w2.scale").0, StoredDType::F8E8M0);
}

/// The error for a separate table file with these contents.
fn refused(table: GgufWriter) -> (GgufSettingsError, std::path::PathBuf) {
    let file = tiny();
    let config = config(&file);
    let path = file.root().join("other-table.gguf");
    ok(std::fs::write(&path, table.build()));
    let gguf = ok(Gguf::open_with_replacement(&file.path, &path));
    match map_gguf_tensors(&gguf, &config) {
        Err(ModelError::GgufSettings(error)) => (error, path),
        Err(error) => panic!("unexpected {error:?}"),
        Ok(_) => panic!("the table was accepted"),
    }
}

fn assert_names(error: &GgufSettingsError, path: &Path) {
    let text = error.to_string();
    assert!(text.contains(&path.display().to_string()), "{text}");
    assert!(text.contains(TABLES), "{text}");
}

#[test]
fn a_table_of_another_shape_or_type_is_refused_by_file_name() {
    let rows: u64 = TABLE_ROWS.iter().map(|(_, rows)| rows).sum();
    let width = ROW_WIDTH;
    let table = |type_id, rows: u64, bytes: u64| {
        let bytes = vec![0; usize::try_from(bytes).unwrap_or(0)];
        GgufWriter::default().tensor(TABLES, type_id, &[rows, width], bytes)
    };
    let row = width / 32 * 34;
    for (type_id, rows, bytes) in [
        (Q8_0, rows - 1, (rows - 1) * row),
        (Q8_0, rows + 1, (rows + 1) * row),
        (F32, rows + 1, (rows + 1) * width * 4),
        (MXFP4, rows, rows * (width / 32 * 17)),
    ] {
        let (error, path) = refused(table(type_id, rows, bytes));
        assert!(
            matches!(error, GgufSettingsError::TensorStorage { .. }),
            "{error:?}"
        );
        assert_names(&error, &path);
    }
}

#[test]
fn a_model_without_its_table_is_refused() {
    let file = tiny();
    let config = config(&file);
    // A file of the same architecture that holds no table at all.
    let path = file.root().join("no-table.gguf");
    let lone = GgufWriter::default().tensor("token_embd.weight", Q8_0, &[2, 32], vec![1; 68]);
    ok(std::fs::write(&path, lone.build()));
    match map_gguf_tensors(&ok(Gguf::open(&path)), &config) {
        Err(ModelError::GgufSettings(error)) => {
            assert!(
                matches!(error, GgufSettingsError::MissingTensor { .. }),
                "{error:?}"
            );
            assert_names(&error, &path);
        }
        Err(error) => panic!("unexpected {error:?}"),
        Ok(_) => panic!("a model without its table was accepted"),
    }
}
