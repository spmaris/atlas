//! Writes the tiny checkpoint and every traced value to a directory, for the
//! comparison with the official PyTorch code. That comparison lives outside
//! the repository. Ignored: it needs `ATLAS_ORACLE_DUMP_DIR`.
use std::collections::BTreeMap;
use std::path::Path;

use atlas_oracle::config::NumericsMode;
use atlas_oracle::deepseek_v41::{LayerTrace, PositionTrace};
use atlas_testkit::deepseek_v41_tiny_fixture::{
    TINY_TOKENS, tiny_config_json, write_tiny_checkpoint,
};
use atlas_testkit::ok;

use super::support::{load, run};

#[derive(Default)]
struct Dump {
    floats: BTreeMap<String, Vec<f32>>,
    lists: BTreeMap<String, Vec<serde_json::Value>>,
}

impl Dump {
    fn floats(&mut self, name: String, values: &[f32]) {
        self.floats.entry(name).or_default().extend(values);
    }

    fn list(&mut self, name: String, value: serde_json::Value) {
        self.lists.entry(name).or_default().push(value);
    }

    fn layer(&mut self, index: usize, layer: &LayerTrace) {
        let name = |part: &str| format!("layer_{index}_{part}");
        for (part, values) in [
            ("input", &layer.input),
            ("attention_input", &layer.attention_input),
            ("window_row", &layer.attention.window_row),
            ("attention_output", &layer.attention.output),
            ("middle", &layer.middle),
            ("moe_input", &layer.moe_input),
            ("expert_weights", &layer.moe.expert_weights),
            ("moe_output", &layer.moe.output),
            ("output", &layer.output),
            ("pre_mix", &layer.pre_mix),
        ] {
            self.floats(name(part), values);
        }
        self.list(name("expert_ids"), serde_json::json!(layer.moe.expert_ids));
        self.list(
            name("window_len"),
            serde_json::json!(layer.attention.window_len),
        );
        if let Some(engram) = &layer.engram {
            self.list(name("engram_rows"), serde_json::json!(engram.rows));
        }
        if let Some(compressed) = &layer.attention.compressed {
            self.floats(name("compressed_kv"), &compressed.row);
            self.floats(name("index_key"), &compressed.index_key);
        }
        if let Some(rows) = &layer.attention.compressed_rows {
            self.list(name("compressed_rows"), serde_json::json!(rows));
        }
        if let Some(selection) = &layer.attention.selection {
            self.list(name("scores"), serde_json::json!(selection.scores));
            if let Some(mask) = &selection.candidates {
                self.list(name("candidates"), serde_json::json!(mask));
            }
        }
    }

    fn write(positions: &[PositionTrace], directory: &Path) {
        let mut dump = Self::default();
        for position in positions {
            for (index, layer) in position.layers.iter().enumerate() {
                dump.layer(index, layer);
            }
            dump.floats("hidden".to_owned(), &position.hidden);
            dump.floats("logits".to_owned(), &position.logits);
        }
        ok(std::fs::create_dir_all(directory));
        for (name, values) in &dump.floats {
            let bytes: Vec<u8> = values.iter().flat_map(|x| x.to_le_bytes()).collect();
            ok(std::fs::write(directory.join(format!("{name}.bin")), bytes));
        }
        let lists = serde_json::json!(dump.lists).to_string();
        ok(std::fs::write(directory.join("lists.json"), lists));
    }
}

#[test]
#[ignore = "requires ATLAS_ORACLE_DUMP_DIR (outside the repo); feeds the external PyTorch comparison"]
fn dump_for_torch_comparison() {
    let directory = match std::env::var("ATLAS_ORACLE_DUMP_DIR") {
        Ok(value) => std::path::PathBuf::from(value),
        Err(_) => panic!("set ATLAS_ORACLE_DUMP_DIR to a directory outside the repository"),
    };
    let checkpoint = directory.join("checkpoint");
    ok(std::fs::create_dir_all(&checkpoint));
    ok(write_tiny_checkpoint(&checkpoint));
    let tokens = serde_json::json!(TINY_TOKENS.to_vec()).to_string();
    ok(std::fs::write(checkpoint.join("tokens.json"), tokens));
    for (mode, name) in [
        (NumericsMode::UpstreamQat, "qat"),
        (NumericsMode::F32, "f32"),
    ] {
        let model = load(&checkpoint, &tiny_config_json(), mode);
        for (path, prompt) in [("prompt", TINY_TOKENS.len()), ("steps", 1)] {
            let (positions, _) = run(&model, prompt);
            Dump::write(&positions, &directory.join(format!("rust_{name}_{path}")));
        }
    }
}
