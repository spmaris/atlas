//! The tiny DeepSeek-V4.1 checkpoint as a released directory: the released
//! `config.json` form and a `tokenizer.json` with the control tokens of the
//! chat format, so a command line can open it.

use std::collections::BTreeMap;

use serde_json::{Value, json};

use crate::deepseek_v41_engine_fixture::{EngineTiny, exact_config, with_engram};
use crate::ok;

/// Byte tokens `0..=255`, then these. The image token must be the last one.
const CONTROL_TOKENS: [&str; 9] = [
    "<｜begin▁of▁sentence｜>",
    "<｜end▁of▁sentence｜>",
    "<｜User｜>",
    "<｜Assistant｜>",
    "<think>",
    "</think>",
    "<｜System｜>",
    "｜DSML｜",
    "<｜deepseek_image｜>",
];
pub const END_OF_SENTENCE: u32 = 257;
/// The classes that the tokenizer's vocabulary has.
pub const TOKEN_CLASSES: u32 = 236;

fn byte_alphabet() -> Vec<char> {
    let mut extra = 256_u32;
    (0..=255_u32)
        .map(|byte| {
            let code = if matches!(byte, 33..=126 | 161..=172 | 174..=255) {
                byte
            } else {
                extra += 1;
                extra - 1
            };
            char::from_u32(code).unwrap_or('?')
        })
        .collect()
}

/// A byte-level BPE without merges, plus the control tokens.
fn tokenizer_json() -> Value {
    let vocab: BTreeMap<String, usize> = byte_alphabet()
        .iter()
        .enumerate()
        .map(|(byte, character)| (character.to_string(), byte))
        .collect();
    let added: Vec<Value> = CONTROL_TOKENS
        .iter()
        .enumerate()
        .map(|(index, content)| {
            json!({"id": 256 + index, "content": content, "single_word": false, "lstrip": false,
                   "rstrip": false, "normalized": false, "special": true})
        })
        .collect();
    json!({
        "version": "1.0", "truncation": null, "padding": null,
        "added_tokens": added,
        "normalizer": {"type": "Sequence", "normalizers": []},
        "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
            {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": false},
        ]},
        "post_processor": null,
        "decoder": {"type": "ByteLevel", "add_prefix_space": true, "trim_offsets": true, "use_regex": true},
        "model": {
            "type": "BPE", "dropout": null, "unk_token": null,
            "continuing_subword_prefix": null, "end_of_word_suffix": null,
            "fuse_unk": false, "byte_fallback": false, "vocab": vocab, "merges": [],
        },
    })
}

/// All ten layers with Engram, in the sizes whose sums are exact.
pub fn chat_checkpoint() -> EngineTiny {
    chat_checkpoint_with_classes(TOKEN_CLASSES)
}

/// The same with another class count in the config than the tokenizer has.
pub fn chat_checkpoint_with_classes(classes: u32) -> EngineTiny {
    let mut config = with_engram(exact_config());
    config["vocab_size"] = (256 + CONTROL_TOKENS.len()).into();
    config["engram_compressed_vocab_size"] = classes.into();
    let tiny = EngineTiny::new(config);
    tiny.write_released_config();
    ok(std::fs::write(
        tiny.root().join("tokenizer.json"),
        tokenizer_json().to_string(),
    ));
    tiny
}
