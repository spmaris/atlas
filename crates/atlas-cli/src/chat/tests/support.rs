use std::collections::BTreeMap;
use std::fmt::Debug;

use atlas_tokenizer::{END_OF_SENTENCE_TOKEN, Tokenizer};
use serde_json::json;

pub const STOP: u32 = 256;

pub fn ok<T, E: Debug>(result: Result<T, E>) -> T {
    match result {
        Ok(value) => value,
        Err(error) => panic!("unexpected error: {error:?}"),
    }
}

fn byte_alphabet() -> Vec<char> {
    let mut chars = Vec::with_capacity(256);
    let mut extra = 256u32;
    for byte in 0..=255u32 {
        let direct = matches!(byte, 33..=126 | 161..=172 | 174..=255);
        if direct {
            chars.push(char::from_u32(byte).unwrap_or('?'));
        } else {
            chars.push(char::from_u32(extra).unwrap_or('?'));
            extra += 1;
        }
    }
    chars
}

pub fn tokenizer() -> Tokenizer {
    let mut vocab = BTreeMap::new();
    for (byte, character) in byte_alphabet().iter().enumerate() {
        vocab.insert(character.to_string(), byte);
    }
    let definition = json!({
        "version": "1.0", "truncation": null, "padding": null,
        "added_tokens": [{
            "id": STOP, "content": END_OF_SENTENCE_TOKEN,
            "single_word": false, "lstrip": false, "rstrip": false,
            "normalized": false, "special": true,
        }],
        "normalizer": {"type": "Sequence", "normalizers": []},
        "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
            {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": false},
        ]},
        "post_processor": null,
        "decoder": {"type": "ByteLevel", "add_prefix_space": true, "trim_offsets": true, "use_regex": true},
        "model": {
            "type": "BPE", "dropout": null, "unk_token": null,
            "continuing_subword_prefix": null, "end_of_word_suffix": null,
            "fuse_unk": false, "byte_fallback": false,
            "vocab": vocab, "merges": [],
        },
    });
    ok(Tokenizer::from_json_bytes(
        definition.to_string().as_bytes(),
    ))
}
