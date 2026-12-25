//! Ids `0..=255` are the byte tokens in byte order. Merges build `he`, `ll`,
//! `hell`, `hello` and `12`. Added tokens follow, one per flag.

use std::{collections::BTreeMap, fmt::Debug};

use atlas_tokenizer::Tokenizer;
use serde_json::{Value, json};

pub fn ok<T, E: Debug>(result: Result<T, E>) -> T {
    match result {
        Ok(value) => value,
        Err(error) => panic!("unexpected error: {error:?}"),
    }
}

pub const HE: u32 = 256;
pub const LL: u32 = 257;
pub const HELL: u32 = 258;
pub const HELLO: u32 = 259;
pub const ONE_TWO: u32 = 260;
pub const SPECIAL: u32 = 262;
pub const PLAIN: u32 = 263;
pub const LSTRIP: u32 = 264;
pub const RSTRIP: u32 = 265;
pub const SINGLE_WORD: u32 = 266;
pub const NORMALIZED: u32 = 267;
pub const SPECIAL_LONG: u32 = 268;

pub fn byte_alphabet() -> Vec<char> {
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

pub fn base_definition() -> Value {
    let alphabet = byte_alphabet();
    let mut vocab = BTreeMap::new();
    for (byte, character) in alphabet.iter().enumerate() {
        vocab.insert(character.to_string(), byte);
    }
    for (index, token) in ["he", "ll", "hell", "hello", "12", "34"].iter().enumerate() {
        vocab.insert((*token).to_owned(), 256 + index);
    }
    let added = |id: u32, content: &str, flags: [bool; 5]| {
        json!({
            "id": id, "content": content,
            "single_word": flags[0], "lstrip": flags[1], "rstrip": flags[2],
            "normalized": flags[3], "special": flags[4],
        })
    };
    json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": [
            added(SPECIAL, "<s>", [false, false, false, false, true]),
            added(PLAIN, "<x>", [false, false, false, false, false]),
            added(LSTRIP, "<l>", [false, true, false, false, false]),
            added(RSTRIP, "<r>", [false, false, true, false, false]),
            added(SINGLE_WORD, "<w>", [true, false, false, false, false]),
            added(NORMALIZED, "<n>", [false, false, false, true, false]),
            added(SPECIAL_LONG, "<s>x", [false, false, false, false, true]),
        ],
        "normalizer": {"type": "Sequence", "normalizers": []},
        "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
            {"type": "Split", "pattern": {"Regex": "\\p{N}{1,3}"}, "behavior": "Isolated", "invert": false},
            {"type": "Split", "pattern": {"Regex": "\\s+(?!\\S)|\\s+"}, "behavior": "Isolated", "invert": false},
            {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": false},
        ]},
        "post_processor": {"type": "ByteLevel", "add_prefix_space": true, "trim_offsets": false, "use_regex": true},
        "decoder": {"type": "ByteLevel", "add_prefix_space": true, "trim_offsets": true, "use_regex": true},
        "model": {
            "type": "BPE", "dropout": null, "unk_token": null,
            "continuing_subword_prefix": null, "end_of_word_suffix": null,
            "fuse_unk": false, "byte_fallback": false,
            "vocab": vocab,
            "merges": ["h e", "l l", "he ll", "hell o", "1 2", "3 4"],
        },
    })
}

pub fn build(definition: &Value) -> Tokenizer {
    ok(Tokenizer::from_json_bytes(
        definition.to_string().as_bytes(),
    ))
}

pub fn tiny() -> Tokenizer {
    build(&base_definition())
}
