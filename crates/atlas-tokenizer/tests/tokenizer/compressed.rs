//! Token classes against `build_compressed_token_map` of the official
//! DeepSeek-V4.1 `engram.py`.

use atlas_tokenizer::Tokenizer;
use serde::Deserialize;
use serde_json::{Map, json};

use super::support::{base_definition, build, byte_alphabet, ok};

#[derive(Deserialize)]
struct Golden {
    /// `(id, text, whether the characters stand for raw bytes)` of the tokens
    /// after the 256 byte tokens.
    tokens: Vec<(u32, String, bool)>,
    added: Vec<(u32, String, bool)>,
    class_count: u32,
    class_of_token: Vec<u32>,
}

fn golden() -> Golden {
    ok(serde_json::from_str(include_str!("compressed_golden.json")))
}

fn tokenizer(golden: &Golden) -> Tokenizer {
    let alphabet = byte_alphabet();
    let mut vocabulary = Map::new();
    for (byte, character) in alphabet.iter().enumerate() {
        vocabulary.insert(character.to_string(), json!(byte));
    }
    for (id, text, raw) in &golden.tokens {
        let bytes: Vec<usize> = if *raw {
            text.chars().map(|byte| byte as usize).collect()
        } else {
            text.bytes().map(usize::from).collect()
        };
        let token: String = bytes.into_iter().map(|byte| alphabet[byte]).collect();
        vocabulary.insert(token, json!(id));
    }
    let added: Vec<_> = golden
        .added
        .iter()
        .map(|(id, content, special)| {
            json!({
                "id": id, "content": content, "special": special, "single_word": false,
                "lstrip": false, "rstrip": false, "normalized": false,
            })
        })
        .collect();
    let mut definition = base_definition();
    definition["added_tokens"] = json!(added);
    definition["model"]["vocab"] = json!(vocabulary);
    definition["model"]["merges"] = json!([]);
    build(&definition)
}

#[test]
fn classes_match_the_official_map_of_a_tokenizer_with_every_rule() {
    let golden = golden();
    let compressed = ok(tokenizer(&golden).compressed_vocabulary());
    assert_eq!(compressed.class_of_token(), golden.class_of_token);
    assert_eq!(compressed.class_count(), golden.class_count);
}

#[test]
fn case_accents_and_spaces_do_not_separate_tokens_but_letters_do() {
    let golden = golden();
    let compressed = ok(tokenizer(&golden).compressed_vocabulary());
    let class = |text: &str| {
        let token = golden.tokens.iter().find(|(_, token, _)| token == text);
        token.map(|(id, _, _)| compressed.class_of_token()[*id as usize])
    };
    assert_eq!(class(" The"), class("THE"));
    assert_eq!(class("\u{e9}"), class("e\u{301}"));
    assert_ne!(class("the"), class("fi"));
    // A space is a class of its own, not the class of an empty text.
    assert_eq!(class("  "), Some(compressed.class_of_token()[32]));
    assert_ne!(class("\u{301}"), class("  "));
}

/// 64-bit FNV-1a of the classes as little-endian `u32`.
fn digest(classes: &[u32]) -> u64 {
    classes
        .iter()
        .flat_map(|class| class.to_le_bytes())
        .fold(0xcbf2_9ce4_8422_2325, |hash, byte| {
            (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3)
        })
}

#[test]
#[ignore = "requires ATLAS_DEEPSEEK_V41_ROOT (directory with the DeepSeek-V4.1-Flash tokenizer.json)"]
fn the_released_tokenizer_has_the_published_classes() {
    let root = match std::env::var_os("ATLAS_DEEPSEEK_V41_ROOT") {
        Some(root) => std::path::PathBuf::from(root),
        None => panic!("ATLAS_DEEPSEEK_V41_ROOT is not set"),
    };
    let tokenizer = ok(Tokenizer::from_file(&root.join("tokenizer.json")));
    let compressed = ok(tokenizer.compressed_vocabulary());
    assert_eq!(compressed.class_of_token().len(), 129_280);
    // `engram_compressed_vocab_size` of the released config.
    assert_eq!(compressed.class_count(), 99_092);
    assert_eq!(compressed.class_of_token()[..3], [0, 1, 2]);
    assert_eq!(digest(compressed.class_of_token()), 0x6b5c_fa68_a5f5_7ba6);
}
