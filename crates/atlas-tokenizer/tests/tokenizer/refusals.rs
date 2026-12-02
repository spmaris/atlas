use atlas_tokenizer::{Tokenizer, TokenizerError};
use serde_json::{Value, json};

use super::support::*;

fn load(definition: &Value) -> Result<Tokenizer, TokenizerError> {
    Tokenizer::from_json_bytes(definition.to_string().as_bytes())
}

fn refused(definition: &Value) -> TokenizerError {
    match load(definition) {
        Ok(_) => panic!("definition should have been refused"),
        Err(error) => error,
    }
}

fn expect_component(definition: &Value, section: &str, component: &str) {
    match refused(definition) {
        TokenizerError::UnsupportedComponent {
            section: found_section,
            component: found,
        } => {
            assert_eq!(found_section, section);
            assert_eq!(found, component);
        }
        other => panic!("expected UnsupportedComponent, got {other:?}"),
    }
}

fn expect_setting(definition: &Value, section: &str, setting: &str) {
    match refused(definition) {
        TokenizerError::UnsupportedSetting {
            section: found_section,
            setting: found,
        } => {
            assert_eq!(found_section, section);
            assert!(found.contains(setting), "{found} should mention {setting}");
        }
        other => panic!("expected UnsupportedSetting, got {other:?}"),
    }
}

#[test]
fn the_base_definition_loads() {
    ok(load(&base_definition()));
}

#[test]
fn unsupported_normalizer_is_named() {
    let mut definition = base_definition();
    definition["normalizer"] = json!({"type": "Lowercase"});
    expect_component(&definition, "normalizer", "Lowercase");
    definition["normalizer"] = json!({"type": "Sequence", "normalizers": [{"type": "NFC"}]});
    expect_component(&definition, "normalizer", "NFC");
}

#[test]
fn null_normalizer_is_identity() {
    let mut definition = base_definition();
    definition["normalizer"] = Value::Null;
    ok(load(&definition));
}

#[test]
fn unsupported_pre_tokenizer_is_named() {
    let mut definition = base_definition();
    definition["pre_tokenizer"] = json!({"type": "Whitespace"});
    expect_component(&definition, "pre_tokenizer", "Whitespace");
    definition["pre_tokenizer"] = json!({"type": "Metaspace"});
    expect_component(&definition, "pre_tokenizer", "Metaspace");
}

#[test]
fn pre_tokenizer_settings_are_checked() {
    let mut definition = base_definition();
    definition["pre_tokenizer"]["pretokenizers"][0]["behavior"] = json!("Removed");
    expect_setting(&definition, "pre_tokenizer", "behavior");
    let mut definition = base_definition();
    definition["pre_tokenizer"]["pretokenizers"][0]["invert"] = json!(true);
    expect_setting(&definition, "pre_tokenizer", "invert");
    let mut definition = base_definition();
    definition["pre_tokenizer"]["pretokenizers"][0]["pattern"] = json!({"String": " "});
    expect_setting(&definition, "pre_tokenizer", "Regex");
    let mut definition = base_definition();
    definition["pre_tokenizer"]["pretokenizers"][2]["add_prefix_space"] = json!(true);
    expect_setting(&definition, "pre_tokenizer", "add_prefix_space");
    let mut definition = base_definition();
    definition["pre_tokenizer"]["pretokenizers"][2]["use_regex"] = json!(true);
    expect_setting(&definition, "pre_tokenizer", "use_regex");
}

#[test]
fn byte_level_pre_tokenizer_is_required() {
    let mut definition = base_definition();
    definition["pre_tokenizer"] = Value::Null;
    assert!(matches!(
        refused(&definition),
        TokenizerError::MissingComponent {
            section: "pre_tokenizer"
        }
    ));
    let mut definition = base_definition();
    match definition["pre_tokenizer"]["pretokenizers"].as_array_mut() {
        Some(steps) => steps.pop(),
        None => panic!("pretokenizers is not an array"),
    };
    assert!(matches!(
        refused(&definition),
        TokenizerError::MissingComponent { .. }
    ));
}

#[test]
fn invalid_split_pattern_is_typed() {
    let mut definition = base_definition();
    definition["pre_tokenizer"]["pretokenizers"][0]["pattern"] = json!({"Regex": "(unclosed"});
    assert!(matches!(
        refused(&definition),
        TokenizerError::InvalidPattern { .. }
    ));
}

#[test]
fn unsupported_post_processor_and_decoder_are_named() {
    let mut definition = base_definition();
    definition["post_processor"] = json!({"type": "TemplateProcessing"});
    expect_component(&definition, "post_processor", "TemplateProcessing");
    let mut definition = base_definition();
    definition["decoder"] = json!({"type": "Metaspace"});
    expect_component(&definition, "decoder", "Metaspace");
    definition["decoder"] = Value::Null;
    assert!(matches!(
        refused(&definition),
        TokenizerError::MissingComponent { section: "decoder" }
    ));
}

#[test]
fn unsupported_model_and_settings_are_refused() {
    let mut definition = base_definition();
    definition["model"]["type"] = json!("WordPiece");
    expect_component(&definition, "model", "WordPiece");
    for (key, value, name) in [
        ("dropout", json!(0.1), "dropout"),
        ("unk_token", json!("<unk>"), "unk_token"),
        (
            "continuing_subword_prefix",
            json!("##"),
            "continuing_subword_prefix",
        ),
        ("end_of_word_suffix", json!("</w>"), "end_of_word_suffix"),
        ("fuse_unk", json!(true), "fuse_unk"),
        ("byte_fallback", json!(true), "byte_fallback"),
        ("ignore_merges", json!(true), "ignore_merges"),
    ] {
        let mut definition = base_definition();
        definition["model"][key] = value;
        expect_setting(&definition, "model", name);
    }
}

#[test]
fn truncation_and_padding_are_refused() {
    let mut definition = base_definition();
    definition["truncation"] = json!({"max_length": 8});
    expect_component(&definition, "truncation", "enabled");
    let mut definition = base_definition();
    definition["padding"] = json!({"strategy": "Longest"});
    expect_component(&definition, "padding", "enabled");
}

#[test]
fn vocabulary_defects_are_typed() {
    let mut definition = base_definition();
    match definition["model"]["vocab"].as_object_mut() {
        Some(vocab) => vocab.remove("Ā"),
        None => panic!("vocab is not an object"),
    };
    assert!(matches!(
        refused(&definition),
        TokenizerError::MissingByteToken { .. }
    ));

    let mut definition = base_definition();
    definition["model"]["merges"] = json!(["h e", "onlyone"]);
    assert!(matches!(
        refused(&definition),
        TokenizerError::MalformedMerge { index: 1 }
    ));

    let mut definition = base_definition();
    definition["model"]["merges"] = json!(["h zzz"]);
    assert!(matches!(
        refused(&definition),
        TokenizerError::MergeTokenMissing { index: 0, .. }
    ));

    let mut definition = base_definition();
    definition["model"]["merges"] = json!(["h h"]);
    assert!(matches!(
        refused(&definition),
        TokenizerError::MergeTokenMissing { index: 0, .. }
    ));

    let mut definition = base_definition();
    definition["added_tokens"][1]["content"] = json!("<s>");
    assert!(matches!(
        refused(&definition),
        TokenizerError::DuplicateAddedToken { .. }
    ));

    let mut definition = base_definition();
    definition["added_tokens"][0]["id"] = json!(5000);
    assert!(matches!(
        refused(&definition),
        TokenizerError::InvalidTokenIds { .. }
    ));

    let mut definition = base_definition();
    definition["model"]["vocab"]["he"] = json!(0);
    assert!(matches!(
        refused(&definition),
        TokenizerError::InvalidTokenIds { .. }
    ));
}

#[test]
fn array_merges_are_accepted() {
    let mut definition = base_definition();
    definition["model"]["merges"] = json!([["h", "e"], ["l", "l"]]);
    let tokenizer = build(&definition);
    assert_eq!(ok(tokenizer.encode("hell")), vec![HE, LL]);
}

#[test]
fn malformed_json_and_missing_file_are_typed() {
    assert!(matches!(
        Tokenizer::from_json_bytes(b"{not json"),
        Err(TokenizerError::Json(_))
    ));
    assert!(matches!(
        Tokenizer::from_json_bytes(b"{}"),
        Err(TokenizerError::Json(_))
    ));
    let directory = ok(tempfile::tempdir());
    let missing = directory.path().join("absent.json");
    assert!(matches!(
        Tokenizer::from_file(&missing),
        Err(TokenizerError::ReadFile { .. })
    ));
    let present = directory.path().join("tokenizer.json");
    ok(std::fs::write(&present, base_definition().to_string()));
    let tokenizer = ok(Tokenizer::from_file(&present));
    assert_eq!(ok(tokenizer.encode("hello")), vec![HELLO]);
}
