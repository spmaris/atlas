use std::collections::HashMap;

use fancy_regex::Regex;
use serde::Deserialize;
use serde_json::Value;

use crate::error::TokenizerError;

#[derive(Deserialize)]
pub(crate) struct RawTokenizerFile {
    pub(crate) truncation: Option<Value>,
    pub(crate) padding: Option<Value>,
    #[serde(default)]
    pub(crate) added_tokens: Vec<RawAddedToken>,
    pub(crate) normalizer: Option<Value>,
    pub(crate) pre_tokenizer: Option<Value>,
    pub(crate) post_processor: Option<Value>,
    pub(crate) decoder: Option<Value>,
    pub(crate) model: RawModel,
}

#[derive(Deserialize)]
pub(crate) struct RawAddedToken {
    pub(crate) id: u32,
    pub(crate) content: String,
    #[serde(default)]
    pub(crate) single_word: bool,
    #[serde(default)]
    pub(crate) lstrip: bool,
    #[serde(default)]
    pub(crate) rstrip: bool,
    #[serde(default)]
    pub(crate) normalized: bool,
    #[serde(default)]
    pub(crate) special: bool,
}

#[derive(Deserialize)]
#[serde(untagged)]
pub(crate) enum RawMerge {
    Joined(String),
    Pair(String, String),
}

#[derive(Deserialize)]
pub(crate) struct RawModel {
    #[serde(rename = "type")]
    pub(crate) kind: String,
    pub(crate) dropout: Option<f64>,
    pub(crate) unk_token: Option<Value>,
    pub(crate) continuing_subword_prefix: Option<String>,
    pub(crate) end_of_word_suffix: Option<String>,
    pub(crate) fuse_unk: Option<bool>,
    pub(crate) byte_fallback: Option<bool>,
    pub(crate) ignore_merges: Option<bool>,
    pub(crate) vocab: HashMap<String, u32>,
    pub(crate) merges: Vec<RawMerge>,
}

fn component_kind<'a>(section: &'static str, value: &'a Value) -> Result<&'a str, TokenizerError> {
    match value.get("type").and_then(Value::as_str) {
        Some(kind) => Ok(kind),
        None => Err(TokenizerError::UnsupportedComponent {
            section,
            component: String::from("<untyped>"),
        }),
    }
}

fn unsupported(section: &'static str, component: &str) -> TokenizerError {
    TokenizerError::UnsupportedComponent {
        section,
        component: component.to_owned(),
    }
}

fn setting_is(value: &Value, key: &str, expected: bool) -> bool {
    match value.get(key) {
        None | Some(Value::Null) => !expected,
        Some(Value::Bool(actual)) => *actual == expected,
        Some(_) => false,
    }
}

/// Accepts only normalizers that leave text unchanged: absent, or a
/// `Sequence` whose members are all themselves identity.
pub(crate) fn require_identity_normalizer(value: Option<&Value>) -> Result<(), TokenizerError> {
    const SECTION: &str = "normalizer";
    let value = match value {
        None | Some(Value::Null) => return Ok(()),
        Some(value) => value,
    };
    let kind = match component_kind(SECTION, value) {
        Ok(kind) => kind,
        Err(error) => return Err(error),
    };
    if kind != "Sequence" {
        return Err(unsupported(SECTION, kind));
    }
    let members = match value.get("normalizers").and_then(Value::as_array) {
        Some(members) => members,
        None => return Err(unsupported(SECTION, "Sequence without normalizers")),
    };
    for member in members {
        match require_identity_normalizer(Some(member)) {
            Ok(()) => {}
            Err(error) => return Err(error),
        }
    }
    Ok(())
}

/// Accepts only a `ByteLevel` post-processor, which never changes ids, or none.
pub(crate) fn require_byte_level_post_processor(
    value: Option<&Value>,
) -> Result<(), TokenizerError> {
    const SECTION: &str = "post_processor";
    match value {
        None | Some(Value::Null) => Ok(()),
        Some(value) => match component_kind(SECTION, value) {
            Ok("ByteLevel") => Ok(()),
            Ok(other) => Err(unsupported(SECTION, other)),
            Err(error) => Err(error),
        },
    }
}

pub(crate) fn require_byte_level_decoder(value: Option<&Value>) -> Result<(), TokenizerError> {
    const SECTION: &str = "decoder";
    match value {
        None | Some(Value::Null) => Err(TokenizerError::MissingComponent { section: SECTION }),
        Some(value) => match component_kind(SECTION, value) {
            Ok("ByteLevel") => Ok(()),
            Ok(other) => Err(unsupported(SECTION, other)),
            Err(error) => Err(error),
        },
    }
}

pub(crate) fn parse_pre_tokenizer(value: Option<&Value>) -> Result<Vec<Regex>, TokenizerError> {
    const SECTION: &str = "pre_tokenizer";
    let value = match value {
        None | Some(Value::Null) => {
            return Err(TokenizerError::MissingComponent { section: SECTION });
        }
        Some(value) => value,
    };
    let mut steps = Vec::new();
    match flatten_pre_tokenizer(value, &mut steps) {
        Ok(()) => {}
        Err(error) => return Err(error),
    }
    let mut patterns = Vec::new();
    let mut byte_level_seen = false;
    for step in steps {
        if byte_level_seen {
            return Err(TokenizerError::UnsupportedSetting {
                section: SECTION,
                setting: "steps after ByteLevel",
            });
        }
        let kind = match component_kind(SECTION, step) {
            Ok(kind) => kind,
            Err(error) => return Err(error),
        };
        match kind {
            "ByteLevel" => {
                if !setting_is(step, "add_prefix_space", false) {
                    return Err(TokenizerError::UnsupportedSetting {
                        section: SECTION,
                        setting: "ByteLevel add_prefix_space",
                    });
                }
                if !setting_is(step, "use_regex", false) {
                    return Err(TokenizerError::UnsupportedSetting {
                        section: SECTION,
                        setting: "ByteLevel use_regex",
                    });
                }
                byte_level_seen = true;
            }
            "Split" => match compile_split(step) {
                Ok(regex) => patterns.push(regex),
                Err(error) => return Err(error),
            },
            other => return Err(unsupported(SECTION, other)),
        }
    }
    if !byte_level_seen {
        return Err(TokenizerError::MissingComponent {
            section: "pre_tokenizer ByteLevel step",
        });
    }
    Ok(patterns)
}

fn flatten_pre_tokenizer<'a>(
    value: &'a Value,
    steps: &mut Vec<&'a Value>,
) -> Result<(), TokenizerError> {
    const SECTION: &str = "pre_tokenizer";
    let kind = match component_kind(SECTION, value) {
        Ok(kind) => kind,
        Err(error) => return Err(error),
    };
    if kind != "Sequence" {
        steps.push(value);
        return Ok(());
    }
    let members = match value.get("pretokenizers").and_then(Value::as_array) {
        Some(members) => members,
        None => return Err(unsupported(SECTION, "Sequence without pretokenizers")),
    };
    for member in members {
        match flatten_pre_tokenizer(member, steps) {
            Ok(()) => {}
            Err(error) => return Err(error),
        }
    }
    Ok(())
}

fn compile_split(step: &Value) -> Result<Regex, TokenizerError> {
    const SECTION: &str = "pre_tokenizer";
    match step.get("behavior").and_then(Value::as_str) {
        Some("Isolated") => {}
        _ => {
            return Err(TokenizerError::UnsupportedSetting {
                section: SECTION,
                setting: "Split behavior other than Isolated",
            });
        }
    }
    if !setting_is(step, "invert", false) {
        return Err(TokenizerError::UnsupportedSetting {
            section: SECTION,
            setting: "Split invert",
        });
    }
    let pattern = match step
        .get("pattern")
        .and_then(|pattern| pattern.get("Regex"))
        .and_then(Value::as_str)
    {
        Some(pattern) => pattern,
        None => {
            return Err(TokenizerError::UnsupportedSetting {
                section: SECTION,
                setting: "Split pattern other than Regex",
            });
        }
    };
    match Regex::new(pattern) {
        Ok(regex) => Ok(regex),
        Err(source) => Err(TokenizerError::InvalidPattern {
            pattern: pattern.to_owned(),
            source: Box::new(source),
        }),
    }
}

pub(crate) fn require_plain_bpe(model: &RawModel) -> Result<(), TokenizerError> {
    const SECTION: &str = "model";
    if model.kind != "BPE" {
        return Err(unsupported(SECTION, &model.kind));
    }
    let refusals = [
        (model.dropout.is_some(), "dropout"),
        (
            !matches!(model.unk_token, None | Some(Value::Null)),
            "unk_token",
        ),
        (
            model
                .continuing_subword_prefix
                .as_deref()
                .is_some_and(|prefix| !prefix.is_empty()),
            "continuing_subword_prefix",
        ),
        (
            model
                .end_of_word_suffix
                .as_deref()
                .is_some_and(|suffix| !suffix.is_empty()),
            "end_of_word_suffix",
        ),
        (model.fuse_unk == Some(true), "fuse_unk"),
        (model.byte_fallback == Some(true), "byte_fallback"),
        (model.ignore_merges == Some(true), "ignore_merges"),
    ];
    for (refused, setting) in refusals {
        if refused {
            return Err(TokenizerError::UnsupportedSetting {
                section: SECTION,
                setting,
            });
        }
    }
    Ok(())
}

pub(crate) fn require_no_truncation_or_padding(
    file: &RawTokenizerFile,
) -> Result<(), TokenizerError> {
    if !matches!(file.truncation, None | Some(Value::Null)) {
        return Err(unsupported("truncation", "enabled"));
    }
    if !matches!(file.padding, None | Some(Value::Null)) {
        return Err(unsupported("padding", "enabled"));
    }
    Ok(())
}
