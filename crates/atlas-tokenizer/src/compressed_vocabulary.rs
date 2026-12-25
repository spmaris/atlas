//! The compressed vocabulary n-gram tables are hashed over: tokens whose texts
//! are equal after normalisation (compatibility forms, accents, case and
//! whitespace) share one class.

use std::collections::HashMap;

use unicode_normalization::{UnicodeNormalization, char::is_combining_mark};

use crate::{
    byte_level::ByteAlphabet,
    error::TokenizerError,
    tokenizer::{DecodeEntry, Tokenizer},
};

/// Stands for a token that is one space, which trimming would empty. A token
/// text that holds this private-use character is treated as holding a space.
const SPACE_STAND_IN: char = '\u{e000}';

/// The class of every token. Classes are numbered in the order in which the
/// tokens, by id, first need them.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CompressedVocabulary {
    class_of_token: Vec<u32>,
    class_count: u32,
}

impl CompressedVocabulary {
    /// Class of each token id.
    #[must_use]
    pub fn class_of_token(&self) -> &[u32] {
        &self.class_of_token
    }

    #[must_use]
    pub const fn class_count(&self) -> u32 {
        self.class_count
    }
}

impl Tokenizer {
    /// Assigns every token to its class. This walks the whole vocabulary, so it
    /// is meant to run once per loaded model.
    pub fn compressed_vocabulary(&self) -> Result<CompressedVocabulary, TokenizerError> {
        let alphabet = ByteAlphabet::new();
        let mut classes: HashMap<String, u32> = HashMap::new();
        let mut class_of_token = Vec::with_capacity(self.entries.len());
        let mut class_count = 0_u32;
        for (id, entry) in (0_u32..).zip(&self.entries) {
            let text = match self.decode(&[id], false) {
                Ok(text) => text,
                Err(error) => return Err(error),
            };
            let class = *classes
                .entry(class_key(entry, text, &alphabet))
                .or_insert_with(|| {
                    let class = class_count;
                    class_count += 1;
                    class
                });
            class_of_token.push(class);
        }
        Ok(CompressedVocabulary {
            class_of_token,
            class_count,
        })
    }
}

/// Tokens with equal keys share a class. A token that is not valid text by
/// itself is known by its vocabulary entry, one that normalises to nothing by
/// its own text.
fn class_key(entry: &DecodeEntry, text: String, alphabet: &ByteAlphabet) -> String {
    if text.contains(char::REPLACEMENT_CHARACTER) {
        return match entry {
            DecodeEntry::Bytes(bytes) => bytes.iter().map(|byte| alphabet.char_of(*byte)).collect(),
            DecodeEntry::Added { text, .. } => text.clone(),
        };
    }
    let normalized = normalize(&text);
    if normalized.is_empty() {
        text
    } else {
        normalized
    }
}

fn normalize(text: &str) -> String {
    let folded = text
        .nfkc()
        .nfd()
        .filter(|character| !is_combining_mark(*character))
        .flat_map(char::to_lowercase);
    let mut spaced = String::with_capacity(text.len());
    for character in folded {
        if matches!(character, ' ' | '\t' | '\r' | '\n') {
            if !spaced.ends_with(' ') {
                spaced.push(' ');
            }
        } else {
            spaced.push(character);
        }
    }
    if spaced == " " {
        return spaced;
    }
    spaced.trim().replace(SPACE_STAND_IN, " ")
}
