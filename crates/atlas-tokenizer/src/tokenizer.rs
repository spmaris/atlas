use std::{collections::HashMap, path::Path};

use fancy_regex::Regex;

use crate::{
    added_tokens::{AddedVocabulary, Piece},
    bpe::Bpe,
    byte_level::ByteAlphabet,
    config::{
        RawTokenizerFile, parse_pre_tokenizer, require_byte_level_decoder,
        require_byte_level_post_processor, require_identity_normalizer,
        require_no_truncation_or_padding, require_plain_bpe,
    },
    error::TokenizerError,
    pre_tokenizer::pre_tokenize,
    prompt::PromptSegment,
};

pub(crate) enum DecodeEntry {
    Bytes(Box<[u8]>),
    Added { text: String, special: bool },
}

pub struct Tokenizer {
    added: AddedVocabulary,
    patterns: Vec<Regex>,
    bpe: Bpe,
    vocab: HashMap<String, u32>,
    pub(crate) entries: Vec<DecodeEntry>,
}

impl Tokenizer {
    pub fn from_file(path: &Path) -> Result<Self, TokenizerError> {
        match std::fs::read(path) {
            Ok(bytes) => Self::from_json_bytes(&bytes),
            Err(source) => Err(TokenizerError::ReadFile {
                path: path.to_path_buf(),
                source,
            }),
        }
    }

    pub fn from_json_bytes(bytes: &[u8]) -> Result<Self, TokenizerError> {
        let file: RawTokenizerFile = match serde_json::from_slice(bytes) {
            Ok(file) => file,
            Err(error) => return Err(TokenizerError::Json(error)),
        };
        match require_no_truncation_or_padding(&file) {
            Ok(()) => {}
            Err(error) => return Err(error),
        }
        match require_identity_normalizer(file.normalizer.as_ref()) {
            Ok(()) => {}
            Err(error) => return Err(error),
        }
        let patterns = match parse_pre_tokenizer(file.pre_tokenizer.as_ref()) {
            Ok(patterns) => patterns,
            Err(error) => return Err(error),
        };
        match require_byte_level_post_processor(file.post_processor.as_ref()) {
            Ok(()) => {}
            Err(error) => return Err(error),
        }
        match require_byte_level_decoder(file.decoder.as_ref()) {
            Ok(()) => {}
            Err(error) => return Err(error),
        }
        match require_plain_bpe(&file.model) {
            Ok(()) => {}
            Err(error) => return Err(error),
        }
        let alphabet = ByteAlphabet::new();
        let bpe = match Bpe::new(&file.model, &alphabet) {
            Ok(bpe) => bpe,
            Err(error) => return Err(error),
        };
        let added = match AddedVocabulary::new(file.added_tokens) {
            Ok(added) => added,
            Err(error) => return Err(error),
        };
        let entries = match build_entries(&file.model.vocab, &added, &alphabet) {
            Ok(entries) => entries,
            Err(error) => return Err(error),
        };
        Ok(Self {
            added,
            patterns,
            bpe,
            vocab: file.model.vocab,
            entries,
        })
    }

    pub fn encode(&self, text: &str) -> Result<Vec<u32>, TokenizerError> {
        let mut ids = Vec::new();
        for piece in self.added.split(text) {
            match piece {
                Piece::Token(id) => ids.push(id),
                Piece::Text(inner) => match self.encode_ordinary(inner, &mut ids) {
                    Ok(()) => {}
                    Err(error) => return Err(error),
                },
            }
        }
        Ok(ids)
    }

    /// Encodes `text` as ordinary text only: added and special tokens are not
    /// matched, like `split_special_tokens=True` in `transformers`.
    pub fn encode_plain(&self, text: &str) -> Result<Vec<u32>, TokenizerError> {
        let mut ids = Vec::new();
        match self.encode_ordinary(text, &mut ids) {
            Ok(()) => Ok(ids),
            Err(error) => Err(error),
        }
    }

    /// Template segments match added tokens, content segments never do. Text
    /// between tokens is tokenised as one run across segment boundaries, so
    /// input without control-token text gets the ids [`Tokenizer::encode`]
    /// gives the joined string.
    pub fn encode_segments(&self, segments: &[PromptSegment]) -> Result<Vec<u32>, TokenizerError> {
        let mut ids = Vec::new();
        let mut run = String::new();
        for segment in segments {
            match segment {
                PromptSegment::Content(text) => run.push_str(text),
                PromptSegment::Boundary => {
                    match self.encode_ordinary(&run, &mut ids) {
                        Ok(()) => {}
                        Err(error) => return Err(error),
                    }
                    run.clear();
                }
                PromptSegment::Template(text) => {
                    for piece in self.added.split(text) {
                        match piece {
                            Piece::Text(inner) => run.push_str(inner),
                            Piece::Token(id) => {
                                match self.encode_ordinary(&run, &mut ids) {
                                    Ok(()) => {}
                                    Err(error) => return Err(error),
                                }
                                run.clear();
                                ids.push(id);
                            }
                        }
                    }
                }
            }
        }
        match self.encode_ordinary(&run, &mut ids) {
            Ok(()) => Ok(ids),
            Err(error) => Err(error),
        }
    }

    fn encode_ordinary(&self, text: &str, ids: &mut Vec<u32>) -> Result<(), TokenizerError> {
        let words = match pre_tokenize(&self.patterns, text) {
            Ok(words) => words,
            Err(error) => return Err(error),
        };
        for word in words {
            self.bpe.encode_word(word.as_bytes(), ids);
        }
        Ok(())
    }

    pub fn token_id(&self, token: &str) -> Option<u32> {
        match self.added.id_of(token) {
            Some(id) => Some(id),
            None => self.vocab.get(token).copied(),
        }
    }

    pub fn vocabulary_size(&self) -> usize {
        self.entries.len()
    }
}

fn build_entries(
    vocab: &HashMap<String, u32>,
    added: &AddedVocabulary,
    alphabet: &ByteAlphabet,
) -> Result<Vec<DecodeEntry>, TokenizerError> {
    // Ids must be dense, so the largest id is below the number of declarations.
    let declared = vocab.len().saturating_add(added.tokens().len());
    let largest = vocab
        .values()
        .copied()
        .chain(added.tokens().iter().map(|token| token.id))
        .max();
    let slot_count = match largest {
        Some(id) if (id as usize) < declared => (id as usize).saturating_add(1),
        Some(id) => return Err(TokenizerError::InvalidTokenIds { id }),
        None => 0,
    };
    let mut slots: Vec<Option<DecodeEntry>> = Vec::new();
    slots.resize_with(slot_count, || None);
    for (token, &id) in vocab {
        // Characters outside the byte alphabet carry no byte and are dropped,
        // as the Hugging Face byte-level decoder does.
        let bytes: Vec<u8> = token
            .chars()
            .filter_map(|character| alphabet.byte_of(character))
            .collect();
        let slot = &mut slots[id as usize];
        if slot.is_some() {
            return Err(TokenizerError::InvalidTokenIds { id });
        }
        *slot = Some(DecodeEntry::Bytes(bytes.into_boxed_slice()));
    }
    for token in added.tokens() {
        // An added token replaces a model token that shares its id.
        slots[token.id as usize] = Some(DecodeEntry::Added {
            text: token.content.clone(),
            special: token.special,
        });
    }
    let mut entries = Vec::with_capacity(slots.len());
    for (id, slot) in slots.into_iter().enumerate() {
        match slot {
            Some(entry) => entries.push(entry),
            None => {
                return Err(TokenizerError::InvalidTokenIds {
                    id: u32::try_from(id).unwrap_or(u32::MAX),
                });
            }
        }
    }
    Ok(entries)
}
