//! Matching follows Hugging Face: non-normalized tokens are split out first,
//! then normalized tokens are split out of the remaining text. Within one set
//! the leftmost match wins and the longest candidate wins at that position.
//! Each token's `single_word`, `lstrip` and `rstrip` flags are honoured.

use std::collections::HashMap;

use crate::{config::RawAddedToken, error::TokenizerError};

pub(crate) struct AddedToken {
    pub(crate) id: u32,
    pub(crate) content: String,
    pub(crate) single_word: bool,
    pub(crate) lstrip: bool,
    pub(crate) rstrip: bool,
    pub(crate) special: bool,
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Piece<'a> {
    Text(&'a str),
    Token(u32),
}

struct TrieNode {
    children: Vec<(u8, usize)>,
    token: Option<usize>,
}

struct TokenMatcher {
    nodes: Vec<TrieNode>,
    first_bytes: [bool; 256],
}

impl TokenMatcher {
    fn new(tokens: &[AddedToken], members: &[usize]) -> Self {
        let mut matcher = Self {
            nodes: vec![TrieNode {
                children: Vec::new(),
                token: None,
            }],
            first_bytes: [false; 256],
        };
        for &index in members {
            let content = tokens[index].content.as_bytes();
            let mut node = 0usize;
            for (depth, &byte) in content.iter().enumerate() {
                if depth == 0 {
                    matcher.first_bytes[usize::from(byte)] = true;
                }
                node = matcher.child_or_insert(node, byte);
            }
            matcher.nodes[node].token = Some(index);
        }
        matcher
    }

    fn child_or_insert(&mut self, node: usize, byte: u8) -> usize {
        for &(label, child) in &self.nodes[node].children {
            if label == byte {
                return child;
            }
        }
        let child = self.nodes.len();
        self.nodes.push(TrieNode {
            children: Vec::new(),
            token: None,
        });
        self.nodes[node].children.push((byte, child));
        child
    }

    fn longest_at(&self, text: &[u8], start: usize) -> Option<(usize, usize)> {
        let mut node = 0usize;
        let mut best = None;
        for (offset, &byte) in text[start..].iter().enumerate() {
            let next = self.nodes[node]
                .children
                .iter()
                .find(|(label, _)| *label == byte);
            match next {
                Some(&(_, child)) => node = child,
                None => break,
            }
            if let Some(token) = self.nodes[node].token {
                best = Some((token, offset.saturating_add(1)));
            }
        }
        best
    }
}

fn is_word_char(character: char) -> bool {
    character.is_alphanumeric() || character == '_'
}

pub(crate) struct AddedVocabulary {
    tokens: Vec<AddedToken>,
    by_content: HashMap<String, u32>,
    plain: TokenMatcher,
    normalized: TokenMatcher,
}

impl AddedVocabulary {
    pub(crate) fn new(raw: Vec<RawAddedToken>) -> Result<Self, TokenizerError> {
        let mut tokens = Vec::with_capacity(raw.len());
        let mut by_content = HashMap::with_capacity(raw.len());
        let mut plain_members = Vec::new();
        let mut normalized_members = Vec::new();
        for entry in raw {
            if by_content.insert(entry.content.clone(), entry.id).is_some() {
                return Err(TokenizerError::DuplicateAddedToken {
                    content: entry.content,
                });
            }
            if entry.normalized {
                normalized_members.push(tokens.len());
            } else {
                plain_members.push(tokens.len());
            }
            tokens.push(AddedToken {
                id: entry.id,
                content: entry.content,
                single_word: entry.single_word,
                lstrip: entry.lstrip,
                rstrip: entry.rstrip,
                special: entry.special,
            });
        }
        let plain = TokenMatcher::new(&tokens, &plain_members);
        let normalized = TokenMatcher::new(&tokens, &normalized_members);
        Ok(Self {
            tokens,
            by_content,
            plain,
            normalized,
        })
    }

    pub(crate) fn tokens(&self) -> &[AddedToken] {
        &self.tokens
    }

    pub(crate) fn id_of(&self, content: &str) -> Option<u32> {
        self.by_content.get(content).copied()
    }

    /// The normalizer is the identity, so the normalized set is matched on
    /// the same text as the plain set, after it.
    pub(crate) fn split<'a>(&self, text: &'a str) -> Vec<Piece<'a>> {
        let mut first = Vec::new();
        self.split_with(&self.plain, text, &mut first);
        let mut second = Vec::with_capacity(first.len());
        for piece in first {
            match piece {
                Piece::Text(inner) => self.split_with(&self.normalized, inner, &mut second),
                Piece::Token(id) => second.push(Piece::Token(id)),
            }
        }
        second
    }

    fn split_with<'a>(&self, matcher: &TokenMatcher, text: &'a str, out: &mut Vec<Piece<'a>>) {
        let bytes = text.as_bytes();
        let mut cursor = 0usize;
        let mut emitted = 0usize;
        while cursor < bytes.len() {
            if !matcher.first_bytes[usize::from(bytes[cursor])] {
                cursor = cursor.saturating_add(1);
                continue;
            }
            let (index, length) = match matcher.longest_at(bytes, cursor) {
                Some(found) => found,
                None => {
                    cursor = cursor.saturating_add(1);
                    continue;
                }
            };
            let token = &self.tokens[index];
            let mut start = cursor;
            let mut stop = cursor.saturating_add(length);
            cursor = stop;
            if token.single_word {
                let before = text[..start].chars().next_back();
                let after = text[stop..].chars().next();
                let word_before = before.is_some_and(is_word_char);
                let word_after = after.is_some_and(is_word_char);
                if word_before || word_after {
                    continue;
                }
            }
            if token.lstrip {
                let trimmed = text[..start].trim_end_matches(char::is_whitespace).len();
                start = trimmed.max(emitted);
            }
            if token.rstrip {
                let rest = &text[stop..];
                let skipped = rest
                    .len()
                    .saturating_sub(rest.trim_start_matches(char::is_whitespace).len());
                stop = stop.saturating_add(skipped);
                // The stripped whitespace belongs to this token; never match inside it.
                cursor = stop;
            }
            if emitted < start {
                out.push(Piece::Text(&text[emitted..start]));
            }
            out.push(Piece::Token(token.id));
            emitted = stop;
        }
        if emitted < bytes.len() {
            out.push(Piece::Text(&text[emitted..]));
        }
    }
}
