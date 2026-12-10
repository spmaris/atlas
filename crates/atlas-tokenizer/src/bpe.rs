use std::{cmp::Reverse, collections::BinaryHeap, collections::HashMap};

use crate::{
    byte_level::ByteAlphabet,
    config::{RawMerge, RawModel},
    error::TokenizerError,
};

type MergeEntry = (u32, u32);

pub(crate) struct Bpe {
    byte_ids: [u32; 256],
    merges: HashMap<(u32, u32), MergeEntry>,
    /// Vocabulary tokens by their bytes; filled only under `ignore_merges`.
    whole_words: HashMap<Box<[u8]>, u32>,
}

struct Symbol {
    id: u32,
    prev: Option<usize>,
    next: Option<usize>,
    alive: bool,
}

fn split_merge(merge: &RawMerge) -> Option<(&str, &str)> {
    match merge {
        RawMerge::Joined(text) => {
            let mut parts = text.split(' ');
            match (parts.next(), parts.next(), parts.next()) {
                (Some(left), Some(right), None) if !left.is_empty() && !right.is_empty() => {
                    Some((left, right))
                }
                _ => None,
            }
        }
        RawMerge::Pair(left, right) => Some((left, right)),
    }
}

impl Bpe {
    pub(crate) fn new(model: &RawModel, alphabet: &ByteAlphabet) -> Result<Self, TokenizerError> {
        let mut byte_ids = [0u32; 256];
        for byte in 0..=255u8 {
            let key = alphabet.char_of(byte).to_string();
            match model.vocab.get(&key) {
                Some(&id) => byte_ids[usize::from(byte)] = id,
                None => return Err(TokenizerError::MissingByteToken { byte }),
            }
        }
        let mut merges = HashMap::with_capacity(model.merges.len());
        for (index, merge) in model.merges.iter().enumerate() {
            let (left, right) = match split_merge(merge) {
                Some(parts) => parts,
                None => return Err(TokenizerError::MalformedMerge { index }),
            };
            let joined = format!("{left}{right}");
            let ids = (
                model.vocab.get(left),
                model.vocab.get(right),
                model.vocab.get(&joined),
            );
            match ids {
                (Some(&left_id), Some(&right_id), Some(&merged_id)) => {
                    // A later duplicate pair overrides an earlier one, as in Hugging Face.
                    let rank = u32::try_from(index).unwrap_or(u32::MAX);
                    merges.insert((left_id, right_id), (rank, merged_id));
                }
                (None, _, _) => {
                    return Err(TokenizerError::MergeTokenMissing {
                        index,
                        token: left.to_owned(),
                    });
                }
                (_, None, _) => {
                    return Err(TokenizerError::MergeTokenMissing {
                        index,
                        token: right.to_owned(),
                    });
                }
                (_, _, None) => {
                    return Err(TokenizerError::MergeTokenMissing {
                        index,
                        token: joined,
                    });
                }
            }
        }
        let mut whole_words = HashMap::new();
        if model.ignore_merges == Some(true) {
            whole_words.reserve(model.vocab.len());
            for (token, &id) in &model.vocab {
                let bytes: Option<Box<[u8]>> = token
                    .chars()
                    .map(|character| alphabet.byte_of(character))
                    .collect();
                if let Some(bytes) = bytes {
                    whole_words.insert(bytes, id);
                }
            }
        }
        Ok(Self {
            byte_ids,
            merges,
            whole_words,
        })
    }

    /// Merges are applied lowest rank first, leftmost first, using a heap over
    /// a linked list of symbols, so a long word costs O(n log n).
    ///
    /// Under `ignore_merges` a word that is itself a vocabulary token is emitted
    /// as that token without merging, as in Hugging Face.
    pub(crate) fn encode_word(&self, word: &[u8], out: &mut Vec<u32>) {
        if let Some(&id) = self.whole_words.get(word) {
            out.push(id);
            return;
        }
        let count = word.len();
        let mut symbols: Vec<Symbol> = word
            .iter()
            .enumerate()
            .map(|(index, &byte)| Symbol {
                id: self.byte_ids[usize::from(byte)],
                prev: index.checked_sub(1),
                next: index.checked_add(1).filter(|next| *next < count),
                alive: true,
            })
            .collect();
        let mut heap: BinaryHeap<Reverse<(u32, usize, u32)>> = BinaryHeap::new();
        for position in 0..count {
            self.push_candidate(&symbols, position, &mut heap);
        }
        while let Some(Reverse((_, position, merged_id))) = heap.pop() {
            if !symbols[position].alive {
                continue;
            }
            let next = match symbols[position].next {
                Some(next) => next,
                None => continue,
            };
            // Skip stale entries whose pair no longer exists.
            let current = self
                .merges
                .get(&(symbols[position].id, symbols[next].id))
                .map(|entry| entry.1);
            if current != Some(merged_id) {
                continue;
            }
            let after = symbols[next].next;
            symbols[position].id = merged_id;
            symbols[position].next = after;
            symbols[next].alive = false;
            if let Some(after) = after {
                symbols[after].prev = Some(position);
            }
            if let Some(before) = symbols[position].prev {
                self.push_candidate(&symbols, before, &mut heap);
            }
            self.push_candidate(&symbols, position, &mut heap);
        }
        let mut cursor = if count == 0 { None } else { Some(0usize) };
        while let Some(position) = cursor {
            out.push(symbols[position].id);
            cursor = symbols[position].next;
        }
    }

    fn push_candidate(
        &self,
        symbols: &[Symbol],
        position: usize,
        heap: &mut BinaryHeap<Reverse<(u32, usize, u32)>>,
    ) {
        let next = match symbols[position].next {
            Some(next) => next,
            None => return,
        };
        if let Some(&(rank, merged_id)) = self.merges.get(&(symbols[position].id, symbols[next].id))
        {
            heap.push(Reverse((rank, position, merged_id)));
        }
    }
}
