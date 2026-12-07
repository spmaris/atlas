//! Model tokens contribute raw bytes that are joined and converted to UTF-8
//! lossily, so a character split across tokens decodes correctly. An added
//! token that is emitted ends the pending bytes (lossily) and then appears
//! verbatim. A special token skipped with `skip_special` leaves the pending
//! bytes untouched, so bytes on both sides of it still join.

use crate::{
    error::TokenizerError,
    tokenizer::{DecodeEntry, Tokenizer},
};

impl Tokenizer {
    pub fn decode(&self, ids: &[u32], skip_special: bool) -> Result<String, TokenizerError> {
        let mut stream = DecodeStream::new(self, skip_special);
        let mut text = String::new();
        for &id in ids {
            match stream.step(id) {
                Ok(complete) => text.push_str(&complete),
                Err(error) => return Err(error),
            }
        }
        text.push_str(&stream.finish());
        Ok(text)
    }
}

pub struct DecodeStream<'a> {
    tokenizer: &'a Tokenizer,
    skip_special: bool,
    pending: Vec<u8>,
}

impl<'a> DecodeStream<'a> {
    pub fn new(tokenizer: &'a Tokenizer, skip_special: bool) -> Self {
        Self {
            tokenizer,
            skip_special,
            pending: Vec::new(),
        }
    }

    /// Trailing bytes of an unfinished character stay pending.
    pub fn step(&mut self, id: u32) -> Result<String, TokenizerError> {
        let entry = match self.tokenizer.entries.get(id as usize) {
            Some(entry) => entry,
            None => return Err(TokenizerError::UnknownTokenId { id }),
        };
        let mut out = String::new();
        match entry {
            DecodeEntry::Bytes(bytes) => {
                self.pending.extend_from_slice(bytes);
                self.drain_complete(&mut out);
            }
            DecodeEntry::Added { text, special } => {
                if !(*special && self.skip_special) {
                    out.push_str(&String::from_utf8_lossy(&self.pending));
                    self.pending.clear();
                    out.push_str(text);
                }
            }
        }
        Ok(out)
    }

    pub fn finish(&mut self) -> String {
        let text = String::from_utf8_lossy(&self.pending).into_owned();
        self.pending.clear();
        text
    }

    /// Moves every complete character out of `pending`. Bytes that can never
    /// form a character become U+FFFD; a possibly unfinished tail is kept.
    fn drain_complete(&mut self, out: &mut String) {
        loop {
            let (consumed, finished) = match std::str::from_utf8(&self.pending) {
                Ok(_) => (self.pending.len(), true),
                Err(error) => match error.error_len() {
                    Some(bad) => (error.valid_up_to().saturating_add(bad), false),
                    None => (error.valid_up_to(), true),
                },
            };
            out.push_str(&String::from_utf8_lossy(&self.pending[..consumed]));
            self.pending.drain(..consumed);
            if finished {
                return;
            }
        }
    }
}
