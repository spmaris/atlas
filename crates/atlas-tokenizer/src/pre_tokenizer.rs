use fancy_regex::Regex;

use crate::error::TokenizerError;

/// `Isolated` keeps each match as its own piece and keeps the text between
/// matches as pieces too; empty pieces are dropped.
pub(crate) fn pre_tokenize<'a>(
    patterns: &[Regex],
    text: &'a str,
) -> Result<Vec<&'a str>, TokenizerError> {
    let mut pieces = vec![text];
    for pattern in patterns {
        let mut next = Vec::with_capacity(pieces.len());
        for piece in pieces {
            match isolate(pattern, piece, &mut next) {
                Ok(()) => {}
                Err(error) => return Err(error),
            }
        }
        pieces = next;
    }
    Ok(pieces)
}

fn isolate<'a>(
    pattern: &Regex,
    piece: &'a str,
    out: &mut Vec<&'a str>,
) -> Result<(), TokenizerError> {
    let mut previous = 0usize;
    for found in pattern.find_iter(piece) {
        let found = match found {
            Ok(found) => found,
            Err(error) => return Err(TokenizerError::PatternMatch(Box::new(error))),
        };
        if found.start() == found.end() {
            continue;
        }
        if previous < found.start() {
            out.push(&piece[previous..found.start()]);
        }
        out.push(&piece[found.start()..found.end()]);
        previous = found.end();
    }
    if previous < piece.len() {
        out.push(&piece[previous..]);
    }
    Ok(())
}
