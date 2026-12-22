use std::{fs, path::Path};

use atlas_core::TokenId;

use crate::error::CliError;

/// The token ids of a draft vocabulary file: one decimal id per line, blank
/// lines and `#` lines ignored.
pub fn load(path: &Path) -> Result<Vec<TokenId>, CliError> {
    let text = match fs::read_to_string(path) {
        Ok(text) => text,
        Err(source) => {
            return Err(CliError::DraftVocabularyRead {
                path: path.to_path_buf(),
                source,
            });
        }
    };
    let mut tokens = Vec::new();
    for (index, line) in text.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        match line.parse::<u64>() {
            Ok(id) => tokens.push(TokenId::new(id)),
            Err(source) => {
                return Err(CliError::DraftVocabularyParse {
                    path: path.to_path_buf(),
                    line: index + 1,
                    source,
                });
            }
        }
    }
    Ok(tokens)
}
