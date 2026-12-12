use std::{fs, path::Path};

use serde::Deserialize;

use crate::error::CliError;

const BUILTIN: &str = include_str!("../../../../benchmarks/prompts.txt");

#[derive(Debug)]
pub struct PromptSet {
    pub source: String,
    pub prompts: Vec<String>,
    /// Per prompt: tokenized as written instead of rendered as a chat turn.
    pub raw: Vec<bool>,
}

#[derive(Deserialize)]
#[serde(rename_all = "lowercase")]
enum Mode {
    Raw,
    Chat,
}

#[derive(Deserialize)]
struct Entry {
    mode: Mode,
    prompt: String,
}

/// One prompt per non-empty line; `#` lines are comments.
pub fn parse(text: &str) -> Vec<String> {
    text.lines()
        .map(str::trim)
        .filter(|line| !line.is_empty() && !line.starts_with('#'))
        .map(str::to_owned)
        .collect()
}

/// Reads the prompt file, or the built-in set when there is none. A set
/// without a prompt is refused.
pub fn load(path: Option<&Path>) -> Result<PromptSet, CliError> {
    let (source, text) = match path {
        Some(path) => match fs::read_to_string(path) {
            Ok(text) => (path.display().to_string(), text),
            Err(source) => {
                return Err(CliError::PromptFileRead {
                    path: path.to_path_buf(),
                    source,
                });
            }
        },
        None => ("builtin".to_owned(), BUILTIN.to_owned()),
    };
    let (prompts, raw) = match path {
        Some(path)
            if path
                .extension()
                .is_some_and(|extension| extension == "json") =>
        {
            let entries: Vec<Entry> =
                serde_json::from_str(&text).map_err(|source| CliError::PromptFileParse {
                    path: path.to_path_buf(),
                    source,
                })?;
            entries
                .into_iter()
                .map(|entry| (entry.prompt, matches!(entry.mode, Mode::Raw)))
                .unzip()
        }
        _ => {
            let prompts = parse(&text);
            let raw = vec![false; prompts.len()];
            (prompts, raw)
        }
    };
    if prompts.is_empty() {
        return Err(CliError::EmptyPromptSet {
            source_name: source,
        });
    }
    Ok(PromptSet {
        source,
        prompts,
        raw,
    })
}
