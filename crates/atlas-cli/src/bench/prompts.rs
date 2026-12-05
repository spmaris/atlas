use std::{fs, path::Path};

use crate::error::CliError;

const BUILTIN: &str = include_str!("../../../../benchmarks/prompts.txt");

#[derive(Debug)]
pub struct PromptSet {
    pub source: String,
    pub prompts: Vec<String>,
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
    let prompts = parse(&text);
    if prompts.is_empty() {
        return Err(CliError::EmptyPromptSet {
            source_name: source,
        });
    }
    Ok(PromptSet { source, prompts })
}
