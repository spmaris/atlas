pub(crate) mod args;
pub(crate) mod build;
pub(crate) mod capacity;
pub(crate) mod conversation;
pub(crate) mod host_layers;
pub(crate) mod session;
pub(crate) mod stream;
pub(crate) mod stream_set;
#[cfg(test)]
pub(crate) mod tests;
pub(crate) mod token_classes;
pub(crate) mod tui;

use std::io::IsTerminal;

pub use args::ChatArgs;
use atlas_tokenizer::Tokenizer;
use session::{GenerateFn, Settings};

use crate::error::CliError;

pub fn run(args: &ChatArgs) -> Result<(), CliError> {
    build::run(args)
}

/// Picks the front end: `--prompt` and any non-terminal stream use the plain
/// line chat; an interactive terminal gets the full-screen interface.
fn drive(
    settings: &Settings,
    tokenizer: &Tokenizer,
    generate: &mut GenerateFn<'_>,
    backend: &str,
) -> Result<(), CliError> {
    let stdin = std::io::stdin();
    let stdout = std::io::stdout();
    if settings.prompt.is_none() && stdin.is_terminal() && stdout.is_terminal() {
        return tui::run(settings, tokenizer, generate, backend);
    }
    let mut input = stdin.lock();
    let mut output = stdout.lock();
    session::run_plain(settings, tokenizer, generate, &mut input, &mut output)
}
