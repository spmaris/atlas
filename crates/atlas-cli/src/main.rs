#![allow(
    clippy::question_mark,
    reason = "Atlas requires explicit match-based Result propagation at subsystem boundaries"
)]

mod bench;
mod chat;
mod cli;
mod error;
mod error_reporting;
mod gguf_model;
mod logging;
mod model_family;
mod plan;
mod serve;

use std::process::ExitCode;

use logging::LogLevel;

fn main() -> ExitCode {
    let parsed = cli::parse_arguments();
    // Arguments that fail to parse have no command to resolve a level from, so
    // their error is reported at the default `info` level.
    let filter = match &parsed {
        Ok(Some(cli)) => cli.log_filter(),
        Ok(None) | Err(_) => LogLevel::Info.as_filter(),
    };
    if let Err(error) = logging::initialize(filter) {
        error_reporting::report(&error);
        return ExitCode::FAILURE;
    }
    let cli = match parsed {
        Ok(Some(value)) => value,
        Ok(None) => return ExitCode::SUCCESS,
        Err(error) => {
            error_reporting::report(&error);
            return ExitCode::FAILURE;
        }
    };
    match cli::run(cli) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            error_reporting::report(&error);
            ExitCode::FAILURE
        }
    }
}
