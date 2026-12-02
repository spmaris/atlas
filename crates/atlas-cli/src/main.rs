#![allow(
    clippy::question_mark,
    reason = "Atlas requires explicit match-based Result propagation at subsystem boundaries"
)]

mod chat;
mod cli;
mod error;
mod error_reporting;
mod logging;

use std::process::ExitCode;

fn main() -> ExitCode {
    if let Err(error) = logging::initialize("info") {
        error_reporting::report(&error);
        return ExitCode::FAILURE;
    }
    match cli::parse_and_run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            error_reporting::report(&error);
            ExitCode::FAILURE
        }
    }
}
