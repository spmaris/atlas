#![allow(
    clippy::question_mark,
    reason = "Atlas requires explicit match-based Result propagation at subsystem boundaries"
)]

mod cli;
mod error;

use std::process::ExitCode;

fn main() -> ExitCode {
    if let Err(error) = atlas_utils::logging::initialize("info") {
        atlas_utils::error_reporting::report(&error);
        return ExitCode::FAILURE;
    }
    match cli::parse_and_run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            atlas_utils::error_reporting::report(&error);
            ExitCode::FAILURE
        }
    }
}
