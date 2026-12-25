use std::path::Path;

use atlas_testkit::{deepseek_v41_chat_fixture::chat_checkpoint, ok};
use clap::Parser;

use crate::{
    bench::{self, args::BenchArgs, report::Report},
    chat::{
        args::ChatNumerics,
        tests::v41::{cpu_memory, direct, mode, prompt, tokenizer},
    },
    error::CliError,
};

#[derive(Parser)]
struct Wrapper {
    #[command(flatten)]
    args: BenchArgs,
}

const PROMPTS: [&str; 2] = ["one", "Count to seven, please."];

/// Runs the command over `PROMPTS` and reads the report it writes.
fn run(root: &Path, extra: &[&str]) -> Result<Report, CliError> {
    let directory = ok(tempfile::tempdir());
    let prompts = directory.path().join("prompts.txt");
    let output = directory.path().join("report.json");
    ok(std::fs::write(&prompts, PROMPTS.join("\n")));
    let paths = [root, &prompts, &output].map(|path| path.to_string_lossy().into_owned());
    let mut full = vec!["bench", "--checkpoint", &paths[0], "--prompts", &paths[1]];
    full.extend(["--output", &paths[2], "--max-new-tokens", "10"]);
    full.extend_from_slice(extra);
    let args = match Wrapper::try_parse_from(full) {
        Ok(wrapper) => wrapper.args,
        Err(error) => panic!("{error}"),
    };
    match bench::run(&args) {
        Ok(()) => Ok(ok(serde_json::from_slice(&ok(std::fs::read(&output))))),
        Err(error) => Err(error),
    }
}

fn runs_equal_the_direct_runtime(
    root: &Path,
    backend: &str,
    direct_tokens: impl Fn(ChatNumerics, &str) -> Vec<u64>,
) {
    for (numerics, option) in [(ChatNumerics::F32, "f32"), (ChatNumerics::Qat, "qat")] {
        let options = ["--backend", backend, "--numerics", option, "--precise"];
        let report = ok(run(root, &options));
        assert_eq!(report.runs.len(), PROMPTS.len());
        for (one, text) in report.runs.iter().zip(PROMPTS) {
            assert_eq!(one.token_ids, direct_tokens(numerics, text), "{option}");
        }
    }
}

#[test]
fn v41_runs_equal_the_direct_runtime() {
    let tiny = chat_checkpoint();
    runs_equal_the_direct_runtime(tiny.root(), "cpu", |numerics, text| {
        let prompt = prompt(&tokenizer(&tiny), text);
        let steps = direct(&tiny, mode(numerics), cpu_memory(), prompt, 10);
        steps.iter().map(|step| step.0).collect()
    });
}

#[cfg(feature = "rocm")]
#[test]
#[ignore = "requires ROCm ordinal 0 and /dev/kfd"]
fn rocm_v41_runs_equal_the_direct_runtime() {
    use crate::chat::tests::v41::rocm_memory;

    let tiny = chat_checkpoint();
    runs_equal_the_direct_runtime(tiny.root(), "rocm", |numerics, text| {
        let prompt = prompt(&tokenizer(&tiny), text);
        let steps = direct(&tiny, mode(numerics), rocm_memory(), prompt, 10);
        steps.iter().map(|step| step.0).collect()
    });
}

#[test]
fn v41_streams_pairs_and_drafts_are_refused() {
    let tiny = chat_checkpoint();
    for (extra, expected) in [
        (
            ["--backend", "cpu", "--streams", "2"].as_slice(),
            "--streams above 1",
        ),
        (&["--backend", "cpu", "--pair-rows"], "--pair-rows"),
    ] {
        match run(tiny.root(), extra) {
            Err(CliError::BenchModeUnsupported { option, .. }) => assert_eq!(option, expected),
            other => panic!("unexpected {other:?}"),
        }
    }
    assert!(matches!(
        run(tiny.root(), &["--backend", "cpu", "--mtp-draft"]),
        Err(CliError::DraftUnavailable(_))
    ));
}
