use clap::Parser;

use crate::{
    chat::args::{ChatBackend, ChatNumerics},
    cli::Cli,
};

fn parse(arguments: &[&str]) -> Result<Cli, clap::Error> {
    let mut full = vec!["atlas-cli", "chat"];
    full.extend_from_slice(arguments);
    Cli::try_parse_from(full)
}

#[test]
fn defaults_are_one_hundred_twenty_eight_tokens_ordinal_zero_and_f32() {
    let cli = match parse(&["--checkpoint", "/models/x", "--backend", "cpu"]) {
        Ok(value) => value,
        Err(error) => panic!("{error}"),
    };
    let args = cli.chat_args();
    assert_eq!(args.max_new_tokens, 128);
    assert_eq!(args.select, 0);
    assert_eq!(args.numerics, ChatNumerics::F32);
    assert_eq!(args.backend, ChatBackend::Cpu);
    assert!(args.prompt.is_none() && args.system.is_none());
}

#[test]
fn every_flag_is_read() {
    let cli = match parse(&[
        "--checkpoint",
        "/m",
        "--backend",
        "rocm",
        "--select",
        "1",
        "--max-new-tokens",
        "9",
        "--system",
        "terse",
        "--prompt",
        "hi",
        "--numerics",
        "qat",
    ]) {
        Ok(value) => value,
        Err(error) => panic!("{error}"),
    };
    let args = cli.chat_args();
    assert_eq!(args.select, 1);
    assert_eq!(args.max_new_tokens, 9);
    assert_eq!(args.system.as_deref(), Some("terse"));
    assert_eq!(args.prompt.as_deref(), Some("hi"));
    assert_eq!(args.numerics, ChatNumerics::Qat);
    assert_eq!(args.backend, ChatBackend::Rocm);
}

#[test]
fn zero_new_tokens_a_missing_checkpoint_and_a_missing_backend_are_refused() {
    assert!(
        parse(&[
            "--checkpoint",
            "/m",
            "--backend",
            "cpu",
            "--max-new-tokens",
            "0"
        ])
        .is_err()
    );
    assert!(parse(&["--backend", "cpu"]).is_err());
    assert!(parse(&["--checkpoint", "/m"]).is_err());
    assert!(parse(&["--checkpoint", "/m", "--backend", "all"]).is_err());
}
