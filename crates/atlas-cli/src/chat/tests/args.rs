use std::num::NonZeroUsize;

use atlas_runtime::TokenSelection;
use clap::Parser;

use crate::{
    chat::args::{ChatBackend, ChatNumerics, arithmetic_of, resolved_summation},
    chat::tests::support::DRAFTING_CASES,
    cli::Cli,
    error::CliError,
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

fn selection(arguments: &[&str]) -> Result<TokenSelection, CliError> {
    let mut full = vec!["--checkpoint", "/m", "--backend", "cpu"];
    full.extend_from_slice(arguments);
    match parse(&full) {
        Ok(cli) => cli.chat_args().selection(),
        Err(error) => panic!("{error}"),
    }
}

#[test]
fn no_sampling_flag_is_greedy() {
    assert_eq!(selection(&[]).ok(), Some(TokenSelection::Greedy));
}

#[test]
fn any_sampling_flag_samples_with_temperature_one_and_seed_zero_by_default() {
    for flags in [
        &["--temperature", "1"][..],
        &["--top-k", "5"],
        &["--top-p", "0.9"],
    ] {
        match selection(flags) {
            Ok(TokenSelection::Sample(config)) => {
                assert_eq!(config.seed(), 0, "{flags:?}");
                if flags[0] != "--temperature" {
                    assert!(
                        (config.temperature() - 1.0).abs() < f32::EPSILON,
                        "{flags:?}"
                    );
                }
            }
            other => panic!("{flags:?}: {other:?}"),
        }
    }
}

#[test]
fn every_sampling_flag_is_read() {
    match selection(&[
        "--temperature",
        "0.7",
        "--top-k",
        "40",
        "--top-p",
        "0.95",
        "--seed",
        "9",
    ]) {
        Ok(TokenSelection::Sample(config)) => {
            assert!((config.temperature() - 0.7).abs() < f32::EPSILON);
            assert_eq!(config.top_k().map(NonZeroUsize::get), Some(40));
            assert_eq!(config.top_p(), Some(0.95));
            assert_eq!(config.seed(), 9);
        }
        other => panic!("{other:?}"),
    }
}

#[test]
fn a_seed_alone_and_invalid_sampling_values_are_refused() {
    assert!(matches!(
        selection(&["--seed", "3"]),
        Err(CliError::SeedWithoutSampling)
    ));
    assert!(matches!(
        selection(&["--temperature", "0"]),
        Err(CliError::Sampling(_))
    ));
    assert!(matches!(
        selection(&["--top-p", "1.5"]),
        Err(CliError::Sampling(_))
    ));
    // Zero top-k and a non-numeric seed never reach the selection.
    assert!(parse(&["--checkpoint", "/m", "--backend", "cpu", "--top-k", "0"]).is_err());
    assert!(parse(&["--checkpoint", "/m", "--backend", "cpu", "--seed", "x"]).is_err());
}

#[test]
fn parallel_sum_is_a_flag_that_defaults_off() {
    let base = ["--checkpoint", "/models/x", "--backend", "cpu"];
    let off = match parse(&base) {
        Ok(value) => value,
        Err(error) => panic!("{error}"),
    };
    assert!(!off.chat_args().parallel_sum);
    let mut flagged = base.to_vec();
    flagged.push("--parallel-sum");
    let on = match parse(&flagged) {
        Ok(value) => value,
        Err(error) => panic!("{error}"),
    };
    assert!(on.chat_args().parallel_sum);
}

#[test]
fn precise_is_a_flag_that_defaults_off() {
    let base = ["--checkpoint", "/models/x", "--backend", "cpu"];
    let off = match parse(&base) {
        Ok(value) => value,
        Err(error) => panic!("{error}"),
    };
    assert!(!off.chat_args().precise);
    let mut flagged = base.to_vec();
    flagged.push("--precise");
    let on = match parse(&flagged) {
        Ok(value) => value,
        Err(error) => panic!("{error}"),
    };
    assert!(on.chat_args().precise);
}

#[test]
fn fast_arithmetic_takes_the_parallel_order_only_for_packed_experts() {
    use atlas_core::{LinearArithmetic, Summation};

    for asked in [Summation::Sequential, Summation::Parallel] {
        for packed in [false, true] {
            assert_eq!(
                resolved_summation(arithmetic_of(true), asked, packed),
                asked
            );
        }
        assert_eq!(
            resolved_summation(arithmetic_of(false), asked, false),
            asked
        );
        assert_eq!(
            resolved_summation(arithmetic_of(false), asked, true),
            Summation::Parallel
        );
    }
    assert_eq!(arithmetic_of(false), LinearArithmetic::Fast);
    assert_eq!(arithmetic_of(true), LinearArithmetic::Precise);
}

#[test]
fn every_combination_of_drafting_options_selects_its_policy_and_depth() {
    for (flags, expected) in DRAFTING_CASES {
        let mut full = vec!["--checkpoint", "/m", "--backend", "cpu", "--mtp-draft"];
        full.extend(flags.split_whitespace());
        let drafting = match parse(&full) {
            Ok(cli) => cli.chat_args().drafting(),
            Err(error) => panic!("{flags}: {error}"),
        };
        match (drafting, expected) {
            (Ok(Some(drafting)), Some(expected)) => {
                assert_eq!(
                    (drafting.choice, drafting.policy.depth),
                    *expected,
                    "{flags}"
                );
            }
            (Err(CliError::DraftThresholdsWithAdaptive), None) => {}
            (other, _) => panic!("{flags}: {other:?}"),
        }
    }
}

#[test]
fn drafting_options_need_mtp_draft_and_thresholds_reach_the_policy() {
    let base = ["--checkpoint", "/m", "--backend", "cpu"];
    for flags in [
        "--draft-policy fixed",
        "--mtp-tau 0",
        "--mtp-depth 2",
        "--mtp-p-min 0.5",
    ] {
        let mut full = base.to_vec();
        full.extend(flags.split_whitespace());
        assert!(parse(&full).is_err(), "{flags}");
    }
    let drafting = |flags: &str| {
        let mut full = base.to_vec();
        full.extend(flags.split_whitespace());
        match parse(&full) {
            Ok(cli) => cli.chat_args().drafting().ok(),
            Err(error) => panic!("{flags}: {error}"),
        }
    };
    assert_eq!(drafting(""), Some(None));
    let policy = drafting("--mtp-draft --mtp-tau 0.25 --mtp-p-min 0.5")
        .flatten()
        .map(|d| (d.policy.tau.to_bits(), d.policy.p_min.to_bits()));
    assert_eq!(policy, Some((0.25_f32.to_bits(), 0.5_f32.to_bits())));
}
