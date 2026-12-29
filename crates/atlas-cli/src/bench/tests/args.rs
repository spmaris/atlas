use clap::Parser;

use crate::{
    bench::args::BenchArgs,
    chat::{
        args::{ChatBackend, ChatNumerics},
        tests::support::DRAFTING_CASES,
    },
    error::CliError,
};

#[derive(Parser)]
struct Wrapper {
    #[command(flatten)]
    args: BenchArgs,
}

fn parse(arguments: &[&str]) -> Result<BenchArgs, clap::Error> {
    let mut full = vec!["bench"];
    full.extend_from_slice(arguments);
    Wrapper::try_parse_from(full).map(|wrapper| wrapper.args)
}

#[test]
fn defaults_are_ninety_six_tokens_one_repeat_and_forty_warmup_tokens() {
    let args = match parse(&[
        "--checkpoint",
        "/m",
        "--backend",
        "cpu",
        "--output",
        "/r.json",
    ]) {
        Ok(value) => value,
        Err(error) => panic!("{error}"),
    };
    assert_eq!(args.max_new_tokens, 96);
    assert_eq!((args.repeats, args.warmup_tokens, args.select), (1, 40, 0));
    assert_eq!(
        (args.backend, args.numerics),
        (ChatBackend::Cpu, ChatNumerics::F32)
    );
    assert!(args.prompts.is_none());
}

#[test]
fn the_output_is_required_and_zero_repeats_or_tokens_are_refused() {
    assert!(parse(&["--checkpoint", "/m", "--backend", "cpu"]).is_err());
    let base = ["--checkpoint", "/m", "--backend", "rocm", "--output", "/r"];
    for flag in ["--repeats", "--max-new-tokens"] {
        let mut arguments = base.to_vec();
        arguments.extend([flag, "0"]);
        assert!(parse(&arguments).is_err());
    }
}

#[test]
fn parallel_sum_is_off_unless_asked_for() {
    let base = [
        "--checkpoint",
        "/m",
        "--backend",
        "cpu",
        "--output",
        "/r.json",
    ];
    let off = match parse(&base) {
        Ok(value) => value,
        Err(error) => panic!("{error}"),
    };
    assert!(!off.parallel_sum);
    let mut flagged = base.to_vec();
    flagged.push("--parallel-sum");
    let on = match parse(&flagged) {
        Ok(value) => value,
        Err(error) => panic!("{error}"),
    };
    assert!(on.parallel_sum);
}

#[test]
fn precise_is_off_unless_asked_for() {
    let base = [
        "--checkpoint",
        "/m",
        "--backend",
        "cpu",
        "--output",
        "/r.json",
    ];
    let off = match parse(&base) {
        Ok(value) => value,
        Err(error) => panic!("{error}"),
    };
    assert!(!off.precise);
    let mut flagged = base.to_vec();
    flagged.push("--precise");
    let on = match parse(&flagged) {
        Ok(value) => value,
        Err(error) => panic!("{error}"),
    };
    assert!(on.precise);
}

#[test]
fn logits_digests_stay_on_unless_the_flag_skips_them() {
    let base = [
        "--checkpoint",
        "/m",
        "--backend",
        "cpu",
        "--output",
        "/r.json",
    ];
    let default = match parse(&base) {
        Ok(value) => value,
        Err(error) => panic!("{error}"),
    };
    assert!(!default.no_logits_digest);
    assert!(super::super::run::settings(&default, 1).logits_digests);
    let mut flagged = base.to_vec();
    flagged.push("--no-logits-digest");
    let skipped = match parse(&flagged) {
        Ok(value) => value,
        Err(error) => panic!("{error}"),
    };
    assert!(skipped.no_logits_digest);
    assert!(!super::super::run::settings(&skipped, 1).logits_digests);
}

#[test]
fn every_combination_of_drafting_options_selects_its_policy_and_depth() {
    for (flags, expected) in DRAFTING_CASES {
        let mut full = vec![
            "--checkpoint",
            "/m",
            "--backend",
            "cpu",
            "--output",
            "/r.json",
            "--mtp-draft",
        ];
        full.extend(flags.split_whitespace());
        let drafting = match parse(&full) {
            Ok(args) => args.drafting(),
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

/// The arguments of a ROCm run with three layers in host memory.
const HOST_LAYERS: [&str; 8] = [
    "--checkpoint",
    "/unused",
    "--backend",
    "rocm",
    "--output",
    "/unused.json",
    "--host-attention-layers",
    "3",
];

#[test]
fn host_attention_layers_are_taken_by_a_plain_rocm_run_only() {
    let plain = match parse(&HOST_LAYERS) {
        Ok(value) => value,
        Err(error) => panic!("{error}"),
    };
    assert_eq!(plain.host_attention_layers, Some(3));
    assert!(plain.check_host_attention_layers().is_ok());
    for (extra, needed) in [
        (&["--streams", "2"][..], "--streams 1"),
        (&["--mtp-draft"][..], "a run without --mtp-draft"),
        (&["--pair-rows"][..], "a run without --pair-rows"),
    ] {
        let arguments = [&HOST_LAYERS[..], extra].concat();
        let args = match parse(&arguments) {
            Ok(value) => value,
            Err(error) => panic!("{error}"),
        };
        // The run refuses before it reads anything.
        match crate::bench::run(&args) {
            Err(CliError::HostLayersOption(got)) => assert_eq!(got, needed),
            other => panic!("{extra:?}: expected the refusal, got {other:?}"),
        }
    }
    let mut cpu = HOST_LAYERS;
    cpu[3] = "cpu";
    let args = match parse(&cpu) {
        Ok(value) => value,
        Err(error) => panic!("{error}"),
    };
    assert!(matches!(
        crate::bench::run(&args),
        Err(CliError::HostLayersOption("--backend rocm"))
    ));
}

#[test]
fn the_help_does_not_show_host_attention_layers() {
    use clap::CommandFactory;
    let help = Wrapper::command().render_long_help().to_string();
    assert!(help.contains("--transient-check"));
    assert!(!help.contains("--host-attention-layers"));
}
