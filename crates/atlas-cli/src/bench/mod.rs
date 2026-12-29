pub(crate) mod args;
pub(crate) mod compare;
mod draft_vocab;
mod mtp;
mod pair;
pub(crate) mod prompts;
pub(crate) mod report;
pub(crate) mod run;
mod sensors;
pub(crate) mod stats;
pub(crate) mod streams;
mod streams_alone;
mod streams_run;
#[cfg(test)]
mod tests;
mod transient;

use std::{fs, io::Write, path::Path};

pub use args::{BenchArgs, BenchCompareArgs};
use atlas_core::{LinearArithmetic, Summation};
use report::{Meta, Report, SCHEMA, Summary};

use crate::{
    chat::{
        args::{ChatNumerics, arithmetic_of, summation_of},
        build::{self, DeviceReport, Target},
    },
    error::CliError,
    model_family::ModelFamily,
};

fn numerics_name(numerics: ChatNumerics) -> &'static str {
    match numerics {
        ChatNumerics::F32 => "f32",
        ChatNumerics::Qat => "qat",
    }
}

fn summation_name(summation: Summation) -> &'static str {
    match summation {
        Summation::Sequential => "sequential",
        Summation::Parallel => "parallel",
    }
}

fn arithmetic_name(arithmetic: LinearArithmetic) -> &'static str {
    match arithmetic {
        LinearArithmetic::Precise => "precise",
        LinearArithmetic::Fast => "fast",
    }
}

pub(crate) fn emit(text: &str) -> Result<(), CliError> {
    let stdout = std::io::stdout();
    let mut output = stdout.lock();
    match output.write_all(text.as_bytes()) {
        Ok(()) => {}
        Err(source) => return Err(CliError::Output(source)),
    }
    match output.write_all(b"\n") {
        Ok(()) => Ok(()),
        Err(source) => Err(CliError::Output(source)),
    }
}

fn build_report(
    args: &BenchArgs,
    source: &str,
    device: &DeviceReport,
    [required_weight_load_ms, resident_weight_load_ms]: [f64; 2],
    resident_weight_bytes: u64,
    runs: Vec<report::Run>,
) -> Report {
    let summary = Summary::from_runs(&runs, args.warmup_tokens);
    Report {
        schema: SCHEMA,
        meta: Meta {
            atlas_version: env!("CARGO_PKG_VERSION").to_owned(),
            backend: device.backend.to_owned(),
            numerics: numerics_name(args.numerics).to_owned(),
            summation: summation_name(device.summation).to_owned(),
            arithmetic: arithmetic_name(device.arithmetic).to_owned(),
            device_name: device.name.clone(),
            device_memory_bytes: device.total_memory_bytes,
            max_new_tokens: args.max_new_tokens,
            repeats: args.repeats,
            warmup_tokens: args.warmup_tokens,
            prompt_source: source.to_owned(),
        },
        required_weight_load_ms,
        resident_weight_load_ms,
        resident_weight_bytes,
        logits_digests: !args.no_logits_digest,
        runs,
        summary,
    }
}

fn write_report(path: &Path, report: &Report) -> Result<(), CliError> {
    let text = match serde_json::to_string_pretty(report) {
        Ok(value) => value,
        Err(source) => return Err(CliError::ReportSerialize(source)),
    };
    match fs::write(path, text) {
        Ok(()) => Ok(()),
        Err(source) => Err(CliError::ReportWrite {
            path: path.to_path_buf(),
            source,
        }),
    }
}

pub fn run(args: &BenchArgs) -> Result<(), CliError> {
    args.check_host_attention_layers()?;
    if let Err(error) = transient::validate(
        args.transient_check,
        args.no_logits_digest,
        args.streams,
        args.pair_rows,
    ) {
        return Err(error);
    }
    let set = match prompts::load(args.prompts.as_deref()) {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    let family = match ModelFamily::detect(args.files()) {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    if family == ModelFamily::DeepSeekV41 && (args.streams > 1 || args.pair_rows) {
        return Err(CliError::BenchModeUnsupported {
            option: if args.pair_rows {
                "--pair-rows"
            } else {
                "--streams above 1"
            },
            family: family.description().name,
        });
    }
    let (tokenizer, stop_token) = match family.load_tokenizer(args.files()) {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    let context_rows = match family.context_rows(args.files(), args.context) {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    if args.streams > 1 || args.pair_rows || args.mtp_draft {
        return streams::run(args, &set, family, &tokenizer, stop_token, context_rows);
    }
    if set.raw.contains(&true) {
        return Err(CliError::RawPromptsUnsupported);
    }
    let mut settings = run::settings(args, stop_token);
    settings.context_rows = context_rows;
    settings.render = family.render_options();
    let target = Target {
        family,
        files: args.files(),
        tokenizer: &tokenizer,
        backend: args.backend,
        select: args.select,
        numerics: args.numerics,
        summation: summation_of(args.parallel_sum),
        arithmetic: arithmetic_of(args.precise),
        context_rows,
        reuse: false,
        parking_bytes: None,
        draft: None,
        host_layers: args.host_attention_layers,
    };
    let mut finished: Option<Report> = None;
    let driven = build::run_target(&target, &mut |generate, device, preload, resident| {
        let mut check = args
            .transient_check
            .then(|| transient::TransientCheck::new(device.total_memory_bytes));
        let outcome = run::run_prompts(
            &settings,
            &tokenizer,
            generate,
            &set.prompts,
            args.repeats,
            args.warmup_tokens,
            check.as_mut(),
        );
        if let Some(check) = &check {
            check.print_summary();
        }
        match outcome {
            Ok(runs) => {
                let required_weight_load_ms = stats::nanoseconds_to_ms(preload.elapsed_nanoseconds);
                let resident_weight_load_ms =
                    resident.map_or(0.0, |r| stats::nanoseconds_to_ms(r.elapsed_nanoseconds));
                let resident_weight_bytes = resident.map_or(0, |r| r.h2d_bytes);
                finished = Some(build_report(
                    args,
                    &set.source,
                    device,
                    [required_weight_load_ms, resident_weight_load_ms],
                    resident_weight_bytes,
                    runs,
                ));
                Ok(())
            }
            Err(error) => Err(error),
        }
    });
    if let Err(error) = driven {
        return Err(error);
    }
    let report = match finished {
        Some(value) => value,
        None => return Ok(()),
    };
    if let Err(error) = write_report(&args.output, &report) {
        return Err(error);
    }
    emit(&report::table(&report))
}

pub fn compare(args: &BenchCompareArgs) -> Result<(), CliError> {
    let base = match compare::read(&args.base) {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    let new = match compare::read(&args.new) {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    let comparison = match compare::compare(&base, &new) {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    if let Err(error) = emit(&comparison.text) {
        return Err(error);
    }
    if comparison.differing_runs.is_empty() {
        Ok(())
    } else {
        Err(CliError::TokensDiffer {
            runs: comparison.differing_runs,
        })
    }
}
