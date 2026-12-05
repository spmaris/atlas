use std::{fs, path::Path};

use super::report::Report;
use crate::error::CliError;

#[derive(Debug)]
pub struct Comparison {
    pub text: String,
    pub differing_runs: Vec<usize>,
}

pub fn read(path: &Path) -> Result<Report, CliError> {
    let text = match fs::read_to_string(path) {
        Ok(value) => value,
        Err(source) => {
            return Err(CliError::ReportRead {
                path: path.to_path_buf(),
                source,
            });
        }
    };
    match serde_json::from_str(&text) {
        Ok(value) => Ok(value),
        Err(source) => Err(CliError::ReportParse {
            path: path.to_path_buf(),
            source,
        }),
    }
}

/// `base -> new (+delta, +percent%)`; the percentage is `n/a` for a zero base.
fn delta(base: Option<f64>, new: Option<f64>) -> String {
    match (base, new) {
        (Some(base), Some(new)) => {
            let percent = if base == 0.0 {
                "n/a".to_owned()
            } else {
                format!("{:+.1}%", (new - base) / base * 100.0)
            };
            format!("{base:.2} -> {new:.2} ({:+.2}, {percent})", new - base)
        }
        _ => "n/a".to_owned(),
    }
}

fn metrics(report: &Report, index: Option<usize>) -> [Option<f64>; 5] {
    match index {
        Some(index) => match report.runs.get(index) {
            Some(run) => {
                let warm = run.warm_token_latency_ms.as_ref();
                [
                    run.time_to_first_token_ms,
                    warm.map(|stats| stats.p50),
                    warm.map(|stats| stats.p90),
                    warm.map(|stats| stats.p99),
                    run.warm_tokens_per_second,
                ]
            }
            None => [None; 5],
        },
        None => {
            let warm = report.summary.warm_token_latency_ms.as_ref();
            [
                report.summary.mean_time_to_first_token_ms,
                warm.map(|stats| stats.p50),
                warm.map(|stats| stats.p90),
                warm.map(|stats| stats.p99),
                report.summary.warm_tokens_per_second,
            ]
        }
    }
}

const LABELS: [&str; 5] = [
    "time_to_first_token_ms",
    "warm_p50_ms",
    "warm_p90_ms",
    "warm_p99_ms",
    "warm_tokens_per_second",
];

fn section(text: &mut String, title: &str, base: &Report, new: &Report, index: Option<usize>) {
    text.push_str(title);
    text.push('\n');
    let base_values = metrics(base, index);
    let new_values = metrics(new, index);
    for (label, (base, new)) in LABELS.iter().zip(base_values.iter().zip(new_values.iter())) {
        text.push_str(&format!("  {label}: {}\n", delta(*base, *new)));
    }
}

/// Compares two reports. Refuses reports of different schema versions or run counts.
pub fn compare(base: &Report, new: &Report) -> Result<Comparison, CliError> {
    if base.schema != new.schema {
        return Err(CliError::ReportSchemaMismatch {
            base: base.schema,
            new: new.schema,
        });
    }
    if base.runs.len() != new.runs.len() {
        return Err(CliError::ReportRunCountMismatch {
            base: base.runs.len(),
            new: new.runs.len(),
        });
    }
    let mut text = String::new();
    for (index, base_run) in base.runs.iter().enumerate() {
        let title = format!(
            "run {index} (prompt {}, repeat {})",
            base_run.prompt_index, base_run.repeat
        );
        section(&mut text, &title, base, new, Some(index));
    }
    section(&mut text, "summary", base, new, None);
    let differing_runs: Vec<usize> = base
        .runs
        .iter()
        .zip(new.runs.iter())
        .enumerate()
        .filter(|(_, (base_run, new_run))| base_run.token_digest != new_run.token_digest)
        .map(|(index, _)| index)
        .collect();
    if differing_runs.is_empty() {
        text.push_str("SAME_TOKENS");
    } else {
        text.push_str(&format!("DIFFERENT_TOKENS: runs {differing_runs:?}"));
    }
    Ok(Comparison {
        text,
        differing_runs,
    })
}
