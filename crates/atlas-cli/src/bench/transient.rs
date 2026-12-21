//! `bench --transient-check`: every repeat of a prompt is compared step by
//! step with the first repeat of the same prompt and route, to catch a rare
//! one-off difference. Nothing here changes the exit status.

use std::{collections::HashMap, fmt, path::PathBuf};

use super::sensors::{self, Sensors};
use crate::{chat::session::StepRecord, error::CliError};

/// What of a step must repeat exactly.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct StepFingerprint {
    pub selected_token: u64,
    pub selected_logit_bits: u32,
    pub logits_digest: Option<u64>,
}

impl StepFingerprint {
    pub fn of_record(step: &StepRecord) -> Self {
        Self {
            selected_token: step.token,
            selected_logit_bits: step.selected_logit_bits,
            logits_digest: step.logits_digest,
        }
    }

    /// The names of the fields that differ from `other`.
    fn differing_fields(&self, other: &Self) -> Vec<&'static str> {
        let mut names = Vec::new();
        if self.selected_token != other.selected_token {
            names.push("selected_token");
        }
        if self.selected_logit_bits != other.selected_logit_bits {
            names.push("selected_logit");
        }
        if self.logits_digest != other.logits_digest {
            names.push("logits_digest");
        }
        names
    }
}

impl fmt::Display for StepFingerprint {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            out,
            "(token={} logit_bits={:#010x} digest=",
            self.selected_token, self.selected_logit_bits
        )?;
        match self.logits_digest {
            Some(digest) => write!(out, "{digest:016x})"),
            None => write!(out, "none)"),
        }
    }
}

/// How a generation differs from its reference.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Deviation {
    pub first_step: usize,
    pub differing_steps: usize,
    /// Steps present in both generations.
    pub compared_steps: usize,
    pub want_len: usize,
    pub got_len: usize,
    /// Fields that differ at the first step; empty when only the lengths do.
    pub fields: Vec<&'static str>,
    pub want: Option<StepFingerprint>,
    pub got: Option<StepFingerprint>,
}

/// `None` when `got` equals `want` in every step and in length.
pub fn compare(want: &[StepFingerprint], got: &[StepFingerprint]) -> Option<Deviation> {
    let differing: Vec<usize> = want
        .iter()
        .zip(got)
        .enumerate()
        .filter(|(_, (a, b))| a != b)
        .map(|(index, _)| index)
        .collect();
    let compared_steps = want.len().min(got.len());
    let first_step = match differing.first() {
        Some(index) => *index,
        None if want.len() != got.len() => compared_steps,
        None => return None,
    };
    let want_step = want.get(first_step).copied();
    let got_step = got.get(first_step).copied();
    let fields = match (&want_step, &got_step) {
        (Some(a), Some(b)) => a.differing_fields(b),
        _ => Vec::new(),
    };
    Some(Deviation {
        first_step,
        differing_steps: differing.len(),
        compared_steps,
        want_len: want.len(),
        got_len: got.len(),
        fields,
        want: want_step,
        got: got_step,
    })
}

/// The `--transient-check` flag needs the logits digests and a single stream.
pub fn validate(
    transient_check: bool,
    no_logits_digest: bool,
    streams: u64,
    pair_rows: bool,
) -> Result<(), CliError> {
    if !transient_check {
        return Ok(());
    }
    if no_logits_digest {
        return Err(CliError::TransientCheckNeedsDigests);
    }
    if streams > 1 || pair_rows {
        return Err(CliError::TransientCheckUnavailable(
            "--streams 1 without --pair-rows",
        ));
    }
    Ok(())
}

pub struct TransientCheck {
    references: HashMap<(&'static str, usize), Vec<StepFingerprint>>,
    hwmon: Option<PathBuf>,
    checked: u64,
    differing: u64,
}

pub fn describe(
    (route, prompt, repeat): (&str, usize, u64),
    deviation: &Deviation,
    sensors: &Sensors,
) -> String {
    let shown = |step: &Option<StepFingerprint>| {
        step.map_or_else(|| "-".to_owned(), |step| step.to_string())
    };
    format!(
        "TRANSIENT route={route} prompt={prompt} repeat={repeat} first_step={} differing_steps={} of {} len_want={} len_got={} fields=[{}] want={} got={} {sensors}",
        deviation.first_step,
        deviation.differing_steps,
        deviation.compared_steps,
        deviation.want_len,
        deviation.got_len,
        deviation.fields.join("+"),
        shown(&deviation.want),
        shown(&deviation.got),
    )
}

impl TransientCheck {
    /// `device_memory_bytes` picks the card whose sensors are read.
    pub fn new(device_memory_bytes: u64) -> Self {
        Self {
            references: HashMap::new(),
            hwmon: sensors::locate(std::path::Path::new(sensors::DRM_ROOT), device_memory_bytes),
            checked: 0,
            differing: 0,
        }
    }

    /// Records the first generation of a prompt and route as its reference;
    /// compares every later one with it and counts it.
    pub fn observe(
        &mut self,
        route: &'static str,
        prompt: usize,
        steps: Vec<StepFingerprint>,
    ) -> Option<Deviation> {
        let Some(want) = self.references.get(&(route, prompt)) else {
            self.references.insert((route, prompt), steps);
            return None;
        };
        self.checked += 1;
        let deviation = compare(want, &steps);
        if deviation.is_some() {
            self.differing += 1;
        }
        deviation
    }

    /// Observes one finished generation and prints a line when it deviates.
    /// Call it after the generation's timing is closed.
    pub fn check(
        &mut self,
        route: &'static str,
        (prompt, repeat): (usize, u64),
        steps: Vec<StepFingerprint>,
    ) {
        let Some(deviation) = self.observe(route, prompt, steps) else {
            return;
        };
        let sensors = self.hwmon.as_deref().map(Sensors::read).unwrap_or_default();
        eprintln!(
            "{}",
            describe((route, prompt, repeat), &deviation, &sensors)
        );
    }

    pub fn summary_line(&self) -> String {
        format!(
            "TRANSIENT_SUMMARY generations_checked={} generations_differing={}",
            self.checked, self.differing
        )
    }

    pub fn print_summary(&self) {
        eprintln!("{}", self.summary_line());
    }
}
