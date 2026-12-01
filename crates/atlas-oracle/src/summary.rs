//! Stage records, summaries (shape, l2, mean, max|x|, first four values and a
//! stable FNV-1a 64-bit hash of the f32 little-endian bytes) and optional
//! golden dumps. Summary statistics use f64 accumulation: they describe the
//! output and never feed back into the model computation.
use std::path::{Path, PathBuf};

use super::error::OracleError;
use super::model::ForwardOutput;

const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

#[derive(Debug, Clone)]
pub enum StageValue {
    Tensor {
        shape: Vec<usize>,
        values: Vec<f32>,
    },
    Routing {
        ids: Vec<usize>,
        scores: Vec<f32>,
        weights: Vec<f32>,
    },
    Token(u32),
}

#[derive(Debug, Clone)]
pub struct Stage {
    pub name: String,
    pub value: StageValue,
}

impl Stage {
    pub fn tensor(name: String, shape: Vec<usize>, values: Vec<f32>) -> Self {
        Self {
            name,
            value: StageValue::Tensor { shape, values },
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct StageSummary {
    pub name: String,
    pub shape: Vec<usize>,
    pub l2: f64,
    pub mean: f64,
    pub max_abs: f64,
    pub first: Vec<f32>,
    pub hash: u64,
    pub note: String,
}

pub fn fnv1a64_bytes(bytes: &[u8]) -> u64 {
    let mut hash = FNV_OFFSET;
    for byte in bytes {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(FNV_PRIME);
    }
    hash
}

pub fn fnv1a64(values: &[f32]) -> u64 {
    let mut hash = FNV_OFFSET;
    for value in values {
        for byte in value.to_le_bytes() {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(FNV_PRIME);
        }
    }
    hash
}

fn statistics(values: &[f32]) -> (f64, f64, f64) {
    let mut sum_squares = 0.0_f64;
    let mut sum = 0.0_f64;
    let mut max_abs = 0.0_f64;
    for value in values {
        let value = f64::from(*value);
        sum_squares += value * value;
        sum += value;
        max_abs = max_abs.max(value.abs());
    }
    let mean = if values.is_empty() {
        0.0
    } else {
        sum / values.len() as f64
    };
    (sum_squares.sqrt(), mean, max_abs)
}

pub fn summarize(stage: &Stage) -> StageSummary {
    match &stage.value {
        StageValue::Tensor { shape, values } => {
            let (l2, mean, max_abs) = statistics(values);
            StageSummary {
                name: stage.name.clone(),
                shape: shape.clone(),
                l2,
                mean,
                max_abs,
                first: values.iter().take(4).copied().collect(),
                hash: fnv1a64(values),
                note: String::new(),
            }
        }
        StageValue::Routing {
            ids,
            scores,
            weights,
        } => {
            let (l2, mean, max_abs) = statistics(weights);
            StageSummary {
                name: stage.name.clone(),
                shape: vec![ids.len()],
                l2,
                mean,
                max_abs,
                first: weights.iter().take(4).copied().collect(),
                hash: fnv1a64(weights),
                note: format!("ids={ids:?} scores_hash={:016x}", fnv1a64(scores)),
            }
        }
        StageValue::Token(token) => StageSummary {
            name: stage.name.clone(),
            shape: vec![1],
            l2: f64::from(*token),
            mean: f64::from(*token),
            max_abs: f64::from(*token),
            first: vec![*token as f32],
            hash: fnv1a64_bytes(&token.to_le_bytes()),
            note: format!("token={token}"),
        },
    }
}

fn shape_text(shape: &[usize]) -> String {
    shape
        .iter()
        .map(usize::to_string)
        .collect::<Vec<_>>()
        .join("x")
}

pub fn format_table(summaries: &[StageSummary]) -> String {
    let mut text = format!(
        "{:<28} {:>10} {:>12} {:>12} {:>12}  {:<44} {:>16}\n",
        "stage", "shape", "l2", "mean", "max|x|", "first4", "fnv1a64"
    );
    for s in summaries {
        let first = s
            .first
            .iter()
            .map(|v| format!("{v:.4e}"))
            .collect::<Vec<_>>()
            .join(",");
        text.push_str(&format!(
            "{:<28} {:>10} {:>12.5e} {:>12.5e} {:>12.5e}  {:<44} {:016x}",
            s.name,
            shape_text(&s.shape),
            s.l2,
            s.mean,
            s.max_abs,
            first,
            s.hash
        ));
        if !s.note.is_empty() {
            text.push(' ');
            text.push_str(&s.note);
        }
        text.push('\n');
    }
    text
}

fn io_error(operation: &'static str, error: &std::io::Error) -> OracleError {
    OracleError::io(operation, error)
}

/// Resolves the nearest existing ancestor and appends the not-yet-created
/// tail, so the path can be checked before it is created.
fn resolve(dir: &Path) -> Result<PathBuf, OracleError> {
    let absolute = if dir.is_absolute() {
        dir.to_path_buf()
    } else {
        match std::env::current_dir() {
            Ok(cwd) => cwd.join(dir),
            Err(error) => return Err(io_error("current dir", &error)),
        }
    };
    let mut existing = absolute.clone();
    let mut tail: Vec<std::ffi::OsString> = Vec::new();
    while !existing.exists() {
        match (existing.file_name(), existing.parent()) {
            (Some(name), Some(parent)) => {
                tail.push(name.to_os_string());
                existing = parent.to_path_buf();
            }
            _ => break,
        }
    }
    let mut resolved = match existing.canonicalize() {
        Ok(path) => path,
        Err(error) => return Err(io_error("resolve dump dir", &error)),
    };
    for name in tail.into_iter().rev() {
        resolved.push(name);
    }
    Ok(resolved)
}

fn ensure_outside_repository(dir: &Path) -> Result<PathBuf, OracleError> {
    let resolved = resolve(dir)?;
    for ancestor in resolved.ancestors() {
        if ancestor.join(".git").exists() {
            return Err(OracleError::DumpDirInsideRepository);
        }
    }
    Ok(resolved)
}

fn write_file(path: &Path, bytes: &[u8]) -> Result<(), OracleError> {
    match std::fs::write(path, bytes) {
        Ok(()) => Ok(()),
        Err(error) => Err(io_error("write dump file", &error)),
    }
}

fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// Writes every stage as raw little-endian f32 `.bin` plus `manifest.json`.
/// The directory must be caller-chosen and outside any git work tree.
pub fn dump(dir: &Path, output: &ForwardOutput) -> Result<(), OracleError> {
    let resolved = ensure_outside_repository(dir)?;
    if let Err(error) = std::fs::create_dir_all(&resolved) {
        return Err(io_error("create dump dir", &error));
    }
    let mut entries = Vec::new();
    for stage in &output.stages {
        let summary = summarize(stage);
        let mut entry = serde_json::json!({
            "name": stage.name,
            "shape": summary.shape,
            "l2": summary.l2,
            "mean": summary.mean,
            "max_abs": summary.max_abs,
            "fnv1a64": format!("{:016x}", summary.hash),
        });
        match &stage.value {
            StageValue::Tensor { values, .. } => {
                let file = format!("{}.bin", stage.name);
                write_file(&resolved.join(&file), &f32_bytes(values))?;
                entry["kind"] = serde_json::json!("tensor");
                entry["file"] = serde_json::json!(file);
            }
            StageValue::Routing {
                ids,
                scores,
                weights,
            } => {
                let scores_file = format!("{}_scores.bin", stage.name);
                let weights_file = format!("{}_weights.bin", stage.name);
                write_file(&resolved.join(&scores_file), &f32_bytes(scores))?;
                write_file(&resolved.join(&weights_file), &f32_bytes(weights))?;
                entry["kind"] = serde_json::json!("routing");
                entry["ids"] = serde_json::json!(ids);
                entry["scores_file"] = serde_json::json!(scores_file);
                entry["weights_file"] = serde_json::json!(weights_file);
            }
            StageValue::Token(token) => {
                entry["kind"] = serde_json::json!("token");
                entry["token"] = serde_json::json!(token);
            }
        }
        entries.push(entry);
    }
    let manifest = serde_json::json!({
        "numerics": format!("{:?}", output.numerics),
        "token": output.token,
        "layers": output.layers,
        "stages": entries,
    });
    write_file(
        &resolved.join("manifest.json"),
        manifest.to_string().as_bytes(),
    )
}
