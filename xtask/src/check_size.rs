use std::collections::BTreeMap;
use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

#[cfg(test)]
mod tests;

const MAX_LINES: usize = 500;

const SCAN_ROOTS: &[&str] = &["crates"];

const ALLOWLIST_PATH: &str = "xtask/size-allowlist.txt";

type Allowlist = BTreeMap<String, usize>;

#[derive(Debug, Clone, PartialEq, Eq)]
struct Measurement {
    path: String,
    lines: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Severity {
    Violation,
    Note,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct Finding {
    path: String,
    severity: Severity,
    message: String,
}

#[derive(Debug, PartialEq, Eq)]
enum AllowlistError {
    Malformed { line: usize },
    NonNumericCeiling { line: usize, text: String },
    DuplicatePath { line: usize, path: String },
}

impl fmt::Display for AllowlistError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            AllowlistError::Malformed { line } => {
                write!(
                    formatter,
                    "{ALLOWLIST_PATH}:{line}: expected `<path> <ceiling>`"
                )
            }
            AllowlistError::NonNumericCeiling { line, text } => {
                write!(
                    formatter,
                    "{ALLOWLIST_PATH}:{line}: ceiling `{text}` is not a number"
                )
            }
            AllowlistError::DuplicatePath { line, path } => {
                write!(
                    formatter,
                    "{ALLOWLIST_PATH}:{line}: duplicate entry for `{path}`"
                )
            }
        }
    }
}

#[derive(Debug)]
enum CheckSizeError {
    Io {
        path: PathBuf,
        source: std::io::Error,
    },
    NonUtf8Path {
        path: PathBuf,
    },
    WorkspaceRoot,
    Allowlist(AllowlistError),
}

impl fmt::Display for CheckSizeError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CheckSizeError::Io { path, source } => {
                write!(formatter, "{}: {source}", path.display())
            }
            CheckSizeError::NonUtf8Path { path } => {
                write!(formatter, "{}: path is not valid UTF-8", path.display())
            }
            CheckSizeError::WorkspaceRoot => {
                write!(
                    formatter,
                    "cannot derive workspace root from CARGO_MANIFEST_DIR"
                )
            }
            CheckSizeError::Allowlist(error) => write!(formatter, "{error}"),
        }
    }
}

impl std::error::Error for CheckSizeError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            CheckSizeError::Io { source, .. } => Some(source),
            CheckSizeError::Allowlist(error) => Some(error),
            CheckSizeError::NonUtf8Path { .. } | CheckSizeError::WorkspaceRoot => None,
        }
    }
}

impl std::error::Error for AllowlistError {}

/// Physical line count: `\n` terminators plus a final unterminated line, if any.
fn count_lines(contents: &[u8]) -> usize {
    let terminated = contents.iter().filter(|byte| **byte == b'\n').count();
    match contents.last() {
        Some(b'\n') | None => terminated,
        Some(_) => terminated + 1,
    }
}

/// True for `tests.rs`, `*_tests.rs`, and anything under a directory named `tests`.
fn is_test_file(relative_path: &str) -> bool {
    let mut components = relative_path.split('/').peekable();
    while let Some(component) = components.next() {
        if components.peek().is_none() {
            return component == "tests.rs" || component.ends_with("_tests.rs");
        }
        if component == "tests" {
            return true;
        }
    }
    false
}

fn parse_allowlist(text: &str) -> Result<Allowlist, AllowlistError> {
    let mut entries = Allowlist::new();
    for (index, raw) in text.lines().enumerate() {
        let line = index + 1;
        let trimmed = raw.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let fields: Vec<&str> = trimmed.split_whitespace().collect();
        let (path, ceiling_text) = match fields.as_slice() {
            [path, ceiling] => (*path, *ceiling),
            _ => return Err(AllowlistError::Malformed { line }),
        };
        let ceiling = match ceiling_text.parse::<usize>() {
            Ok(ceiling) => ceiling,
            Err(_) => {
                return Err(AllowlistError::NonNumericCeiling {
                    line,
                    text: ceiling_text.to_string(),
                });
            }
        };
        match entries.insert(path.to_string(), ceiling) {
            None => {}
            Some(_) => {
                return Err(AllowlistError::DuplicatePath {
                    line,
                    path: path.to_string(),
                });
            }
        }
    }
    Ok(entries)
}

fn violation(path: &str, message: String) -> Finding {
    Finding {
        path: path.to_string(),
        severity: Severity::Violation,
        message,
    }
}

fn evaluate(measured: &[Measurement], allowlist: &Allowlist) -> Vec<Finding> {
    let mut findings = Vec::new();
    for measurement in measured {
        if measurement.lines > MAX_LINES && !allowlist.contains_key(&measurement.path) {
            findings.push(violation(
                &measurement.path,
                format!(
                    "{} lines exceeds the {MAX_LINES}-line cap; split the file",
                    measurement.lines
                ),
            ));
        }
    }
    for (path, ceiling) in allowlist {
        let lines = match measured
            .iter()
            .find(|measurement| &measurement.path == path)
        {
            Some(measurement) => measurement.lines,
            None => {
                findings.push(violation(
                    path,
                    "allowlisted file is missing or excluded as a test file; remove the allowlist entry"
                        .to_string(),
                ));
                continue;
            }
        };
        if *ceiling <= MAX_LINES {
            findings.push(violation(
                path,
                format!("allowlist ceiling {ceiling} is at or under the {MAX_LINES}-line cap (meaningless entry); remove it"),
            ));
        }
        if lines <= MAX_LINES {
            findings.push(violation(
                path,
                format!("{lines} lines is within the {MAX_LINES}-line cap; remove the stale allowlist entry"),
            ));
        } else if lines > *ceiling {
            findings.push(violation(
                path,
                format!("{lines} lines exceeds its allowlist ceiling of {ceiling}; allowlisted files may not grow"),
            ));
        } else if lines < *ceiling {
            findings.push(Finding {
                path: path.clone(),
                severity: Severity::Note,
                message: format!(
                    "shrank to {lines} lines; lower the allowlist ceiling from {ceiling} to {lines}"
                ),
            });
        }
    }
    findings.sort_by(|left, right| {
        (&left.path, left.severity, &left.message).cmp(&(
            &right.path,
            right.severity,
            &right.message,
        ))
    });
    findings
}

fn io_error(path: &Path, source: std::io::Error) -> CheckSizeError {
    CheckSizeError::Io {
        path: path.to_path_buf(),
        source,
    }
}

fn collect_directory(
    absolute: &Path,
    relative: &str,
    out: &mut Vec<Measurement>,
) -> Result<(), CheckSizeError> {
    let entries = match fs::read_dir(absolute) {
        Ok(entries) => entries,
        Err(source) => return Err(io_error(absolute, source)),
    };
    for entry in entries {
        let entry = match entry {
            Ok(entry) => entry,
            Err(source) => return Err(io_error(absolute, source)),
        };
        let name = match entry.file_name().into_string() {
            Ok(name) => name,
            Err(_) => return Err(CheckSizeError::NonUtf8Path { path: entry.path() }),
        };
        let file_type = match entry.file_type() {
            Ok(file_type) => file_type,
            Err(source) => return Err(io_error(&entry.path(), source)),
        };
        let child_relative = format!("{relative}/{name}");
        if file_type.is_dir() {
            match collect_directory(&entry.path(), &child_relative, out) {
                Ok(()) => {}
                Err(error) => return Err(error),
            }
        } else if file_type.is_file() && name.ends_with(".rs") && !is_test_file(&child_relative) {
            let contents = match fs::read(entry.path()) {
                Ok(contents) => contents,
                Err(source) => return Err(io_error(&entry.path(), source)),
            };
            out.push(Measurement {
                path: child_relative,
                lines: count_lines(&contents),
            });
        }
    }
    Ok(())
}

fn scan(workspace_root: &Path, scan_roots: &[&str]) -> Result<Vec<Measurement>, CheckSizeError> {
    let mut measured = Vec::new();
    for scan_root in scan_roots {
        let root_path = workspace_root.join(scan_root);
        let children = match fs::read_dir(&root_path) {
            Ok(children) => children,
            Err(source) => return Err(io_error(&root_path, source)),
        };
        for child in children {
            let child = match child {
                Ok(child) => child,
                Err(source) => return Err(io_error(&root_path, source)),
            };
            let name = match child.file_name().into_string() {
                Ok(name) => name,
                Err(_) => return Err(CheckSizeError::NonUtf8Path { path: child.path() }),
            };
            let source_dir = child.path().join("src");
            if !source_dir.is_dir() {
                continue;
            }
            match collect_directory(
                &source_dir,
                &format!("{scan_root}/{name}/src"),
                &mut measured,
            ) {
                Ok(()) => {}
                Err(error) => return Err(error),
            }
        }
    }
    measured.sort_by(|left, right| left.path.cmp(&right.path));
    Ok(measured)
}

fn workspace_root() -> Result<PathBuf, CheckSizeError> {
    match Path::new(env!("CARGO_MANIFEST_DIR")).parent() {
        Some(root) => Ok(root.to_path_buf()),
        None => Err(CheckSizeError::WorkspaceRoot),
    }
}

fn load_allowlist(workspace_root: &Path) -> Result<Allowlist, CheckSizeError> {
    let path = workspace_root.join(ALLOWLIST_PATH);
    let text = match fs::read_to_string(&path) {
        Ok(text) => text,
        Err(source) => return Err(io_error(&path, source)),
    };
    match parse_allowlist(&text) {
        Ok(allowlist) => Ok(allowlist),
        Err(error) => Err(CheckSizeError::Allowlist(error)),
    }
}

fn check(workspace_root: &Path) -> Result<(usize, usize, Vec<Finding>), CheckSizeError> {
    match load_allowlist(workspace_root) {
        Err(error) => Err(error),
        Ok(allowlist) => match scan(workspace_root, SCAN_ROOTS) {
            Err(error) => Err(error),
            Ok(measured) => {
                let allowlisted_over_cap = measured
                    .iter()
                    .filter(|measurement| {
                        measurement.lines > MAX_LINES && allowlist.contains_key(&measurement.path)
                    })
                    .count();
                let findings = evaluate(&measured, &allowlist);
                Ok((measured.len(), allowlisted_over_cap, findings))
            }
        },
    }
}

pub fn run() -> ExitCode {
    let root = match workspace_root() {
        Ok(root) => root,
        Err(error) => {
            eprintln!("check-size: {error}");
            return ExitCode::from(1);
        }
    };
    let (scanned, allowlisted_over_cap, findings) = match check(&root) {
        Ok(result) => result,
        Err(error) => {
            eprintln!("check-size: {error}");
            return ExitCode::from(1);
        }
    };
    let mut violations = 0;
    for finding in &findings {
        match finding.severity {
            Severity::Violation => {
                violations += 1;
                eprintln!("{}: {}", finding.path, finding.message);
            }
            Severity::Note => println!("{}: note: {}", finding.path, finding.message),
        }
    }
    if violations > 0 {
        eprintln!("check-size: {violations} violation(s)");
        return ExitCode::from(1);
    }
    println!(
        "check-size: scanned {scanned} files, {allowlisted_over_cap} over cap (allowlisted), cap {MAX_LINES}"
    );
    ExitCode::SUCCESS
}
