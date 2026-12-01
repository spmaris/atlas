use super::*;
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};

struct TempDir(PathBuf);

impl TempDir {
    fn new() -> TempDir {
        static COUNTER: AtomicUsize = AtomicUsize::new(0);
        let unique = COUNTER.fetch_add(1, Ordering::SeqCst);
        let path =
            std::env::temp_dir().join(format!("xtask-check-size-{}-{unique}", std::process::id()));
        fs::create_dir_all(&path).expect("create temp dir");
        TempDir(path)
    }

    fn write(&self, relative: &str, contents: &str) {
        let path = self.0.join(relative);
        fs::create_dir_all(path.parent().expect("parent")).expect("create parents");
        fs::write(path, contents).expect("write file");
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn measured(entries: &[(&str, usize)]) -> Vec<Measurement> {
    entries
        .iter()
        .map(|(path, lines)| Measurement {
            path: (*path).to_string(),
            lines: *lines,
        })
        .collect()
}

fn allowlist(entries: &[(&str, usize)]) -> Allowlist {
    entries
        .iter()
        .map(|(path, ceiling)| ((*path).to_string(), *ceiling))
        .collect()
}

fn violations(findings: &[Finding]) -> Vec<&Finding> {
    findings
        .iter()
        .filter(|finding| finding.severity == Severity::Violation)
        .collect()
}

#[test]
fn rule1_unlisted_file_over_cap_fails() {
    let findings = evaluate(&measured(&[("a.rs", 501)]), &allowlist(&[]));
    assert_eq!(findings.len(), 1);
    assert_eq!(findings[0].path, "a.rs");
    assert_eq!(findings[0].severity, Severity::Violation);
}

#[test]
fn rule1_file_at_cap_passes() {
    let findings = evaluate(&measured(&[("a.rs", 500)]), &allowlist(&[]));
    assert!(findings.is_empty());
}

#[test]
fn rule2_allowlisted_file_over_ceiling_fails() {
    let findings = evaluate(&measured(&[("a.rs", 701)]), &allowlist(&[("a.rs", 700)]));
    assert_eq!(violations(&findings).len(), 1);
    assert!(findings[0].message.contains("700"));
}

#[test]
fn rule3_missing_file_is_stale() {
    let findings = evaluate(&measured(&[]), &allowlist(&[("gone.rs", 900)]));
    assert_eq!(findings.len(), 1);
    assert_eq!(findings[0].path, "gone.rs");
    assert_eq!(findings[0].severity, Severity::Violation);
    assert!(findings[0].message.contains("remove"));
}

#[test]
fn rule3_file_now_at_or_under_cap_is_stale() {
    let findings = evaluate(&measured(&[("a.rs", 500)]), &allowlist(&[("a.rs", 900)]));
    assert_eq!(violations(&findings).len(), 1);
    assert!(findings[0].message.contains("remove"));
}

#[test]
fn rule3_excluded_test_file_is_stale() {
    let tree = TempDir::new();
    tree.write("crates/a/src/tests.rs", &"x\n".repeat(900));
    let scanned = scan(&tree.0, &["crates"]).expect("scan");
    let findings = evaluate(&scanned, &allowlist(&[("crates/a/src/tests.rs", 900)]));
    assert_eq!(violations(&findings).len(), 1);
    assert!(findings[0].message.contains("remove"));
}

#[test]
fn rule4_ceiling_at_or_under_cap_fails() {
    let findings = evaluate(&measured(&[("a.rs", 600)]), &allowlist(&[("a.rs", 500)]));
    assert!(
        violations(&findings)
            .iter()
            .any(|finding| finding.message.contains("meaningless"))
    );
}

#[test]
fn rule5_under_ceiling_but_over_cap_passes_with_note() {
    let findings = evaluate(&measured(&[("a.rs", 650)]), &allowlist(&[("a.rs", 700)]));
    assert_eq!(findings.len(), 1);
    assert_eq!(findings[0].severity, Severity::Note);
    assert!(findings[0].message.contains("650"));
    assert!(violations(&findings).is_empty());
}

#[test]
fn allowlisted_file_exactly_at_ceiling_is_clean() {
    let findings = evaluate(&measured(&[("a.rs", 700)]), &allowlist(&[("a.rs", 700)]));
    assert!(findings.is_empty());
}

#[test]
fn findings_are_sorted_by_path() {
    let findings = evaluate(
        &measured(&[("z.rs", 600), ("a.rs", 600), ("m.rs", 600)]),
        &allowlist(&[("b.rs", 900)]),
    );
    let paths: Vec<&str> = findings.iter().map(|f| f.path.as_str()).collect();
    assert_eq!(paths, ["a.rs", "b.rs", "m.rs", "z.rs"]);
}

#[test]
fn test_file_exclusion_forms() {
    assert!(is_test_file("crates/a/src/tests.rs"));
    assert!(is_test_file("crates/a/src/foo_tests.rs"));
    assert!(is_test_file("crates/a/src/tests/helpers.rs"));
    assert!(is_test_file("crates/a/src/x/tests/deep/helpers.rs"));
    assert!(!is_test_file("crates/a/src/contests.rs"));
    assert!(!is_test_file("crates/a/src/tests_helper.rs"));
    assert!(!is_test_file("crates/a/src/lib.rs"));
}

#[test]
fn scan_walks_src_recursively_and_skips_tests() {
    let tree = TempDir::new();
    tree.write("crates/a/src/lib.rs", "a\nb\nc\n");
    tree.write("crates/a/src/m/mod.rs", "a\n");
    tree.write("crates/a/src/tests.rs", "a\n");
    tree.write("crates/a/src/foo_tests.rs", "a\n");
    tree.write("crates/a/src/tests/x.rs", "a\n");
    tree.write("crates/a/src/notes.txt", "a\n");
    tree.write("crates/a/build.rs", "a\n");
    tree.write("crates/b/readme.md", "a\n");
    let scanned = scan(&tree.0, &["crates"]).expect("scan");
    assert_eq!(
        scanned,
        measured(&[("crates/a/src/lib.rs", 3), ("crates/a/src/m/mod.rs", 1)])
    );
}

#[test]
fn scan_missing_root_is_an_io_error() {
    let tree = TempDir::new();
    match scan(&tree.0, &["crates"]) {
        Err(CheckSizeError::Io { .. }) => {}
        other => panic!("expected io error, got {other:?}"),
    }
}

#[test]
fn count_lines_semantics() {
    assert_eq!(count_lines(b""), 0);
    assert_eq!(count_lines(b"a\n"), 1);
    assert_eq!(count_lines(b"a\nb\n"), 2);
    assert_eq!(count_lines(b"a\nb"), 2);
    assert_eq!(count_lines(b"\n"), 1);
    assert_eq!(count_lines(b"\n\n"), 2);
}

#[test]
fn parse_ignores_comments_and_blank_lines() {
    let parsed = parse_allowlist("# header\n\n  \na/b.rs 700\n\tc.rs\t  800  \n").expect("parse");
    assert_eq!(parsed, allowlist(&[("a/b.rs", 700), ("c.rs", 800)]));
}

#[test]
fn parse_malformed_line_names_line_number() {
    assert_eq!(
        parse_allowlist("# c\na.rs 700\nlonely\n"),
        Err(AllowlistError::Malformed { line: 3 })
    );
    assert_eq!(
        parse_allowlist("a.rs 700 extra\n"),
        Err(AllowlistError::Malformed { line: 1 })
    );
}

#[test]
fn parse_non_numeric_ceiling_is_an_error() {
    assert_eq!(
        parse_allowlist("\na.rs lots\n"),
        Err(AllowlistError::NonNumericCeiling {
            line: 2,
            text: "lots".to_string()
        })
    );
    assert!(parse_allowlist("a.rs -5\n").is_err());
}

#[test]
fn parse_duplicate_path_is_an_error() {
    assert_eq!(
        parse_allowlist("a.rs 700\nb.rs 700\na.rs 800\n"),
        Err(AllowlistError::DuplicatePath {
            line: 3,
            path: "a.rs".to_string()
        })
    );
}
