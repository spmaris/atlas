use super::support::{report, run};
use crate::{
    bench::compare::{compare, read},
    chat::tests::support::ok,
    error::CliError,
};

#[test]
fn identical_reports_have_the_same_tokens() {
    let base = report(vec![run(0, &[1, 2, 3], 2), run(1, &[4, 5, 6], 2)]);
    let result = ok(compare(&base, &base.clone()));
    assert!(result.differing_runs.is_empty());
    assert!(result.text.ends_with("SAME_TOKENS"));
    assert!(
        result
            .text
            .contains("warm_p50_ms: 2.00 -> 2.00 (+0.00, +0.0%)")
    );
}

#[test]
fn a_slower_build_shows_positive_deltas() {
    let base = report(vec![run(0, &[1, 2, 3], 2)]);
    let new = report(vec![run(0, &[1, 2, 3], 3)]);
    let result = ok(compare(&base, &new));
    assert!(result.differing_runs.is_empty());
    assert!(
        result
            .text
            .contains("warm_p50_ms: 2.00 -> 3.00 (+1.00, +50.0%)")
    );
    assert!(result.text.contains("time_to_first_token_ms: 4.00 -> 5.00"));
    assert!(result.text.contains("summary"));
}

#[test]
fn different_tokens_are_listed_by_run_index() {
    let base = report(vec![
        run(0, &[1, 2], 2),
        run(1, &[3, 4], 2),
        run(2, &[5, 6], 2),
    ]);
    let new = report(vec![
        run(0, &[1, 2], 2),
        run(1, &[3, 9], 2),
        run(2, &[7, 6], 2),
    ]);
    let result = ok(compare(&base, &new));
    assert_eq!(result.differing_runs, [1, 2]);
    assert!(result.text.ends_with("DIFFERENT_TOKENS: runs [1, 2]"));
}

#[test]
fn mismatched_run_counts_and_schemas_are_refused() {
    let base = report(vec![run(0, &[1, 2], 2)]);
    let two = report(vec![run(0, &[1, 2], 2), run(1, &[1, 2], 2)]);
    assert!(matches!(
        compare(&base, &two),
        Err(CliError::ReportRunCountMismatch { base: 1, new: 2 })
    ));
    let mut other = base.clone();
    other.schema = 2;
    assert!(matches!(
        compare(&base, &other),
        Err(CliError::ReportSchemaMismatch { base: 1, new: 2 })
    ));
}

#[test]
fn reading_reports_reports_missing_and_malformed_files() {
    let directory = ok(tempfile::tempdir());
    let path = directory.path().join("report.json");
    assert!(matches!(read(&path), Err(CliError::ReportRead { .. })));
    ok(std::fs::write(&path, "{"));
    assert!(matches!(read(&path), Err(CliError::ReportParse { .. })));
    let original = report(vec![run(0, &[1], 1)]);
    ok(std::fs::write(&path, ok(serde_json::to_string(&original))));
    assert_eq!(ok(read(&path)), original);
}
