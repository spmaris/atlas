use crate::{
    bench::prompts::{load, parse},
    chat::tests::support::ok,
    error::CliError,
};

#[test]
fn parsing_skips_blank_lines_and_comments_and_trims() {
    let text = "# comment\n\n  first prompt \r\n   \nsecond\n#another\n";
    assert_eq!(parse(text), ["first prompt", "second"]);
}

#[test]
fn the_builtin_set_has_six_prompts() {
    let set = ok(load(None));
    assert_eq!(set.source, "builtin");
    assert_eq!(set.prompts.len(), 6);
}

#[test]
fn a_file_is_read_and_an_empty_one_refused() {
    let directory = ok(tempfile::tempdir());
    let path = directory.path().join("prompts.txt");
    ok(std::fs::write(&path, "one\ntwo\n"));
    let set = ok(load(Some(&path)));
    assert_eq!(set.prompts, ["one", "two"]);
    ok(std::fs::write(&path, "# only a comment\n\n"));
    assert!(matches!(
        load(Some(&path)),
        Err(CliError::EmptyPromptSet { .. })
    ));
    assert!(matches!(
        load(Some(&directory.path().join("missing.txt"))),
        Err(CliError::PromptFileRead { .. })
    ));
}
