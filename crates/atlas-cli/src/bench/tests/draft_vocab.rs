use atlas_core::TokenId;

use crate::{bench::draft_vocab::load, chat::tests::support::ok, error::CliError};

#[test]
fn ids_are_read_one_per_line_and_other_text_is_refused() {
    let directory = ok(tempfile::tempdir());
    let path = directory.path().join("vocabulary.txt");
    ok(std::fs::write(&path, "# subset\n7\n\n 12 \n"));
    assert_eq!(ok(load(&path)), [TokenId::new(7), TokenId::new(12)]);
    ok(std::fs::write(&path, "7\nseven\n"));
    assert!(matches!(
        load(&path),
        Err(CliError::DraftVocabularyParse { line: 2, .. })
    ));
    assert!(matches!(
        load(&directory.path().join("missing.txt")),
        Err(CliError::DraftVocabularyRead { .. })
    ));
}
