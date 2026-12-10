use super::support::*;

fn bytes(text: &str) -> Vec<u32> {
    text.bytes().map(u32::from).collect()
}

#[test]
fn merges_follow_rank_order() {
    let tokenizer = tiny();
    assert_eq!(ok(tokenizer.encode("hello")), vec![HELLO]);
    assert_eq!(ok(tokenizer.encode("hell")), vec![HELL]);
    assert_eq!(ok(tokenizer.encode("helo")), vec![HE, 108, 111]);
    assert_eq!(ok(tokenizer.encode("lll")), vec![LL, 108]);
    assert_eq!(ok(tokenizer.encode("")), Vec::<u32>::new());
}

#[test]
fn digits_are_isolated_in_groups_of_three() {
    let tokenizer = tiny();
    // "12345" splits into "123" and "45"; the pair "34" never forms.
    assert_eq!(ok(tokenizer.encode("12345")), vec![ONE_TWO, 51, 52, 53]);
    assert_eq!(ok(tokenizer.encode("1234")), vec![ONE_TWO, 51, 52]);
}

#[test]
fn whitespace_pattern_uses_lookahead() {
    let tokenizer = tiny();
    assert_eq!(ok(tokenizer.encode("a  b")), bytes("a  b"));
    assert_eq!(
        ok(tokenizer.encode("hello  hello")),
        vec![HELLO, 32, 32, HELLO]
    );
    assert_eq!(ok(tokenizer.encode("\u{e9}")), vec![0xC3, 0xA9]);
}

#[test]
fn added_tokens_split_before_pre_tokenisation() {
    let tokenizer = tiny();
    assert_eq!(ok(tokenizer.encode("<s>hello")), vec![SPECIAL, HELLO]);
    assert_eq!(
        ok(tokenizer.encode("hello<x>hello")),
        vec![HELLO, PLAIN, HELLO]
    );
    assert_eq!(ok(tokenizer.encode("<x><x>")), vec![PLAIN, PLAIN]);
    assert_eq!(ok(tokenizer.encode("<n>")), vec![NORMALIZED]);
    // The longest candidate wins at a position; otherwise the shorter one.
    assert_eq!(ok(tokenizer.encode("<s>x")), vec![SPECIAL_LONG]);
    assert_eq!(ok(tokenizer.encode("<s>y")), vec![SPECIAL, 121]);
    assert_eq!(ok(tokenizer.encode("<x")), bytes("<x"));
}

#[test]
fn lstrip_and_rstrip_consume_adjacent_whitespace() {
    let tokenizer = tiny();
    assert_eq!(ok(tokenizer.encode("a  <l>b")), vec![97, LSTRIP, 98]);
    assert_eq!(
        ok(tokenizer.encode("a<l>  b")),
        vec![97, LSTRIP, 32, 32, 98]
    );
    assert_eq!(ok(tokenizer.encode("a<r>  b")), vec![97, RSTRIP, 98]);
    assert_eq!(
        ok(tokenizer.encode("a  <r>b")),
        vec![97, 32, 32, RSTRIP, 98]
    );
    assert_eq!(ok(tokenizer.encode("a <x> b")), vec![97, 32, PLAIN, 32, 98]);
}

#[test]
fn single_word_token_needs_non_word_neighbours() {
    let tokenizer = tiny();
    assert_eq!(
        ok(tokenizer.encode("a <w> b")),
        vec![97, 32, SINGLE_WORD, 32, 98]
    );
    assert_eq!(ok(tokenizer.encode("<w>")), vec![SINGLE_WORD]);
    assert_eq!(ok(tokenizer.encode("a<w>b")), bytes("a<w>b"));
    assert_eq!(ok(tokenizer.encode("a<w> ")), bytes("a<w> "));
}

#[test]
fn ids_and_names_resolve() {
    let tokenizer = tiny();
    assert_eq!(tokenizer.vocabulary_size(), 269);
    assert_eq!(tokenizer.token_id("<s>"), Some(SPECIAL));
    assert_eq!(tokenizer.token_id("hello"), Some(HELLO));
    assert_eq!(tokenizer.token_id("missing"), None);
}

#[test]
fn decode_joins_bytes_and_handles_special_flags() {
    let tokenizer = tiny();
    assert_eq!(
        ok(tokenizer.decode(&[HELLO, 32, HELLO], false)),
        "hello hello"
    );
    assert_eq!(ok(tokenizer.decode(&[SPECIAL, HELLO], false)), "<s>hello");
    assert_eq!(ok(tokenizer.decode(&[SPECIAL, HELLO], true)), "hello");
    assert_eq!(ok(tokenizer.decode(&[PLAIN, HELLO], true)), "<x>hello");
    assert_eq!(ok(tokenizer.decode(&[0xC3], false)), "\u{fffd}");
    assert_eq!(ok(tokenizer.decode(&[0xC3, 0xA9], false)), "\u{e9}");
    assert_eq!(ok(tokenizer.decode(&[0xFF, 97], false)), "\u{fffd}a");
}

#[test]
fn decode_around_added_tokens_matches_hugging_face() {
    let tokenizer = tiny();
    // An emitted added token ends the pending bytes; a skipped one does not.
    assert_eq!(
        ok(tokenizer.decode(&[0xC3, PLAIN, 0xA9], false)),
        "\u{fffd}<x>\u{fffd}"
    );
    assert_eq!(ok(tokenizer.decode(&[0xC3, SPECIAL, 0xA9], true)), "\u{e9}");
    assert_eq!(
        ok(tokenizer.decode(&[0xC3, SPECIAL, 0xA9], false)),
        "\u{fffd}<s>\u{fffd}"
    );
}

#[test]
fn encode_then_decode_round_trips() {
    let tokenizer = tiny();
    for text in [
        "hello world",
        "  x\n\ty  ",
        "\u{e9}\u{4f60}\u{1f600}",
        "12345 <x> <s>hello",
        "",
    ] {
        let ids = ok(tokenizer.encode(text));
        assert_eq!(ok(tokenizer.decode(&ids, false)), text);
    }
}

#[test]
fn unknown_id_is_a_typed_error() {
    let tokenizer = tiny();
    match tokenizer.decode(&[HELLO, 269], false) {
        Err(atlas_tokenizer::TokenizerError::UnknownTokenId { id }) => assert_eq!(id, 269),
        other => panic!("expected UnknownTokenId, got {other:?}"),
    }
}

fn with_lo_token(ignore_merges: Option<bool>) -> atlas_tokenizer::Tokenizer {
    let mut definition = base_definition();
    // "lo" is in the vocabulary but no merge rule produces it.
    definition["model"]["vocab"]["lo"] = serde_json::json!(269);
    definition["model"]["ignore_merges"] = serde_json::json!(ignore_merges);
    build(&definition)
}

#[test]
fn ignore_merges_emits_whole_vocabulary_words_unmerged() {
    let off = with_lo_token(Some(false));
    let on = with_lo_token(Some(true));
    assert_eq!(ok(off.encode("lo")), vec![108, 111]);
    assert_eq!(ok(on.encode("lo")), vec![269]);
    assert_eq!(ok(with_lo_token(None).encode("lo")), vec![108, 111]);
}

#[test]
fn ignore_merges_falls_back_to_merging_other_words() {
    let on = with_lo_token(Some(true));
    // "hello" is in the vocabulary, "helo" is not and merges normally.
    assert_eq!(ok(on.encode("hello")), vec![HELLO]);
    assert_eq!(ok(on.encode("helo")), vec![HE, 108, 111]);
    assert_eq!(ok(on.encode("hello lo")), vec![HELLO, 32, 269]);
    // Matching is per pre-token: "lo" inside a longer word is not a whole word.
    assert_eq!(ok(on.encode("lol")), vec![108, 111, 108]);
}
