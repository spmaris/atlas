use atlas_tokenizer::DecodeStream;

use super::support::*;

fn collect_stream(tokenizer: &atlas_tokenizer::Tokenizer, ids: &[u32], skip: bool) -> Vec<String> {
    let mut stream = DecodeStream::new(tokenizer, skip);
    let mut parts = Vec::new();
    for &id in ids {
        parts.push(ok(stream.step(id)));
    }
    parts.push(stream.finish());
    parts
}

#[test]
fn split_multibyte_character_completes_on_last_byte() {
    let tokenizer = tiny();
    // U+1F600 is F0 9F 98 80.
    let parts = collect_stream(&tokenizer, &[0xF0, 0x9F, 0x98, 0x80, 97], false);
    assert_eq!(parts, ["", "", "", "\u{1f600}", "a", ""]);
}

#[test]
fn stream_emits_complete_text_and_keeps_unfinished_tail() {
    let tokenizer = tiny();
    let parts = collect_stream(&tokenizer, &[97, 0xC3, 0xA9, 0xC3], false);
    assert_eq!(parts, ["a", "", "\u{e9}", "", "\u{fffd}"]);
}

#[test]
fn invalid_bytes_become_replacement_without_waiting() {
    let tokenizer = tiny();
    let parts = collect_stream(&tokenizer, &[0xFF, 98], false);
    assert_eq!(parts, ["\u{fffd}", "b", ""]);
}

#[test]
fn added_token_flushes_pending_bytes_and_skipped_one_does_not() {
    let tokenizer = tiny();
    let emitted = collect_stream(&tokenizer, &[0xC3, SPECIAL, 0xA9], false);
    assert_eq!(emitted, ["", "\u{fffd}<s>", "\u{fffd}", ""]);
    let skipped = collect_stream(&tokenizer, &[0xC3, SPECIAL, 0xA9], true);
    assert_eq!(skipped, ["", "", "\u{e9}", ""]);
}

#[test]
fn stream_concatenation_equals_whole_decode() {
    let tokenizer = tiny();
    let sequences: [&[u32]; 6] = [
        &[],
        &[HELLO, 32, HELLO],
        &[0xF0, 0x9F, 0x98, 0x80, 0xF0, 0x9F],
        &[0xC3, PLAIN, 0xA9, SPECIAL, 0xE4, 0xBD, 0xA0],
        &[0xFF, 0xFE, 0xC3, 0x28, 97],
        &[SPECIAL, 0xE2, 0x82, SPECIAL_LONG, 0xAC, LSTRIP],
    ];
    for ids in sequences {
        for skip in [false, true] {
            let joined = collect_stream(&tokenizer, ids, skip).concat();
            assert_eq!(
                joined,
                ok(tokenizer.decode(ids, skip)),
                "{ids:?} skip={skip}"
            );
        }
    }
}

#[test]
fn stream_reports_unknown_id() {
    let tokenizer = tiny();
    let mut stream = DecodeStream::new(&tokenizer, false);
    assert!(stream.step(99_999).is_err());
}
