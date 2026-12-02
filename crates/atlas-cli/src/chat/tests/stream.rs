use atlas_runtime::GenerationControl;

use super::support::{STOP, ok, tokenizer};
use crate::chat::stream::{TokenSink, TokenStream};

fn feed(ids: &[u32]) -> (Vec<Vec<u8>>, String) {
    struct Chunks(Vec<Vec<u8>>);
    impl std::io::Write for Chunks {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            self.0.push(bytes.to_vec());
            Ok(bytes.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    let tokenizer = tokenizer();
    let mut chunks = Chunks(Vec::new());
    let reply = {
        let mut stream = TokenStream::new(&tokenizer, STOP, &mut chunks);
        for id in ids {
            assert!(matches!(
                stream.accept(u64::from(*id)),
                GenerationControl::Continue
            ));
        }
        ok(stream.finish())
    };
    (chunks.0, reply)
}

#[test]
fn streamed_pieces_equal_the_decoded_tokens_for_split_multibyte_text() {
    // U+1F600 (F0 9F 98 80) split over four tokens, between two ASCII letters.
    let ids = [97, 0xF0, 0x9F, 0x98, 0x80, 98];
    let (chunks, reply) = feed(&ids);
    let written: Vec<u8> = chunks.concat();
    let expected = ok(tokenizer().decode(&ids, true));
    assert_eq!(ok(String::from_utf8(written)), expected);
    assert_eq!(reply, expected);
    assert!(
        chunks
            .iter()
            .all(|chunk| std::str::from_utf8(chunk).is_ok())
    );
    assert_eq!(chunks.len(), 3);
}

#[test]
fn the_stop_token_is_not_printed() {
    let (chunks, reply) = feed(&[104, 105, STOP]);
    assert_eq!(chunks.concat(), b"hi");
    assert_eq!(reply, "hi");
}

#[test]
fn an_id_beyond_32_bits_stops_the_run_and_fails_the_stream() {
    let tokenizer = tokenizer();
    let mut sink = Vec::new();
    let mut stream = TokenStream::new(&tokenizer, STOP, &mut sink);
    assert!(matches!(
        stream.accept(u64::from(u32::MAX) + 1),
        GenerationControl::Stop
    ));
    assert!(stream.finish().is_err());
}
