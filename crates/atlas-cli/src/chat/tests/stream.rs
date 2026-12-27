use atlas_runtime::{GenerationControl, GenerationObserver};

use super::support::{STOP, ok, tokenizer};
use crate::chat::stream::{SinkObserver, TokenSink, TokenStream};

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

#[test]
fn an_interrupt_raised_while_a_token_decodes_to_nothing_stops_the_run() {
    struct Interrupting;
    impl std::io::Write for Interrupting {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            Ok(bytes.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Err(std::io::Error::new(
                std::io::ErrorKind::Interrupted,
                "chat interrupted",
            ))
        }
    }
    let tokenizer = tokenizer();
    let mut sink = Interrupting;
    let mut stream = TokenStream::new(&tokenizer, STOP, &mut sink);
    // The first byte of a multi-byte character completes no text yet.
    assert!(matches!(stream.accept(0xF0), GenerationControl::Stop));
    assert!(stream.finish().is_err());
}

#[test]
fn polling_between_prompt_tokens_writes_no_bytes() {
    struct Counting {
        written: usize,
        flushes: usize,
    }
    impl std::io::Write for Counting {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            self.written += bytes.len();
            Ok(bytes.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            self.flushes += 1;
            Ok(())
        }
    }
    let tokenizer = tokenizer();
    let mut sink = Counting {
        written: 0,
        flushes: 0,
    };
    {
        let mut stream = TokenStream::new(&tokenizer, STOP, &mut sink);
        assert!(matches!(stream.poll(), GenerationControl::Continue));
        assert!(matches!(stream.poll(), GenerationControl::Continue));
        assert_eq!(ok(stream.finish()), "");
    }
    assert_eq!(sink.written, 0);
    assert!(sink.flushes >= 2);
}

#[test]
fn an_interrupt_raised_while_polling_the_prompt_stops_the_run_and_fails_the_stream() {
    struct Interrupting;
    impl std::io::Write for Interrupting {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            Ok(bytes.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Err(std::io::Error::new(
                std::io::ErrorKind::Interrupted,
                "chat interrupted",
            ))
        }
    }
    let tokenizer = tokenizer();
    let mut sink = Interrupting;
    let mut stream = TokenStream::new(&tokenizer, STOP, &mut sink);
    assert!(matches!(stream.poll(), GenerationControl::Stop));
    assert!(stream.finish().is_err());
}

#[test]
fn a_sink_that_wants_to_stop_stops_a_prompt_between_layers() {
    struct Stopping;
    impl TokenSink for Stopping {
        fn accept(&mut self, _token: u64) -> GenerationControl {
            GenerationControl::Continue
        }
        fn poll(&mut self) -> GenerationControl {
            GenerationControl::Stop
        }
    }
    let mut sink = Stopping;
    let mut observer = SinkObserver {
        sink: &mut sink,
        window: None,
    };
    assert!(matches!(observer.prompt_layer(), GenerationControl::Stop));
}
