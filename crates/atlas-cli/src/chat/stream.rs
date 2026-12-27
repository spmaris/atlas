use std::{io::Write, time::Instant};

use atlas_runtime::{GenerationControl, GenerationObserver, GenerationStep};
use atlas_tokenizer::{DecodeStream, Tokenizer};

use crate::error::CliError;

pub trait TokenSink {
    fn accept(&mut self, token: u64) -> GenerationControl;

    fn poll(&mut self) -> GenerationControl {
        GenerationControl::Continue
    }
}

/// Feeds tokens to a [`DecodeStream`] and writes each completed piece,
/// flushed. A multi-byte character split across tokens is written once whole.
/// The stop token is never decoded or written.
pub struct TokenStream<'a> {
    decoder: DecodeStream<'a>,
    stop_token: u32,
    output: &'a mut dyn Write,
    reply: String,
    failure: Option<CliError>,
}

impl<'a> TokenStream<'a> {
    pub fn new(tokenizer: &'a Tokenizer, stop_token: u32, output: &'a mut dyn Write) -> Self {
        Self {
            decoder: DecodeStream::new(tokenizer, true),
            stop_token,
            output,
            reply: String::new(),
            failure: None,
        }
    }

    fn emit(&mut self, piece: &str) -> GenerationControl {
        // An empty piece still flushes: the output polls for an interrupt there.
        let written = match self.output.write_all(piece.as_bytes()) {
            Ok(()) => self.output.flush(),
            Err(source) => Err(source),
        };
        match written {
            Ok(()) => {
                self.reply.push_str(piece);
                GenerationControl::Continue
            }
            Err(source) => {
                self.failure = Some(CliError::Output(source));
                GenerationControl::Stop
            }
        }
    }

    pub fn finish(mut self) -> Result<String, CliError> {
        if let Some(error) = self.failure.take() {
            return Err(error);
        }
        let rest = self.decoder.finish();
        match self.emit(&rest) {
            GenerationControl::Continue => {}
            GenerationControl::Stop => {
                if let Some(error) = self.failure.take() {
                    return Err(error);
                }
            }
        }
        Ok(self.reply)
    }
}

/// After a failure the run is asked to stop and the failure is returned by
/// [`TokenStream::finish`].
impl TokenSink for TokenStream<'_> {
    fn poll(&mut self) -> GenerationControl {
        self.emit("")
    }

    fn accept(&mut self, token: u64) -> GenerationControl {
        let id = match u32::try_from(token) {
            Ok(value) => value,
            Err(_) => {
                self.failure = Some(CliError::TokenIdOutOfRange { id: token });
                return GenerationControl::Stop;
            }
        };
        if id == self.stop_token {
            return self.emit("");
        }
        match self.decoder.step(id) {
            Ok(piece) => self.emit(&piece),
            Err(source) => {
                self.failure = Some(CliError::Tokenizer(source));
                GenerationControl::Stop
            }
        }
    }
}

/// Hands generated tokens to a sink and asks it before and between prompt
/// layers whether to stop.
pub(super) struct SinkObserver<'a> {
    pub(super) sink: &'a mut dyn TokenSink,
    /// When the first and the latest generated token were reported.
    pub(super) window: Option<(Instant, Instant)>,
}

impl GenerationObserver for SinkObserver<'_> {
    fn generated(&mut self, step: &GenerationStep) -> GenerationControl {
        let now = Instant::now();
        self.window = Some((self.window.map_or(now, |(first, _)| first), now));
        self.sink.accept(step.selected_token().value())
    }

    fn prompt_token(&mut self, _position: u64) -> GenerationControl {
        self.sink.poll()
    }

    fn prompt_layer(&mut self) -> GenerationControl {
        self.sink.poll()
    }
}
