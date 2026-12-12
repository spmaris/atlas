use atlas_runtime::GenerationControl;
use atlas_tokenizer::{DecodeStream, Tokenizer};
use tokio::sync::mpsc::UnboundedSender;

use super::{job::Event, stops::StopMatcher};
use crate::chat::stream::TokenSink;

#[derive(Debug, PartialEq, Eq)]
pub enum SinkState {
    Running,
    StopMatched,
    Cancelled,
    Failed(String),
}

/// Decodes generated tokens into text events for one job; a dropped
/// receiver stops the generation at the next prompt or generated token.
pub struct JobSink<'a> {
    events: UnboundedSender<Event>,
    decoder: DecodeStream<'a>,
    stops: StopMatcher,
    stop_token: u64,
    pub first_token: Option<std::time::Instant>,
    pub state: SinkState,
}

impl<'a> JobSink<'a> {
    pub fn new(
        events: &UnboundedSender<Event>,
        tokenizer: &'a Tokenizer,
        stop_token: u32,
        stops: Vec<String>,
    ) -> Self {
        Self {
            events: events.clone(),
            decoder: DecodeStream::new(tokenizer, true),
            stops: StopMatcher::new(stops),
            stop_token: u64::from(stop_token),
            first_token: None,
            state: SinkState::Running,
        }
    }

    fn forward(&mut self, text: &str) -> GenerationControl {
        let (emitted, matched) = self.stops.push(text);
        if !emitted.is_empty() && self.events.send(Event::Text(emitted)).is_err() {
            self.state = SinkState::Cancelled;
            return GenerationControl::Stop;
        }
        if matched {
            self.state = SinkState::StopMatched;
            return GenerationControl::Stop;
        }
        GenerationControl::Continue
    }

    /// Emits the text the decoder and the stop matcher still hold.
    pub fn flush(&mut self) {
        if self.state != SinkState::Running {
            return;
        }
        let tail = self.decoder.finish();
        if !tail.is_empty() && self.forward(&tail) != GenerationControl::Continue {
            return;
        }
        let rest = self.stops.finish();
        if !rest.is_empty() && self.events.send(Event::Text(rest)).is_err() {
            self.state = SinkState::Cancelled;
        }
    }
}

impl TokenSink for JobSink<'_> {
    fn accept(&mut self, token: u64) -> GenerationControl {
        if self.first_token.is_none() {
            self.first_token = Some(std::time::Instant::now());
        }
        if self.events.is_closed() {
            self.state = SinkState::Cancelled;
            return GenerationControl::Stop;
        }
        if token == self.stop_token {
            return GenerationControl::Continue;
        }
        let Ok(id) = u32::try_from(token) else {
            self.state = SinkState::Failed(format!("generated token id {token} is out of range"));
            return GenerationControl::Stop;
        };
        match self.decoder.step(id) {
            Ok(text) => self.forward(&text),
            Err(error) => {
                self.state = SinkState::Failed(format!("decoding failed: {error}"));
                GenerationControl::Stop
            }
        }
    }

    fn poll(&mut self) -> GenerationControl {
        if self.events.is_closed() {
            self.state = SinkState::Cancelled;
            return GenerationControl::Stop;
        }
        GenerationControl::Continue
    }
}
