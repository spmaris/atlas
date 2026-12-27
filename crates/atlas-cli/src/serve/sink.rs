use atlas_runtime::GenerationControl;
use atlas_tokenizer::{DecodeStream, TOOL_CALL_END_TOKEN, TOOL_CALL_START_TOKEN, Tokenizer};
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

/// The control tokens a reply that is read for tool calls must not lose.
struct Tags {
    calls: [(Option<u32>, &'static str); 2],
    think_start: Option<u32>,
    think_end: Option<u32>,
}

/// Decodes generated tokens into text events for one job; a dropped
/// receiver stops the generation at the next prompt or generated token.
pub struct JobSink<'a> {
    events: UnboundedSender<Event>,
    tokenizer: &'a Tokenizer,
    decoder: DecodeStream<'a>,
    tags: Option<Tags>,
    /// Inside a think block, whose text goes out as reasoning.
    thinking: bool,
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
            tokenizer,
            decoder: DecodeStream::new(tokenizer, true),
            tags: None,
            thinking: false,
            stops: StopMatcher::new(stops),
            stop_token: u64::from(stop_token),
            first_token: None,
            state: SinkState::Running,
        }
    }

    /// Keeps the tool-call tags in the text and sends think blocks apart, for
    /// a reply that is read for tool calls.
    #[must_use]
    pub fn reading_calls(mut self, reading: bool) -> Self {
        let id = |text| self.tokenizer.token_id(text);
        self.tags = reading.then(|| Tags {
            calls: [TOOL_CALL_START_TOKEN, TOOL_CALL_END_TOKEN].map(|tag| (id(tag), tag)),
            think_start: id("<think>"),
            think_end: id("</think>"),
        });
        self
    }

    fn forward(&mut self, text: &str) -> GenerationControl {
        if self.thinking {
            if !text.is_empty() && self.events.send(Event::Reasoning(text.to_owned())).is_err() {
                self.state = SinkState::Cancelled;
                return GenerationControl::Stop;
            }
            return GenerationControl::Continue;
        }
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

    /// Sends everything decoded so far, ahead of a change between reasoning
    /// and reply text.
    fn cut(&mut self) -> GenerationControl {
        let tail = self.decoder.finish();
        let control = self.forward(&tail);
        if control != GenerationControl::Continue || self.thinking {
            return control;
        }
        let rest = self.stops.finish();
        if !rest.is_empty() && self.events.send(Event::Text(rest)).is_err() {
            self.state = SinkState::Cancelled;
            return GenerationControl::Stop;
        }
        GenerationControl::Continue
    }

    /// Handles a tag of a reply that is read for tool calls; `None` for any
    /// other token.
    fn tag(&mut self, id: u32) -> Option<GenerationControl> {
        let tags = self.tags.as_ref()?;
        let token = Some(id);
        if token == tags.think_start || token == tags.think_end {
            let thinking = token == tags.think_start;
            let control = self.cut();
            self.thinking = thinking;
            return Some(control);
        }
        let (_, text) = *tags.calls.iter().find(|(call, _)| *call == token)?;
        let tail = self.decoder.finish() + text;
        Some(self.forward(&tail))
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
        if let Some(control) = self.tag(id) {
            return control;
        }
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
