//! A rendered prompt split into template text, where control tokens are real,
//! and content text, where they are only characters.

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PromptSegment {
    /// Chat-template text; added and special tokens in it become their ids.
    Template(String),
    /// Message text supplied by a user, system prompt, or earlier reply.
    Content(String),
    /// Text on either side is tokenised apart, as an encoder that tokenises
    /// its pieces one by one does.
    Boundary,
}

impl PromptSegment {
    pub fn text(&self) -> &str {
        match self {
            PromptSegment::Template(text) | PromptSegment::Content(text) => text,
            PromptSegment::Boundary => "",
        }
    }
}

#[derive(Default)]
pub(crate) struct PromptBuilder {
    segments: Vec<PromptSegment>,
}

impl PromptBuilder {
    pub(crate) fn template(&mut self, text: &str) {
        if text.is_empty() {
            return;
        }
        if let Some(PromptSegment::Template(last)) = self.segments.last_mut() {
            last.push_str(text);
        } else {
            self.segments.push(PromptSegment::Template(text.to_owned()));
        }
    }

    pub(crate) fn content(&mut self, text: &str) {
        if text.is_empty() {
            return;
        }
        if let Some(PromptSegment::Content(last)) = self.segments.last_mut() {
            last.push_str(text);
        } else {
            self.segments.push(PromptSegment::Content(text.to_owned()));
        }
    }

    pub(crate) fn boundary(&mut self) {
        self.segments.push(PromptSegment::Boundary);
    }

    pub(crate) fn finish(self) -> Vec<PromptSegment> {
        self.segments
    }
}
