/// Finds stop strings in decoded text that arrives in pieces. Text that could
/// still grow into a stop string is held back until it cannot.
#[derive(Debug, Default)]
pub struct StopMatcher {
    stops: Vec<String>,
    pending: String,
}

impl StopMatcher {
    #[must_use]
    pub fn new(stops: Vec<String>) -> Self {
        Self {
            stops,
            pending: String::new(),
        }
    }

    /// Text safe to emit, and whether a stop string was reached. After a
    /// match the text from the stop string on is dropped.
    pub fn push(&mut self, text: &str) -> (String, bool) {
        self.pending.push_str(text);
        let found = self
            .stops
            .iter()
            .filter_map(|stop| self.pending.find(stop.as_str()))
            .min();
        if let Some(at) = found {
            let emitted = self.pending[..at].to_owned();
            self.pending.clear();
            return (emitted, true);
        }
        let split = self.pending.len() - self.held_back();
        let emitted = self.pending[..split].to_owned();
        self.pending.drain(..split);
        (emitted, false)
    }

    /// The text still held back, once no more arrives.
    pub fn finish(&mut self) -> String {
        std::mem::take(&mut self.pending)
    }

    fn held_back(&self) -> usize {
        let mut longest = 0;
        for stop in &self.stops {
            for length in (1..stop.len()).rev() {
                if length <= longest || length > self.pending.len() {
                    continue;
                }
                if stop.is_char_boundary(length) && self.pending.ends_with(&stop[..length]) {
                    longest = length;
                    break;
                }
            }
        }
        longest
    }
}
