use ratatui::{
    Frame,
    layout::{Constraint, Layout, Position, Rect},
    style::{Color, Style},
    text::{Line, Span},
    widgets::{Block, Borders, Paragraph},
};

use crate::chat::session::TurnStats;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Speaker {
    User,
    Assistant,
    Error,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Entry {
    pub speaker: Speaker,
    pub text: String,
}

#[derive(Debug)]
pub struct View {
    backend: String,
    entries: Vec<Entry>,
    input: String,
    stats: Option<TurnStats>,
    error: Option<String>,
    busy: bool,
}

impl View {
    pub fn new(backend: &str) -> Self {
        Self {
            backend: backend.to_owned(),
            entries: Vec::new(),
            input: String::new(),
            stats: None,
            error: None,
            busy: false,
        }
    }

    pub fn type_char(&mut self, character: char) {
        self.input.push(character);
    }

    pub fn backspace(&mut self) {
        self.input.pop();
    }

    pub fn submit(&mut self) -> Option<String> {
        if self.input.trim().is_empty() {
            return None;
        }
        let text = std::mem::take(&mut self.input);
        self.entries.push(Entry {
            speaker: Speaker::User,
            text: text.clone(),
        });
        self.entries.push(Entry {
            speaker: Speaker::Assistant,
            text: String::new(),
        });
        self.error = None;
        self.busy = true;
        Some(text)
    }

    pub fn append_reply(&mut self, piece: &str) {
        if let Some(entry) = self.entries.last_mut() {
            entry.text.push_str(piece);
        }
    }

    pub fn finish_turn(&mut self, stats: TurnStats) {
        self.stats = Some(stats);
        self.busy = false;
    }

    pub fn fail_turn(&mut self, message: String) {
        self.entries.push(Entry {
            speaker: Speaker::Error,
            text: message.clone(),
        });
        self.error = Some(message);
        self.busy = false;
    }

    fn status_text(&self) -> String {
        let mut text = format!("backend={}", self.backend);
        if let Some(stats) = &self.stats {
            text.push_str(&format!(
                "  prompt_tokens={}  generated_tokens={}",
                stats.prompt_tokens, stats.generated_tokens
            ));
            if stats.reused_tokens > 0 {
                text.push_str(&format!("  reused={}", stats.reused_tokens));
            }
            if let Some(milliseconds) = stats.milliseconds_per_token() {
                text.push_str(&format!("  ms/token={milliseconds:.1}"));
            }
            text.push_str(&format!("  stop={:?}", stats.stop_reason));
        }
        if self.busy {
            text.push_str("  generating...");
        }
        text
    }

    pub fn render(&self, frame: &mut Frame<'_>) {
        let area = frame.area();
        let [transcript, input, status] = Layout::vertical([
            Constraint::Min(1),
            Constraint::Length(3),
            Constraint::Length(1),
        ])
        .areas(area);
        self.render_transcript(frame, transcript);
        self.render_input(frame, input);
        let line = match &self.error {
            Some(message) => Line::from(Span::styled(
                format!("error: {message}"),
                Style::default().fg(Color::Red),
            )),
            None => Line::from(self.status_text()),
        };
        frame.render_widget(Paragraph::new(line), status);
    }

    fn render_transcript(&self, frame: &mut Frame<'_>, area: Rect) {
        let block = Block::default().borders(Borders::ALL).title("atlas chat");
        let inner = block.inner(area);
        let mut lines: Vec<Line<'static>> = Vec::new();
        for entry in &self.entries {
            let (label, color) = match entry.speaker {
                Speaker::User => ("you> ", Color::Cyan),
                Speaker::Assistant => ("atlas> ", Color::Green),
                Speaker::Error => ("error> ", Color::Red),
            };
            let text = format!("{label}{}", entry.text);
            for row in wrap(&text, usize::from(inner.width)) {
                lines.push(Line::from(Span::styled(row, Style::default().fg(color))));
            }
        }
        // The newest rows stay visible: drop whatever scrolled off the top.
        let height = usize::from(inner.height);
        let skipped = lines.len().saturating_sub(height);
        let visible: Vec<Line<'static>> = lines.into_iter().skip(skipped).collect();
        frame.render_widget(Paragraph::new(visible).block(block), area);
    }

    fn render_input(&self, frame: &mut Frame<'_>, area: Rect) {
        let title = if self.busy {
            "generating... (Esc quits)"
        } else {
            "message (Enter sends, Esc quits)"
        };
        let block = Block::default().borders(Borders::ALL).title(title);
        let inner = block.inner(area);
        let width = usize::from(inner.width).saturating_sub(1);
        let characters: Vec<char> = self.input.chars().collect();
        let shown: String = characters
            .iter()
            .skip(characters.len().saturating_sub(width))
            .collect();
        let used = u16::try_from(shown.chars().count()).unwrap_or(inner.width);
        frame.render_widget(Paragraph::new(shown).block(block), area);
        frame.set_cursor_position(Position::new(inner.x.saturating_add(used), inner.y));
    }
}

fn wrap(text: &str, width: usize) -> Vec<String> {
    let width = width.max(1);
    let mut rows = Vec::new();
    for line in text.split('\n') {
        let characters: Vec<char> = line.chars().collect();
        if characters.is_empty() {
            rows.push(String::new());
            continue;
        }
        for chunk in characters.chunks(width) {
            rows.push(chunk.iter().collect());
        }
    }
    rows
}
