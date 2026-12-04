use std::{
    collections::VecDeque,
    io::{self, Write},
};

pub(super) const CAPACITY: usize = 1024 * 1024;

/// Whole lines in arrival order, bounded in bytes. When full, the oldest
/// lines are dropped and counted.
pub(super) struct LogBuffer {
    lines: VecDeque<Vec<u8>>,
    open: bool,
    bytes: usize,
    dropped: u64,
}

impl LogBuffer {
    pub(super) const fn new() -> Self {
        Self {
            lines: VecDeque::new(),
            open: false,
            bytes: 0,
            dropped: 0,
        }
    }

    /// Appends `bytes`, then drops the oldest lines until at most `capacity`
    /// bytes are held. A single line longer than `capacity` is dropped too.
    pub(super) fn push(&mut self, bytes: &[u8], capacity: usize) {
        for piece in bytes.split_inclusive(|byte| *byte == b'\n') {
            if self.open {
                if let Some(last) = self.lines.back_mut() {
                    last.extend_from_slice(piece);
                }
            } else {
                self.lines.push_back(piece.to_vec());
            }
            self.bytes = self.bytes.saturating_add(piece.len());
            self.open = piece.last() != Some(&b'\n');
        }
        while self.bytes > capacity {
            match self.lines.pop_front() {
                Some(line) => {
                    self.bytes = self.bytes.saturating_sub(line.len());
                    self.dropped = self.dropped.saturating_add(1);
                    if self.lines.is_empty() {
                        self.open = false;
                    }
                }
                None => break,
            }
        }
    }

    /// Writes every held line in order, then one line stating how many were
    /// dropped when any were, and empties the buffer.
    pub(super) fn drain_to(&mut self, output: &mut dyn Write) -> io::Result<()> {
        let lines = std::mem::take(&mut self.lines);
        let dropped = std::mem::take(&mut self.dropped);
        self.open = false;
        self.bytes = 0;
        for line in &lines {
            if let Err(error) = output.write_all(line) {
                return Err(error);
            }
        }
        if dropped > 0
            && let Err(error) = writeln!(
                output,
                "atlas-cli: {dropped} log lines were dropped while the terminal UI was active"
            )
        {
            return Err(error);
        }
        output.flush()
    }
}
