//! Which prompt rows the next read of a stream server takes.

/// Rows below which a chunk runs other kernels than a large one, whose fast
/// arithmetic rounds differently. Every read therefore has at least this many
/// rows, except one of prompts' short ends only: what a prompt's rows compute
/// does not depend on the prompts read beside it.
pub(super) const LARGE_CHUNK_ROWS: usize = 64;

/// Rows from which a chunk below `LARGE_CHUNK_ROWS` may run its linears on fast
/// kernels. Short ends are read together only on the same side of it.
pub(super) const FAST_LINEAR_ROWS: usize = 17;

/// Rows of one prompt below which a chunk may run its recurrence through the
/// kernel of single steps, which may round differently. A read therefore takes
/// at least this many of a prompt, except its short end.
pub(super) const MIN_PROMPT_ROWS: usize = 4;

/// A slot whose prompt is being read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Reader {
    pub(super) slot: usize,
    /// Rows already in the slot.
    pub(super) read: usize,
    /// Rows to read in all: the prompt but its last token.
    pub(super) total: usize,
}

impl Reader {
    /// The rows at the prompt's end that a server reading it alone in whole
    /// chunks of `chunk` rows would read as a chunk of fewer than
    /// `LARGE_CHUNK_ROWS`.
    fn short_end(self, chunk: usize) -> usize {
        match self.total % chunk {
            rows if rows < LARGE_CHUNK_ROWS => rows,
            _ => 0,
        }
    }

    /// Rows still to read before the short end.
    fn body(self, chunk: usize) -> usize {
        (self.total - self.short_end(chunk)).saturating_sub(self.read)
    }
}

/// The `(slot, rows)` of the next read, at most `room` rows (no fewer than
/// twice `LARGE_CHUNK_ROWS`), slots rising. `readers` come first come first
/// served, each with rows left; a later prompt only fills what the ones before
/// it leave. `chunk` is the server's whole prompt chunk, at least `room` rows.
/// Empty only without readers.
pub(super) fn next_read(readers: &[Reader], room: usize, chunk: usize) -> Vec<(usize, usize)> {
    match readers.first() {
        Some(first) if first.body(chunk) == 0 => {
            return short_ends(readers, first.total - first.read, chunk);
        }
        Some(_) => {}
        None => return Vec::new(),
    }
    let mut room = room;
    let mut reads = Vec::new();
    for reader in readers {
        let body = reader.body(chunk);
        // What stays behind must still fill a large chunk by itself.
        let rows = match body <= room {
            true => body,
            false => room.min(body.saturating_sub(LARGE_CHUNK_ROWS)),
        };
        if rows >= MIN_PROMPT_ROWS {
            reads.push((reader.slot, rows));
            room -= rows;
        }
    }
    reads.sort_unstable();
    reads
}

/// A read of short ends only: the first reader's, of `rows` rows, and those
/// after it that leave the chunk in the kind it has with any of them alone.
fn short_ends(readers: &[Reader], rows: usize, chunk: usize) -> Vec<(usize, usize)> {
    let kind = match rows < FAST_LINEAR_ROWS {
        true => 1..FAST_LINEAR_ROWS,
        false => FAST_LINEAR_ROWS..LARGE_CHUNK_ROWS,
    };
    let mut taken = 0;
    let mut reads = Vec::new();
    for reader in readers.iter().filter(|reader| reader.body(chunk) == 0) {
        let rows = reader.total - reader.read;
        if kind.contains(&rows) && kind.contains(&(taken + rows)) {
            reads.push((reader.slot, rows));
            taken += rows;
        }
    }
    reads.sort_unstable();
    reads
}
