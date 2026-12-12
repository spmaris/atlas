/// The greedy choice of one row of logits.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum GreedyPick {
    /// The index of the largest value, the lowest among equal maxima.
    Token(u64),
    /// The lowest index holding a NaN or infinity, and that value's bits.
    NonFinite { index: usize, bits: u32 },
}

/// The pick of `row` on the host; `None` for an empty row.
pub fn pick_greedy(row: &[f32]) -> Option<GreedyPick> {
    let mut best: Option<(usize, f32)> = None;
    for (index, &value) in row.iter().enumerate() {
        if !value.is_finite() {
            return Some(GreedyPick::NonFinite {
                index,
                bits: value.to_bits(),
            });
        }
        // Strictly larger only, so the first of equal maxima (and of -0.0 and +0.0) stays.
        if best.is_none_or(|(_, top)| value > top) {
            best = Some((index, value));
        }
    }
    best.map(|(index, _)| GreedyPick::Token(index as u64))
}
