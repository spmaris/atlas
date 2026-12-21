//! The adaptive draft policy: how many rows to draft in one walk, chosen
//! from the head's confidence in each proposal so that the expected tokens
//! committed per unit of time is as large as it can be.
//!
//! Only the number of drafted rows changes, never a token the trunk emits.
//! Everything here is host arithmetic on token and confidence outcomes and on
//! fixed cost ratios; no timer is read, so a run decides the same way each
//! time it is repeated.

/// Confidence bins; `EDGES` are the upper bounds of all but the last.
const BINS: usize = 8;
const EDGES: [f32; BINS - 1] = [0.3, 0.5, 0.7, 0.85, 0.95, 0.98, 0.995];
/// The most rows one walk drafts.
const DEPTH: usize = crate::MAX_DRAFT_DEPTH as usize;

/// The cost of a walk in units of the trunk walk of one row (with its pick).
/// Measured on the stock Qwen4-35B-A3B q4d8 checkpoint, one RX 7900 XTX,
/// digests off, from the median round parts at 1 to 4 rows: walks of 8.48,
/// 10.71, 12.35 and 14.03 ms, head calls of 1.25, 1.35, 1.52 and 1.72 ms on
/// 1 to 4 emitted rows, a chained head call of 1.28 ms with its tail saves,
/// and 0.40 ms to undo a rejected walk.
const WALK: [f64; DEPTH + 2] = [1.0, 1.0, 1.263, 1.457, 1.656];
const HEAD: [f64; DEPTH + 2] = [0.148, 0.148, 0.159, 0.180, 0.203];
const CHAIN: f64 = 0.150;
const REJECT: f64 = 0.047;

/// How strongly the prior counts against the run's own outcomes, in
/// observations per table cell.
const ACC_WEIGHT: f64 = 4.0;
const NEXT_WEIGHT: f64 = 8.0;
/// The prior's committed tokens per unit of cost, and how many units of cost
/// it counts for.
const RATE: f64 = 1.41;
const RATE_WEIGHT: f64 = 10.0;

/// P(proposal at depth k is the trunk's pick | the proposals before it are,
/// and its confidence is in bin b). Measured over 1654 head proposals of the
/// six benchmark prompts (`benchmarks/prompts.txt`, 400 new tokens each, one
/// walk per emitted token so the head proposes at every position), smoothed
/// toward each depth's mean and made non-decreasing in the bin.
const ACC: [[f64; BINS]; DEPTH] = [
    [0.314, 0.401, 0.603, 0.747, 0.868, 0.946, 0.968, 0.993],
    [0.319, 0.319, 0.494, 0.657, 0.683, 0.888, 0.927, 0.979],
    [0.157, 0.329, 0.404, 0.566, 0.691, 0.824, 0.842, 0.955],
];
/// P(confidence bin of the proposal at depth k + 1 | the bin at depth k), the
/// same measurement.
const NEXT: [[[f64; BINS]; BINS]; DEPTH - 1] = [
    [
        [0.048, 0.190, 0.238, 0.095, 0.048, 0.095, 0.143, 0.143],
        [0.016, 0.172, 0.230, 0.098, 0.115, 0.098, 0.066, 0.205],
        [0.024, 0.126, 0.184, 0.130, 0.121, 0.087, 0.101, 0.227],
        [0.019, 0.118, 0.130, 0.143, 0.112, 0.062, 0.155, 0.261],
        [0.030, 0.090, 0.186, 0.096, 0.120, 0.060, 0.084, 0.335],
        [0.041, 0.092, 0.122, 0.102, 0.112, 0.082, 0.112, 0.337],
        [0.015, 0.109, 0.088, 0.124, 0.153, 0.080, 0.095, 0.336],
        [0.011, 0.039, 0.092, 0.077, 0.079, 0.062, 0.039, 0.600],
    ],
    [
        [0.167, 0.267, 0.200, 0.067, 0.067, 0.067, 0.100, 0.067],
        [0.014, 0.138, 0.188, 0.101, 0.174, 0.080, 0.109, 0.196],
        [0.047, 0.131, 0.182, 0.112, 0.136, 0.098, 0.051, 0.243],
        [0.037, 0.049, 0.189, 0.122, 0.146, 0.116, 0.067, 0.274],
        [0.024, 0.143, 0.173, 0.119, 0.119, 0.095, 0.054, 0.274],
        [0.009, 0.077, 0.128, 0.145, 0.111, 0.060, 0.111, 0.359],
        [0.057, 0.106, 0.114, 0.089, 0.073, 0.081, 0.130, 0.350],
        [0.010, 0.050, 0.072, 0.072, 0.084, 0.049, 0.068, 0.595],
    ],
];

/// The bin of a head confidence.
pub(crate) fn bin_of(probability: f32) -> usize {
    EDGES
        .iter()
        .position(|edge| probability < *edge)
        .unwrap_or(BINS - 1)
}

/// The tables the decisions are made from.
#[derive(Clone, Debug)]
pub(crate) struct Tables {
    acc: [[f64; BINS]; DEPTH],
    next: [[[f64; BINS]; BINS]; DEPTH - 1],
}

impl Tables {
    pub(crate) const PRIOR: Self = Self {
        acc: ACC,
        next: NEXT,
    };
}

/// What one walk was: the bins of its drafted rows and how many chained head
/// calls it paid.
#[derive(Clone, Debug, Default)]
pub(crate) struct Walk {
    pub(crate) bins: Vec<usize>,
    pub(crate) calls: usize,
}

#[derive(Clone, Debug)]
pub(crate) struct Adaptive {
    tables: Tables,
    /// Outcomes seen per depth and bin: (right, tried).
    seen: [[(f64, f64); BINS]; DEPTH],
    moved: [[[f64; BINS]; BINS]; DEPTH - 1],
    tokens: f64,
    cost: f64,
}

impl Adaptive {
    pub(crate) fn new(tables: Tables) -> Self {
        Self {
            tables,
            seen: [[(0.0, 0.0); BINS]; DEPTH],
            moved: [[[0.0; BINS]; BINS]; DEPTH - 1],
            tokens: RATE * RATE_WEIGHT,
            cost: RATE_WEIGHT,
        }
    }

    fn right(&self, depth: usize, bin: usize) -> f64 {
        let (right, tried) = self.seen[depth][bin];
        (right + ACC_WEIGHT * self.tables.acc[depth][bin]) / (tried + ACC_WEIGHT)
    }

    /// P(bin of the proposal after a depth-`depth` one in `bin` is `to`).
    fn goes(&self, depth: usize, bin: usize, to: usize) -> f64 {
        let prior = &self.tables.next[depth][bin];
        let (sum, seen): (f64, f64) = (prior.iter().sum(), self.moved[depth][bin].iter().sum());
        let share = if sum > 0.0 {
            prior[to] / sum
        } else {
            f64::from(u8::from(to == bin))
        };
        (self.moved[depth][bin][to] + NEXT_WEIGHT * share) / (seen + NEXT_WEIGHT)
    }

    /// The cost of a walk of `rows` drafted rows that emitted `emitted` steps
    /// after `calls` chained head calls.
    fn price(rows: usize, emitted: usize, calls: usize) -> f64 {
        let undo = if rows > 0 && emitted < rows + 1 {
            REJECT
        } else {
            0.0
        };
        WALK[rows + 1] + HEAD[emitted] + CHAIN * calls as f64 + undo
    }

    fn lambda(&self) -> f64 {
        self.tokens / self.cost
    }

    /// The value of drafting the rows in `bins[..rows]` after `calls` chained
    /// calls: expected tokens less the time they cost at the going rate.
    fn plan(&self, bins: &[usize], rows: usize, calls: usize) -> f64 {
        let (mut tokens, mut cost, mut alive) = (0.0, 0.0, 1.0);
        for emitted in 1..=rows + 1 {
            let right = if emitted <= rows {
                self.right(emitted - 1, bins[emitted - 1])
            } else {
                0.0
            };
            let here = if emitted <= rows {
                alive * (1.0 - right)
            } else {
                alive
            };
            tokens += here * emitted as f64;
            cost += here * Self::price(rows, emitted, calls);
            alive *= right;
        }
        tokens - self.lambda() * cost
    }

    /// The best value of a walk that has drafted `bins` after `calls` calls
    /// and may still go to `cap` rows.
    fn best(&self, bins: &mut Vec<usize>, calls: usize, cap: usize) -> f64 {
        let rows = bins.len();
        let stop = self.plan(bins, rows, calls);
        if rows >= cap || rows == 0 {
            return stop;
        }
        stop.max(self.extension(bins, calls, cap))
    }

    /// The expected value of paying one more chained call, whatever the next
    /// proposal turns out to be (and dropping it when that is better).
    fn extension(&self, bins: &mut Vec<usize>, calls: usize, cap: usize) -> f64 {
        let rows = bins.len();
        let mut value = 0.0;
        for to in 0..BINS {
            let share = self.goes(rows - 1, bins[rows - 1], to);
            let dropped = self.plan(bins, rows, calls + 1);
            bins.push(to);
            let kept = self.best(bins, calls + 1, cap);
            bins.pop();
            value += share * dropped.max(kept);
        }
        value
    }

    /// Whether to draft the proposal in `bin` as the walk's next row, the
    /// walk having drafted `bins` after `calls` chained calls, going to `cap`
    /// rows at most.
    pub(crate) fn keeps(&self, bins: &[usize], bin: usize, calls: usize, cap: usize) -> bool {
        let mut with = bins.to_vec();
        with.push(bin);
        let kept = self.best(&mut with, calls, cap);
        kept > self.plan(bins, bins.len(), calls)
    }

    /// Whether to pay a chained head call for one more proposal after `bins`.
    pub(crate) fn extends(&self, bins: &[usize], calls: usize, cap: usize) -> bool {
        if bins.is_empty() || bins.len() >= cap {
            return false;
        }
        let mut now = bins.to_vec();
        self.extension(&mut now, calls, cap) > self.plan(bins, bins.len(), calls)
    }

    /// Folds in a walk that drafted `walk.bins` and emitted `accepted + 1`
    /// steps.
    pub(crate) fn observe(&mut self, walk: &Walk, accepted: usize) {
        let rows = walk.bins.len();
        for (depth, bin) in walk.bins.iter().copied().enumerate().take(accepted + 1) {
            let cell = &mut self.seen[depth][bin];
            cell.0 += f64::from(u8::from(depth < accepted));
            cell.1 += 1.0;
        }
        for (depth, pair) in walk.bins.windows(2).enumerate() {
            self.moved[depth][pair[0]][pair[1]] += 1.0;
        }
        self.tokens += (accepted + 1) as f64;
        self.cost += Self::price(rows, accepted + 1, walk.calls);
    }
}

#[cfg(test)]
mod tests;
