//! PLE n-gram hashing constants and row selection. Everything here is exact
//! integer arithmetic (u64/i64), no floating point.
use super::config::Qwen4Config;

const GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;
const MIX1: u64 = 0xBF58_476D_1CE4_E5B9;
const MIX2: u64 = 0x94D0_49BB_1331_11EB;
/// Prime stride between PLE layers' multiplier seeds.
const LAYER_PRIME: u64 = 10007;

pub fn splitmix64(v: u64) -> u64 {
    let v = v.wrapping_add(GAMMA);
    let v = (v ^ (v >> 30)).wrapping_mul(MIX1);
    let v = (v ^ (v >> 27)).wrapping_mul(MIX2);
    v ^ (v >> 31)
}

/// `M_i = 2 * (splitmix64(seed + 10007 * ple_idx + gamma * (i + 1)) % half) + 1`
/// with `half = (2^63 - 1) / vocab / 2`.
pub fn layer_multipliers(vocab: usize, ngram_size: usize, ple_idx: usize, seed: u64) -> Vec<i64> {
    let half = (((1_u64 << 63) - 1) / vocab.max(1) as u64 / 2).max(1);
    let base = seed.wrapping_add(LAYER_PRIME.wrapping_mul(ple_idx as u64));
    (0..ngram_size)
        .map(|i| {
            let s = base.wrapping_add(GAMMA.wrapping_mul(i as u64 + 1));
            (2 * (splitmix64(s) % half) + 1) as i64
        })
        .collect()
}

fn is_prime(v: u64) -> bool {
    if v < 2 {
        return false;
    }
    if v.is_multiple_of(2) {
        return v == 2;
    }
    let mut d = 3;
    while d * d <= v {
        if v.is_multiple_of(d) {
            return false;
        }
        d += 2;
    }
    true
}

/// The `count`-th prime strictly greater than `start`.
pub fn nth_prime_after(start: u64, count: usize) -> u64 {
    let mut p = start;
    for _ in 0..count {
        p += 1;
        while !is_prime(p) {
            p += 1;
        }
    }
    p
}

#[derive(Debug, Clone, PartialEq)]
pub struct PleHash {
    pub multipliers: Vec<i64>,
    pub head_sizes: Vec<i64>,
    pub head_offsets: Vec<i64>,
}

impl PleHash {
    pub fn new(cfg: &Qwen4Config, ple_idx: usize) -> Self {
        let heads = cfg.ngram_heads();
        let mut head_sizes = Vec::new();
        let mut head_offsets = Vec::new();
        let mut total = 0_i64;
        for h in 0..heads {
            let p = nth_prime_after(cfg.ngram_vocab_base - 1, ple_idx * heads + h + 1) as i64;
            head_sizes.push(p);
            head_offsets.push(total);
            total += p;
        }
        Self {
            multipliers: layer_multipliers(cfg.vocab_size, cfg.ngram_size, ple_idx, cfg.seed),
            head_sizes,
            head_offsets,
        }
    }

    /// Embedding-table rows for the token context `ids[p-2..=p]` (`p` the
    /// current position, `ids` carrying `ngram_size - 1` leading eos). An eos
    /// in `[p - s, p - 1]` replaces `ids[p - s]` by eos. Heads
    /// `(n-2)*hp .. (n-1)*hp` hash the n-gram `n` as
    /// `shifted[0]*M0 ^ shifted[1]*M1 (^ shifted[2]*M2)`, row
    /// `mixed % size + offset`.
    pub fn rows(&self, cfg: &Qwen4Config, ids: &[u32]) -> Vec<usize> {
        let p = ids.len() - 1;
        let eos = cfg.eos;
        let shifted: Vec<i64> = (0..cfg.ngram_size)
            .map(|s| {
                let clear = p >= s && ids[p - s..p].iter().all(|id| *id != eos);
                i64::from(if clear { ids[p - s] } else { eos })
            })
            .collect();
        let mut rows = Vec::new();
        for ngram in 2..=cfg.ngram_size {
            let mut mixed = shifted[0] * self.multipliers[0];
            for pos in 1..ngram {
                mixed ^= shifted[pos] * self.multipliers[pos];
            }
            for head in (ngram - 2) * cfg.heads_per_ngram..(ngram - 1) * cfg.heads_per_ngram {
                rows.push((mixed % self.head_sizes[head] + self.head_offsets[head]) as usize);
            }
        }
        rows
    }
}
