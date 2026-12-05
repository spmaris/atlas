use serde::{Deserialize, Serialize};

const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0100_0000_01b3;

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
pub struct LatencyStats {
    pub mean: f64,
    pub p50: f64,
    pub p90: f64,
    pub p99: f64,
    pub max: f64,
}

/// Nearest-rank percentile of an ascending sample: the value at rank
/// `ceil(percent / 100 * n)`. `None` for an empty sample.
pub fn percentile(sorted: &[f64], percent: usize) -> Option<f64> {
    if sorted.is_empty() {
        return None;
    }
    let rank = sorted
        .len()
        .saturating_mul(percent)
        .div_ceil(100)
        .clamp(1, sorted.len());
    sorted.get(rank - 1).copied()
}

pub fn latency_stats(values: &[f64]) -> Option<LatencyStats> {
    if values.is_empty() {
        return None;
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let mean = sorted.iter().sum::<f64>() / sorted.len() as f64;
    let (Some(p50), Some(p90), Some(p99), Some(max)) = (
        percentile(&sorted, 50),
        percentile(&sorted, 90),
        percentile(&sorted, 99),
        sorted.last().copied(),
    ) else {
        return None;
    };
    Some(LatencyStats {
        mean,
        p50,
        p90,
        p99,
        max,
    })
}

/// Tokens per second over the summed per-token latencies in milliseconds;
/// `None` for an empty sample or a zero sum.
pub fn tokens_per_second(latencies_ms: &[f64]) -> Option<f64> {
    let total: f64 = latencies_ms.iter().sum();
    if latencies_ms.is_empty() || total <= 0.0 {
        return None;
    }
    Some(latencies_ms.len() as f64 / (total / 1000.0))
}

/// FNV-1a 64-bit over the little-endian bytes of each word.
pub fn fnv1a(words: &[u64]) -> u64 {
    let mut digest = FNV_OFFSET;
    for word in words {
        for byte in word.to_le_bytes() {
            digest ^= u64::from(byte);
            digest = digest.wrapping_mul(FNV_PRIME);
        }
    }
    digest
}

pub fn hex(digest: u64) -> String {
    format!("{digest:016x}")
}

pub fn nanoseconds_to_ms(nanoseconds: u128) -> f64 {
    nanoseconds as f64 / 1.0e6
}
