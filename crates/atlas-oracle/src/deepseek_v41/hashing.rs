//! The n-gram hash of the Engram tables (engram.py:64-184): primes, row
//! ranges, multipliers and the rows each token reads.
use crate::error::OracleError;

use super::config::EngramConfig;
use super::numpy_rng::NumpyPcg64;

/// `NumpyPcg64::below` covers bounds above this only.
const SMALLEST_BOUND: u64 = 1 << 32;

/// The compressed vocabulary: which tokens count as the same for hashing. The
/// official map comes from the tokenizer and is an input here.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TokenClasses {
    pub class_of_token: Vec<u32>,
}

#[derive(Debug, Clone)]
pub struct NgramHash {
    /// Per Engram layer: one prime per n-gram size and head, in row order.
    pub primes: Vec<Vec<u64>>,
    /// Per Engram layer: first table row of each prime's range.
    pub offsets: Vec<Vec<u64>>,
    /// Per Engram layer: one odd multiplier per look-back distance.
    pub multipliers: Vec<Vec<u64>>,
    n_heads: usize,
    class_of_token: Vec<u32>,
    pad_class: u32,
}

fn is_prime(value: u64) -> bool {
    if value < 2 {
        return false;
    }
    let mut divisor = 2;
    while divisor * divisor <= value {
        if value.is_multiple_of(divisor) {
            return false;
        }
        divisor += 1;
    }
    true
}

/// Primes in order from the bucket size upwards; each n-gram size starts the
/// search again and skips primes already given out, in any layer.
fn draw_primes(config: &EngramConfig) -> Vec<Vec<u64>> {
    let mut seen = Vec::new();
    let mut layers = Vec::new();
    for _ in &config.layer_ids {
        let mut primes = Vec::with_capacity(config.rows_per_token());
        for _ in 1..config.max_ngram_size {
            let mut candidate = config.vocab_size as u64;
            for _ in 0..config.n_heads {
                while !is_prime(candidate) || seen.contains(&candidate) {
                    candidate += 1;
                }
                seen.push(candidate);
                primes.push(candidate);
            }
        }
        layers.push(primes);
    }
    layers
}

impl NgramHash {
    pub fn new(config: &EngramConfig, classes: &TokenClasses) -> Result<Self, OracleError> {
        let invalid = |field, reason| Err(OracleError::InvalidConfig { field, reason });
        let class_count = config.compressed_vocab_size as u64;
        if classes
            .class_of_token
            .iter()
            .any(|class| u64::from(*class) >= class_count)
        {
            return invalid("engram_compressed_vocab_size", "is below a token class");
        }
        let pad_class = match classes.class_of_token.get(config.pad_id) {
            Some(class) => *class,
            None => return invalid("engram_pad_id", "has no token class"),
        };
        let bound = i64::MAX as u64 / class_count / 2;
        if bound <= SMALLEST_BOUND {
            return invalid("engram_compressed_vocab_size", "is too large");
        }
        let primes = draw_primes(config);
        for (layer, rows) in primes.iter().zip(&config.num_embeddings) {
            if layer.iter().sum::<u64>() != *rows as u64 {
                return invalid("engram_num_embeddings", "is not the sum of the primes");
            }
        }
        let offsets = primes
            .iter()
            .map(|layer| {
                layer
                    .iter()
                    .scan(0, |next, prime| {
                        let start = *next;
                        *next += prime;
                        Some(start)
                    })
                    .collect()
            })
            .collect();
        let multipliers = config
            .layer_ids
            .iter()
            .map(|layer| {
                let mut rng = NumpyPcg64::new(10007 * *layer as u64);
                (0..config.max_ngram_size)
                    .map(|_| rng.below(bound) * 2 + 1)
                    .collect()
            })
            .collect();
        Ok(Self {
            primes,
            offsets,
            multipliers,
            n_heads: config.n_heads,
            class_of_token: classes.class_of_token.clone(),
            pad_class,
        })
    }

    pub fn class(&self, token: u32) -> Option<u32> {
        self.class_of_token.get(token as usize).copied()
    }

    /// The table rows of the newest token in `classes`, which holds every
    /// class since the start of the text. `layer` counts Engram layers.
    pub fn rows(&self, layer: usize, classes: &[u32]) -> Vec<u64> {
        let multipliers = &self.multipliers[layer];
        let mut products = multipliers.iter().enumerate().map(|(back, multiplier)| {
            let class = match classes.len().checked_sub(back + 1) {
                Some(index) => classes[index],
                None => self.pad_class,
            };
            u64::from(class) * multiplier
        });
        let mut rolling = products.next().unwrap_or(0);
        let mut rows = Vec::with_capacity(self.primes[layer].len());
        let sizes = self.primes[layer]
            .chunks(self.n_heads)
            .zip(self.offsets[layer].chunks(self.n_heads));
        for (product, (primes, offsets)) in products.zip(sizes) {
            rolling ^= product;
            for (prime, offset) in primes.iter().zip(offsets) {
                rows.push(rolling % prime + offset);
            }
        }
        rows
    }
}
