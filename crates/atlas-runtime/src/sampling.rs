//! Seeded host-side token sampling: temperature, top-k and top-p (nucleus).
//!
//! The sampler is pure for a given `(logits, config, draw)`. The generator is
//! SplitMix64 expanding the seed into the state of xoshiro256++; a draw is the
//! top 53 bits of one output scaled into `[0, 1)`. Both are fixed integer
//! algorithms, so one seed gives the same sequence on every platform. The
//! probabilities are computed in `f64`.
//!
//! Selection per draw `u`:
//! 1. non-finite logits are refused as in greedy selection;
//! 2. candidates are ordered by logit descending, ties by lower token id;
//! 3. the first `top_k` are kept, when set;
//! 4. `softmax(logit / temperature)` over the kept, the maximum subtracted first;
//! 5. top-p keeps the smallest prefix whose cumulative probability reaches
//!    `top_p` (at least one candidate) and renormalises;
//! 6. the first candidate whose cumulative probability exceeds `u` is chosen,
//!    the last one if rounding leaves none.

use std::{cmp::Ordering, num::NonZeroUsize};

use atlas_core::TokenId;
use thiserror::Error;

use crate::{RuntimeError, select_next_token};

#[derive(Clone, Copy, Debug, Eq, Error, PartialEq)]
pub enum SamplingError {
    #[error("sampling temperature (bits={bits:#010x}) must be finite and greater than zero")]
    InvalidTemperature { bits: u32 },
    #[error("sampling top-p (bits={bits:#010x}) must be finite and in (0, 1]")]
    InvalidTopP { bits: u32 },
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SamplingConfig {
    temperature: f32,
    top_k: Option<NonZeroUsize>,
    top_p: Option<f32>,
    seed: u64,
}

// Every float is validated finite, so equality is reflexive.
impl Eq for SamplingConfig {}

impl SamplingConfig {
    pub fn new(
        temperature: f32,
        top_k: Option<NonZeroUsize>,
        top_p: Option<f32>,
        seed: u64,
    ) -> Result<Self, SamplingError> {
        if !temperature.is_finite() || temperature <= 0.0 {
            return Err(SamplingError::InvalidTemperature {
                bits: temperature.to_bits(),
            });
        }
        if let Some(value) = top_p
            && (!value.is_finite() || value <= 0.0 || value > 1.0)
        {
            return Err(SamplingError::InvalidTopP {
                bits: value.to_bits(),
            });
        }
        Ok(Self {
            temperature,
            top_k,
            top_p,
            seed,
        })
    }

    #[must_use]
    pub const fn temperature(&self) -> f32 {
        self.temperature
    }

    #[must_use]
    pub const fn top_k(&self) -> Option<NonZeroUsize> {
        self.top_k
    }

    #[must_use]
    pub const fn top_p(&self) -> Option<f32> {
        self.top_p
    }

    #[must_use]
    pub const fn seed(&self) -> u64 {
        self.seed
    }
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum TokenSelection {
    #[default]
    Greedy,
    Sample(SamplingConfig),
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum TokenChoice {
    #[default]
    Greedy,
    Sample {
        config: SamplingConfig,
        draw: f64,
    },
}

impl TokenChoice {
    pub fn select(&self, logits: &[f32]) -> Result<TokenId, RuntimeError> {
        match self {
            Self::Greedy => select_next_token(logits),
            Self::Sample { config, draw } => sample_token(logits, config, *draw),
        }
    }
}

#[derive(Clone, Debug)]
pub struct TokenSampler {
    selection: TokenSelection,
    state: [u64; 4],
}

impl TokenSampler {
    #[must_use]
    pub fn new(selection: TokenSelection) -> Self {
        let seed = match selection {
            TokenSelection::Greedy => 0,
            TokenSelection::Sample(config) => config.seed,
        };
        let mut mix = seed;
        let state = [
            splitmix64(&mut mix),
            splitmix64(&mut mix),
            splitmix64(&mut mix),
            splitmix64(&mut mix),
        ];
        Self { selection, state }
    }

    pub fn next_choice(&mut self) -> TokenChoice {
        match self.selection {
            TokenSelection::Greedy => TokenChoice::Greedy,
            TokenSelection::Sample(config) => {
                let bits = self.next_u64() >> 11;
                TokenChoice::Sample {
                    config,
                    draw: bits as f64 * (1.0 / 9_007_199_254_740_992.0),
                }
            }
        }
    }

    fn next_u64(&mut self) -> u64 {
        let [s0, s1, s2, s3] = self.state;
        let result = s0.wrapping_add(s3).rotate_left(23).wrapping_add(s0);
        let t = s1 << 17;
        let s2 = s2 ^ s0;
        let s3 = s3 ^ s1;
        let s1 = s1 ^ s2;
        let s0 = s0 ^ s3;
        self.state = [s0, s1, s2 ^ t, s3.rotate_left(45)];
        result
    }
}

fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn by_logit_then_id(left: &(usize, f32), right: &(usize, f32)) -> Ordering {
    right.1.total_cmp(&left.1).then(left.0.cmp(&right.0))
}

pub fn sample_token(
    logits: &[f32],
    config: &SamplingConfig,
    draw: f64,
) -> Result<TokenId, RuntimeError> {
    if logits.is_empty() {
        return Err(RuntimeError::EmptyLogitsSelection);
    }
    let mut candidates = Vec::new();
    match candidates.try_reserve_exact(logits.len()) {
        Ok(()) => {}
        Err(source) => return Err(RuntimeError::LogitsHostAllocation { source }),
    }
    for (index, &value) in logits.iter().enumerate() {
        if !value.is_finite() {
            return Err(RuntimeError::NonFiniteLogit {
                vocabulary_index: index,
                bits: value.to_bits(),
            });
        }
        candidates.push((index, value));
    }
    if let Some(keep) = config.top_k
        && keep.get() < candidates.len()
    {
        candidates.select_nth_unstable_by(keep.get() - 1, by_logit_then_id);
        candidates.truncate(keep.get());
    }
    candidates.sort_unstable_by(by_logit_then_id);
    let maximum = match candidates.first() {
        Some(&(_, value)) => f64::from(value),
        None => return Err(RuntimeError::ForwardContract),
    };
    let temperature = f64::from(config.temperature);
    let weights: Vec<f64> = candidates
        .iter()
        .map(|&(_, value)| ((f64::from(value) - maximum) / temperature).exp())
        .collect();
    let total: f64 = weights.iter().sum();
    let mut kept = weights.len();
    let mut kept_total = total;
    if let Some(top_p) = config.top_p
        && top_p < 1.0
    {
        let mut cumulative = 0.0_f64;
        for (count, weight) in (1..).zip(&weights) {
            cumulative += weight;
            if cumulative / total >= f64::from(top_p) {
                kept = count;
                kept_total = cumulative;
                break;
            }
        }
    }
    let threshold = draw * kept_total;
    let mut cumulative = 0.0_f64;
    let mut chosen = kept.saturating_sub(1);
    for (position, weight) in weights.iter().take(kept).enumerate() {
        cumulative += weight;
        if cumulative > threshold {
            chosen = position;
            break;
        }
    }
    match candidates
        .get(chosen)
        .map(|&(index, _)| u64::try_from(index))
    {
        Some(Ok(token)) => Ok(TokenId::new(token)),
        _ => Err(RuntimeError::ForwardContract),
    }
}
