use atlas_model_api::ModelError;

use crate::{Qwen4Config, names::layer_prefix};

const SPLITMIX_GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;
const SPLITMIX_M1: u64 = 0xBF58_476D_1CE4_E5B9;
const SPLITMIX_M2: u64 = 0x94D0_49BB_1331_11EB;
const LAYER_SEED_PRIME: u64 = 10_007;
const BF16_BYTES: u64 = 2;

fn splitmix64(value: u64) -> u64 {
    let value = value.wrapping_add(SPLITMIX_GAMMA);
    let value = (value ^ (value >> 30)).wrapping_mul(SPLITMIX_M1);
    let value = (value ^ (value >> 27)).wrapping_mul(SPLITMIX_M2);
    value ^ (value >> 31)
}

fn is_prime(value: u64) -> bool {
    if value < 2 || value.is_multiple_of(2) {
        return value == 2;
    }
    let mut divisor = 3_u64;
    while divisor * divisor <= value {
        if value.is_multiple_of(divisor) {
            return false;
        }
        divisor += 2;
    }
    true
}

/// The `count`-th prime strictly greater than `start`.
fn nth_prime_after(start: u64, count: u64) -> u64 {
    let mut prime = start;
    for _ in 0..count {
        prime += 1;
        while !is_prime(prime) {
            prime += 1;
        }
    }
    prime
}

fn overflow() -> ModelError {
    ModelError::InvalidConfigValue {
        field: "ngram_vocab_size_base",
        reason: "the n-gram row count overflows",
    }
}

/// Row geometry and hashing constants of one layer's n-gram embedding table.
/// The table is stored as `shards` tensors of `shard_rows` by `row_width`
/// that concatenate along the row axis; a lookup gathers one row per head.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct NgramGeometry {
    layer: u32,
    heads: u32,
    row_width: u64,
    head_vocab_sizes: Vec<u64>,
    head_offsets: Vec<u64>,
    multipliers: Vec<i64>,
    total_rows: u64,
    padded_rows: u64,
    shards: u32,
    shard_rows: u64,
}

impl NgramGeometry {
    fn new(config: &Qwen4Config, layer: u32, ple_index: u32) -> Result<Self, ModelError> {
        let text = &config.text;
        let heads = (text.ngram_size - 1) * text.heads_per_ngram;
        let first_head = u64::from(ple_index) * u64::from(heads);
        let mut head_vocab_sizes = Vec::new();
        let mut head_offsets = Vec::new();
        let mut total_rows = 0_u64;
        for head in 0..u64::from(heads) {
            let size = nth_prime_after(text.ngram_vocab_size_base - 1, first_head + head + 1);
            head_vocab_sizes.push(size);
            head_offsets.push(total_rows);
            total_rows = match total_rows.checked_add(size) {
                Some(value) => value,
                None => return Err(overflow()),
            };
        }
        let divisor = text.make_ngram_vocab_size_divisible_by;
        let padded_rows = match total_rows.div_ceil(divisor).checked_mul(divisor) {
            Some(value) => value,
            None => return Err(overflow()),
        };
        let shards = u64::from(text.split_ngram_parts);
        if !padded_rows.is_multiple_of(shards) {
            return Err(ModelError::InvalidConfigValue {
                field: "split_ngram_parts",
                reason: "must divide the padded n-gram row count",
            });
        }
        let half_bound = std::cmp::max(1, (i64::MAX as u64 / u64::from(text.vocab_size)) / 2);
        let seed = text
            .seed
            .wrapping_add(LAYER_SEED_PRIME.wrapping_mul(u64::from(ple_index)));
        let multipliers = (0..u64::from(text.ngram_size))
            .map(|index| {
                let value = seed.wrapping_add(SPLITMIX_GAMMA.wrapping_mul(index + 1));
                (2 * (splitmix64(value) % half_bound) + 1) as i64
            })
            .collect();
        Ok(Self {
            layer,
            heads,
            row_width: u64::from(text.ple_embed_dim / heads),
            head_vocab_sizes,
            head_offsets,
            multipliers,
            total_rows,
            padded_rows,
            shards: text.split_ngram_parts,
            shard_rows: padded_rows / shards,
        })
    }

    /// Zero-indexed layer that owns the table.
    #[must_use]
    pub const fn layer(&self) -> u32 {
        self.layer
    }
    /// Number of heads; one table row is gathered per head.
    #[must_use]
    pub const fn heads(&self) -> u32 {
        self.heads
    }
    /// Elements per table row.
    #[must_use]
    pub const fn row_width(&self) -> u64 {
        self.row_width
    }
    /// Rows addressable by hashing, before padding.
    #[must_use]
    pub const fn total_rows(&self) -> u64 {
        self.total_rows
    }
    /// Rows stored across all shards.
    #[must_use]
    pub const fn padded_rows(&self) -> u64 {
        self.padded_rows
    }
    #[must_use]
    pub const fn shards(&self) -> u32 {
        self.shards
    }
    #[must_use]
    pub const fn shard_rows(&self) -> u64 {
        self.shard_rows
    }
    /// Modulus of each head, consecutive primes.
    #[must_use]
    pub fn head_vocab_sizes(&self) -> &[u64] {
        &self.head_vocab_sizes
    }
    /// First table row of each head.
    #[must_use]
    pub fn head_offsets(&self) -> &[u64] {
        &self.head_offsets
    }
    /// Per-context-position hash multipliers (the checkpoint stores them as I64).
    #[must_use]
    pub fn multipliers(&self) -> &[i64] {
        &self.multipliers
    }
    /// Stored bytes of the whole table, BF16.
    #[must_use]
    pub const fn table_bytes(&self) -> u64 {
        self.padded_rows * self.row_width * BF16_BYTES
    }
    #[must_use]
    pub fn shard_tensor_name(&self, shard: u32) -> String {
        format!(
            "{}ple.ple_embedding.ngram_embedding.shard_{shard}.weight",
            layer_prefix(self.layer)
        )
    }
}

impl Qwen4Config {
    /// Geometry of every n-gram embedding table, in layer order.
    pub fn ngram_geometries(&self) -> Result<Vec<NgramGeometry>, ModelError> {
        match self.validate() {
            Ok(()) => {}
            Err(error) => return Err(error),
        }
        let mut geometries = Vec::new();
        for (ple_index, id) in self.text.ple_layer_ids.iter().enumerate() {
            match NgramGeometry::new(self, *id - 1, ple_index as u32) {
                Ok(value) => geometries.push(value),
                Err(error) => return Err(error),
            }
        }
        Ok(geometries)
    }
}
