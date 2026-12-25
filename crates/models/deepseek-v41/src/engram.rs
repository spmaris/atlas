use std::collections::BTreeSet;

use atlas_model_api::ModelError;

use crate::{config::TextConfig, numpy_generator::NumpyGenerator};

/// Seed distance between the multipliers of neighbouring layers.
const LAYER_SEED_STEP: u64 = 10_007;

/// The bucket ranges of every Engram layer's table: for each n-gram size from
/// two up, one prime-sized range per head. The search for primes restarts at
/// `engram_vocab_size` for each n-gram size, and no prime is handed out twice
/// in the model. The ranges must fill the configured table exactly.
pub(crate) fn bucket_ranges(config: &TextConfig) -> Result<Vec<Vec<u64>>, ModelError> {
    let mut used = BTreeSet::new();
    let mut tables = Vec::with_capacity(config.engram_layer_ids.len());
    for (layer, configured) in config
        .engram_layer_ids
        .iter()
        .zip(&config.engram_num_embeddings)
    {
        let mismatch = || ModelError::EngramTableRows {
            layer: *layer,
            configured: *configured,
        };
        let mut remaining = *configured;
        let mut ranges = Vec::new();
        for _ in 2..=config.engram_max_ngram_size {
            let mut candidate = u64::from(config.engram_vocab_size);
            for _ in 0..config.engram_n_heads {
                while !is_prime(candidate) || used.contains(&candidate) {
                    candidate += 1;
                }
                // Stopping at a full table also bounds the search.
                remaining = match remaining.checked_sub(candidate) {
                    Some(value) => value,
                    None => return Err(mismatch()),
                };
                used.insert(candidate);
                ranges.push(candidate);
            }
        }
        if remaining != 0 {
            return Err(mismatch());
        }
        tables.push(ranges);
    }
    Ok(tables)
}

/// The hash multipliers of an Engram layer, one per look-back distance. They
/// are odd, depend on the layer and on the size of the compressed vocabulary,
/// and are not stored in the checkpoint.
pub(crate) fn hash_multipliers(config: &TextConfig, layer: u32) -> Result<Vec<i64>, ModelError> {
    let classes = u64::from(config.engram_compressed_vocab_size);
    let refused = |reason| ModelError::InvalidConfigValue {
        field: "engram_compressed_vocab_size",
        reason,
    };
    // Half the range, because each draw is doubled below.
    let bound = match (i64::MAX as u64).checked_div(classes) {
        Some(range) => range / 2,
        None => return Err(refused("must be greater than zero")),
    };
    let mut generator = NumpyGenerator::new(LAYER_SEED_STEP * u64::from(layer));
    let mut multipliers = Vec::new();
    for _ in 0..config.engram_max_ngram_size {
        match generator
            .below(bound)
            .map(|draw| i64::try_from(2 * draw + 1))
        {
            Some(Ok(multiplier)) => multipliers.push(multiplier),
            Some(Err(_)) | None => return Err(refused("is too large for the hash multipliers")),
        }
    }
    Ok(multipliers)
}

fn is_prime(value: u64) -> bool {
    value >= 2
        && (2..)
            .take_while(|divisor| divisor * divisor <= value)
            .all(|divisor| !value.is_multiple_of(divisor))
}
