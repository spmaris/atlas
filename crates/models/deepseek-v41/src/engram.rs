use std::collections::BTreeSet;

use atlas_model_api::ModelError;

use crate::config::TextConfig;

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

fn is_prime(value: u64) -> bool {
    value >= 2
        && (2..)
            .take_while(|divisor| divisor * divisor <= value)
            .all(|divisor| !value.is_multiple_of(divisor))
}
