use crate::BackendError;

/// Hash tables of one layer's n-gram embedding, read from the checkpoint
/// (`layer_multipliers`, `ngram_heads_vocab_sizes`, `ngram_heads_offsets`).
#[derive(Clone, Copy, Debug)]
pub struct NgramHashTables<'a> {
    pub multipliers: &'a [i64],
    pub head_sizes: &'a [i64],
    pub head_offsets: &'a [i64],
    pub ngram_size: usize,
    pub eos_token: u32,
}

/// Table rows selected for the newest token of `ids`. `ids` carries
/// `ngram_size - 1` leading eos tokens, then every token so far, the newest
/// last. An eos among the `s` tokens before the newest replaces the token `s`
/// back by eos. N-gram `n` (2 ..= `ngram_size`) owns heads
/// `(n - 2) * per .. (n - 1) * per` and hashes
/// `shifted[0] * M0 ^ shifted[1] * M1 (^ ...)` to row `mixed % size + offset`.
/// Rows are global indices over all shards.
pub fn ngram_row_indices(
    tables: NgramHashTables<'_>,
    ids: &[u32],
) -> Result<Vec<u64>, BackendError> {
    let size = tables.ngram_size;
    let heads = tables.head_sizes.len();
    let geometry_ok = size >= 2
        && !ids.is_empty()
        && tables.multipliers.len() >= size
        && heads != 0
        && heads.is_multiple_of(size - 1)
        && tables.head_offsets.len() == heads;
    if !geometry_ok {
        return Err(BackendError::NgramRowGeometry);
    }
    let per = heads / (size - 1);
    let newest = ids.len() - 1;
    let shifted: Vec<i64> = (0..size)
        .map(|back| {
            let clear = newest >= back
                && ids[newest - back..newest]
                    .iter()
                    .all(|id| *id != tables.eos_token);
            i64::from(if clear {
                ids[newest - back]
            } else {
                tables.eos_token
            })
        })
        .collect();
    let mut rows = Vec::with_capacity(heads);
    for ngram in 2..=size {
        let mut mixed = 0_i64;
        for (position, token) in shifted.iter().take(ngram).enumerate() {
            let product = match token.checked_mul(tables.multipliers[position]) {
                Some(v) => v,
                None => return Err(BackendError::NgramRowGeometry),
            };
            mixed = if position == 0 {
                product
            } else {
                mixed ^ product
            };
        }
        for head in (ngram - 2) * per..(ngram - 1) * per {
            let head_size = tables.head_sizes[head];
            if head_size <= 0 || mixed < 0 {
                return Err(BackendError::NgramRowGeometry);
            }
            let row = match (mixed % head_size).checked_add(tables.head_offsets[head]) {
                Some(v) if v >= 0 => v,
                _ => return Err(BackendError::NgramRowGeometry),
            };
            rows.push(row as u64);
        }
    }
    Ok(rows)
}
