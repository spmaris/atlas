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
    hashed_rows(&shifted, tables.multipliers, per, |head| {
        Some((
            *tables.head_sizes.get(head)?,
            *tables.head_offsets.get(head)?,
        ))
    })
}

/// Row hash of one Engram table: `buckets` holds the size of each row range,
/// all heads of the 2-grams first, and the ranges follow each other in the
/// table. `multipliers` has one entry per look-back distance.
#[derive(Clone, Copy, Debug)]
pub struct EngramHashTables<'a> {
    pub multipliers: &'a [i64],
    pub buckets: &'a [u64],
    pub heads: usize,
    /// Class that stands for the tokens before the first one.
    pub pad_class: u32,
}

/// Table rows of the newest token of `classes`, the token classes since the
/// start of the text, newest last. Unlike [`ngram_row_indices`] an n-gram is cut
/// only at the start of the text: every token inside it, an eos too, is an
/// ordinary token.
pub fn engram_row_indices(
    tables: EngramHashTables<'_>,
    classes: &[u32],
) -> Result<Vec<u64>, BackendError> {
    let size = tables.multipliers.len();
    if size < 2
        || classes.is_empty()
        || tables.heads == 0
        || Some(tables.buckets.len()) != tables.heads.checked_mul(size - 1)
    {
        return Err(BackendError::NgramRowGeometry);
    }
    let shifted: Vec<i64> = (0..size)
        .map(|back| {
            let class = classes.iter().rev().nth(back);
            i64::from(*class.unwrap_or(&tables.pad_class))
        })
        .collect();
    let mut ranges = Vec::with_capacity(tables.buckets.len());
    let mut first = 0_i64;
    for bucket in tables.buckets {
        let bucket = match i64::try_from(*bucket) {
            Ok(value) => value,
            Err(_) => return Err(BackendError::NgramRowGeometry),
        };
        ranges.push((bucket, first));
        first = match first.checked_add(bucket) {
            Some(value) => value,
            None => return Err(BackendError::NgramRowGeometry),
        };
    }
    hashed_rows(&shifted, tables.multipliers, tables.heads, |head| {
        ranges.get(head).copied()
    })
}

/// The rows of the 2-gram up to the `shifted.len()`-gram, `per` heads each.
/// `shifted[s]` is the token `s` back and `range` gives a head's size and first
/// row.
fn hashed_rows(
    shifted: &[i64],
    multipliers: &[i64],
    per: usize,
    range: impl Fn(usize) -> Option<(i64, i64)>,
) -> Result<Vec<u64>, BackendError> {
    let mut rows = Vec::with_capacity(per * shifted.len().saturating_sub(1));
    let mut mixed = 0_i64;
    for (back, (token, multiplier)) in shifted.iter().zip(multipliers).enumerate() {
        mixed ^= match token.checked_mul(*multiplier) {
            Some(product) => product,
            None => return Err(BackendError::NgramRowGeometry),
        };
        if back == 0 {
            continue;
        }
        for head in (back - 1) * per..back * per {
            let (size, offset) = match range(head) {
                Some((size, offset)) if size > 0 && mixed >= 0 => (size, offset),
                _ => return Err(BackendError::NgramRowGeometry),
            };
            match (mixed % size).checked_add(offset).map(u64::try_from) {
                Some(Ok(row)) => rows.push(row),
                _ => return Err(BackendError::NgramRowGeometry),
            }
        }
    }
    Ok(rows)
}
