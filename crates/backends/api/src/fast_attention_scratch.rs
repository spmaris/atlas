//! The device scratch the fast attention of a sequence copies its context into.
//! It lies beside the stores, so whoever budgets the device asks for its size.
//! The layout is `fast_layout` of the ROCm backend's
//! `atlas_qwen4_attention_fast.hip`; a ROCm test holds the two figures equal.

/// Cache rows per selected group; the fast kernels serve no other ratio, and
/// unselected attention does not depend on it.
pub const FAST_ATTENTION_GROUP_ROWS: u64 = 4;
/// Most tokens of one pass over the scratch; longer calls are cut.
pub const FAST_ATTENTION_PASS_ROWS: u64 = 512;
/// The scratch holds a copy of the cache rows in use and grows in steps of this
/// many rows.
pub const FAST_ATTENTION_SCRATCH_STEP_ROWS: u64 = 4096;

/// The one head dimension served.
const HEAD_DIM: u64 = 256;
/// Most query and key heads of one token.
const MAX_VECTORS: u64 = 18;
/// Cache positions of one softmax span.
const SPAN_ROWS: u64 = 64;
/// Tokens of one wave.
const TILE_ROWS: u64 = 16;
/// 16-element F16 pieces of a head, and the bytes of one.
const PIECES: u64 = HEAD_DIM / 16;
const PIECE_BYTES: u64 = 32;
/// Two device pointers per token, the table padded to this alignment.
const TOKEN_BYTES: u64 = 16;
const TABLE_ALIGNMENT: u64 = 64;
/// One bit per group of a span, per token.
const MASK_BYTES: u64 = 2;
/// Contexts from here on are not served.
const END_LIMIT: u64 = 1 << 24;

/// Scratch bytes for sequences of up to `rows` cache positions with this
/// attention shape: two F16 copies of the context, and one pass of queries,
/// token pointers and group masks. 0 for no rows and for what the kernels do
/// not serve; `None` when the figure overflows.
#[must_use]
pub fn fast_attention_scratch_bytes(
    rows: u64,
    heads: u64,
    kv_heads: u64,
    head_dim: u64,
    ratio: u64,
) -> Option<u64> {
    let served = head_dim == HEAD_DIM
        && ratio == FAST_ATTENTION_GROUP_ROWS
        && kv_heads != 0
        && heads.is_multiple_of(kv_heads)
        && heads.saturating_add(kv_heads) <= MAX_VECTORS;
    if rows == 0 || !served {
        return Some(0);
    }
    let end = rows.checked_next_multiple_of(FAST_ATTENTION_SCRATCH_STEP_ROWS)?;
    if end >= END_LIMIT {
        return Some(0);
    }
    let spans = end.div_ceil(SPAN_ROWS);
    let tiles = FAST_ATTENTION_PASS_ROWS.div_ceil(TILE_ROWS);
    let cache = spans.checked_mul(SPAN_ROWS * PIECES * PIECE_BYTES * kv_heads)?;
    let queries = tiles.checked_mul(TILE_ROWS * PIECES * PIECE_BYTES * heads)?;
    let tokens = (FAST_ATTENTION_PASS_ROWS * TOKEN_BYTES).next_multiple_of(TABLE_ALIGNMENT);
    let masks = tiles
        .checked_mul(spans)?
        .checked_mul(TILE_ROWS * MASK_BYTES)?;
    cache
        .checked_mul(2)?
        .checked_add(queries)?
        .checked_add(tokens)?
        .checked_add(masks)
}
