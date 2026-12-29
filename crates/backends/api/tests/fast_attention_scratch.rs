//! The scratch figures of fast attention, written out from the layout of
//! `atlas_qwen4_attention_fast.hip`.

use atlas_backend::{BackendError, DeviceMemoryOperation, fast_attention_scratch_bytes};

/// 16 query heads and 2 kv heads of 256, the Qwen4 shape.
fn qwen4(rows: u64) -> Option<u64> {
    fast_attention_scratch_bytes(rows, 16, 2, 256, 4)
}

/// `spans` spans of 64 positions, one pass of 32 tiles.
const fn layout(spans: u64) -> u64 {
    // Keys and values each: 64 positions of 16 pieces of 32 bytes per kv head.
    let cache = spans * 64 * 16 * 2 * 32;
    // 16 tokens per tile, 16 heads, 16 pieces.
    let queries = 32 * 16 * 16 * 16 * 32;
    // 512 tokens, two pointers each.
    let tokens = 512 * 16;
    // 16 bits per tile, span and token.
    let masks = 32 * spans * 16 * 2;
    2 * cache + queries + tokens + masks
}

#[test]
fn the_scratch_grows_in_steps_of_4096_positions() {
    assert_eq!(qwen4(0), Some(0));
    for (rows, spans, bytes) in [
        (1, 64, 12_656_640),
        (4096, 64, 12_656_640),
        (4097, 128, 21_110_784),
        (81_920, 1280, 173_285_376),
        (200_000, 3136, 418_455_552),
    ] {
        assert_eq!(layout(spans), bytes);
        assert_eq!(qwen4(rows), Some(bytes), "{rows} rows");
    }
}

#[test]
fn a_shape_the_kernels_do_not_serve_needs_none() {
    for (heads, kv_heads, head_dim, ratio) in [
        (16, 2, 128, 4),
        (16, 2, 256, 8),
        (16, 0, 256, 4),
        (16, 3, 256, 4),
        (18, 2, 256, 4),
    ] {
        let bytes = fast_attention_scratch_bytes(4096, heads, kv_heads, head_dim, ratio);
        assert_eq!(
            bytes,
            Some(0),
            "{heads}/{kv_heads}x{head_dim} ratio {ratio}"
        );
    }
    assert!(fast_attention_scratch_bytes(4096, 16, 1, 256, 4) > Some(0));
    // The last step below 2^24 positions is served, the next is not.
    assert!(qwen4((1 << 24) - 4096) > Some(0));
    assert_eq!(qwen4((1 << 24) - 4095), Some(0));
}

#[test]
fn a_context_that_cannot_be_rounded_up_overflows() {
    assert_eq!(qwen4(u64::MAX), None);
    assert_eq!(qwen4(u64::MAX - 4095), Some(0));
}

#[test]
fn a_missing_scratch_says_which_step_failed() {
    let text = |operation| {
        BackendError::PromptAttentionCopy {
            byte_len: 4096,
            operation,
            source: Box::new(BackendError::ZeroByteDeviceAllocation),
        }
        .to_string()
    };
    assert_eq!(
        text(DeviceMemoryOperation::Allocate),
        "the card had no memory for this prompt: the working copy of the prompt attention \
         needs 4096 bytes"
    );
    assert_eq!(
        text(DeviceMemoryOperation::Release),
        "the card did not take back the old working copy of the prompt attention (4096 bytes), \
         so no new one was made"
    );
}
