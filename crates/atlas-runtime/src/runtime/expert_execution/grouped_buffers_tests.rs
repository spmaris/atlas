//! How many rows a slice may have in a given room.

use super::grouped_buffers::GroupShape;

const SHAPE: GroupShape = GroupShape {
    hidden: 64,
    intermediate: 32,
    limit: 0.0,
    block: None,
    rounds: false,
    weight_after_down: false,
};
/// Three rows of 64 values: gathered, summed and finished.
const SLICE: u64 = 3 * 64 * 4;
/// Three rows of 32 values and one of 64: gate, up, product and down.
const PIECE: u64 = (3 * 32 + 64) * 4;
/// The finished row, which stays while the slices after it run.
const OUTPUT: u64 = 64 * 4;

/// The outputs of the other rows of 1000, beside a slice of `rows`.
const fn others(rows: u64) -> u64 {
    (1000 - rows) * OUTPUT
}

#[test]
fn rows_are_counted_up_to_the_byte() {
    let one = SLICE + PIECE;
    for rows in [1, 2, 3, 63, 64] {
        let need = rows * one + others(rows);
        assert_eq!(SHAPE.rows_within(need, 1000), rows as usize);
        assert_eq!(SHAPE.rows_within(need - 1, 1000), rows as usize - 1);
    }
    // Beyond one piece the scratch stays, only the rows of the slice grow.
    for rows in [65, 66, 512] {
        let need = rows * SLICE + 64 * PIECE + others(rows);
        assert_eq!(SHAPE.rows_within(need, 1000), rows as usize);
        assert_eq!(SHAPE.rows_within(need - 1, 1000), rows as usize - 1);
    }
    assert_eq!(SHAPE.rows_within(0, 1000), 0);
    assert_eq!(SHAPE.rows_within(1000 * OUTPUT, 1000), 0);
    assert_eq!(SHAPE.rows_within(u64::MAX, 7), 7);
    // All rows in one slice need no room beside it.
    assert_eq!(SHAPE.rows_within(8 * one, 8), 8);
    assert_eq!(SHAPE.rows_within(8 * one - 1, 8), 7);
}

#[test]
fn scales_and_the_weighted_projection_take_room() {
    let scaled = GroupShape {
        block: Some(32),
        ..SHAPE
    };
    // Quantized copies of the input, with two scales, and of the product.
    let one = SLICE + PIECE + (64 + 2 + 32 + 1) * 4;
    assert_eq!(scaled.rows_within(5 * one + others(5), 1000), 5);
    assert_eq!(scaled.rows_within(5 * one + others(5) - 1, 1000), 4);
    let weighted = GroupShape {
        weight_after_down: true,
        ..SHAPE
    };
    let one = SLICE + PIECE + 64 * 4;
    assert_eq!(weighted.rows_within(5 * one + others(5), 1000), 5);
    assert_eq!(weighted.rows_within(5 * one + others(5) - 1, 1000), 4);
}

#[test]
fn sizes_that_do_not_fit_give_no_rows() {
    let overflow = GroupShape {
        hidden: u64::MAX / 2,
        ..SHAPE
    };
    let uneven = GroupShape {
        block: Some(48),
        ..SHAPE
    };
    let empty = GroupShape {
        block: Some(0),
        ..SHAPE
    };
    for shape in [overflow, uneven, empty] {
        assert_eq!(shape.rows_within(u64::MAX, 1000), 0);
    }
}
