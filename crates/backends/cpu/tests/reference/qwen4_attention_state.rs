//! The stored attention state under `ActivationPrecision::Bf16`: two bytes an
//! element, kept without rounding, and refused where two bytes would lose bits.

use crate::support::{allocation, bytes, data, floats, widened};
use atlas_backend::*;
use atlas_backend_cpu::*;
use atlas_core::{ActivationPrecision, StoredDType};
use atlas_testkit::ok;

const BF16: ActivationPrecision = ActivationPrecision::Bf16;
const F32: ActivationPrecision = ActivationPrecision::F32;
/// Rows of the caches, kv heads and head width of the attention below.
const ROWS: u64 = 4;
const KV_HEADS: usize = 2;
const HEAD: usize = 8;
const ROW: usize = KV_HEADS * HEAD;
const UNTOUCHED: u8 = 0x5A;

/// BF16 numbers that rounding leaves in unusual forms, as F32 bits: a quiet and
/// a payload-carrying NaN, both infinities, -0.0 and two subnormals.
const SPECIAL: [u32; 7] = [
    0x7FC0_0000,
    0xFFFF_0000,
    0x7F80_0000,
    0xFF80_0000,
    0x8000_0000,
    0x0001_0000,
    0x807F_0000,
];

fn geometry(precision: ActivationPrecision) -> GroupedAttentionGeometry {
    ok(GroupedAttentionGeometry::new(
        4,
        KV_HEADS as u64,
        HEAD as u64,
        4,
        1e-6,
        1e4,
        ROWS,
        precision,
        StoredDType::F32,
    ))
}

fn all(a: &ReferenceAllocation) -> DeviceAllocationView<'_, ReferenceAllocation> {
    ok(DeviceAllocationView::new(a, 0, a.byte_len()))
}

fn all_mut(a: &mut ReferenceAllocation) -> DeviceAllocationViewMut<'_, ReferenceAllocation> {
    let length = a.byte_len();
    ok(DeviceAllocationViewMut::new(a, 0, length))
}

fn read(b: &mut ReferenceDeviceMemory, a: &ReferenceAllocation) -> Vec<u8> {
    ok(b.wait());
    ok(b.read_allocation_bytes(a, 0, a.byte_len()))
}

struct Caches {
    keys: ReferenceAllocation,
    values: ReferenceAllocation,
    output: ReferenceAllocation,
}

impl Caches {
    fn new(b: &mut ReferenceDeviceMemory, length: u64) -> Self {
        let fill = vec![UNTOUCHED; length as usize];
        Self {
            keys: allocation(b, &fill),
            values: allocation(b, &fill),
            output: allocation(b, &[UNTOUCHED; 4 * HEAD * 4]),
        }
    }
}

/// One token at `position` whose value projection is `value`.
fn attend(
    b: &mut ReferenceDeviceMemory,
    precision: ActivationPrecision,
    position: u64,
    value: &[f32],
    state: &mut Caches,
) -> Result<(), BackendError> {
    // Per head a query and a gate so high that its sigmoid is one.
    let gated: Vec<f32> = (0..4)
        .flat_map(|head| data(head, HEAD).into_iter().chain([100.0; HEAD]))
        .collect();
    let gated = allocation(b, &bytes(&gated));
    let key = allocation(b, &bytes(&data(9, ROW)));
    let value = allocation(b, &bytes(value));
    let norm = allocation(b, &bytes(&[0.5; HEAD]));
    b.execute_grouped_attention(
        GroupedAttentionInputs {
            gated_query: all(&gated),
            key: all(&key),
            value: all(&value),
        },
        GroupedAttentionNorms {
            query: all(&norm),
            key: all(&norm),
        },
        geometry(precision),
        position,
        GroupedAttentionCache {
            keys: all_mut(&mut state.keys),
            values: all_mut(&mut state.values),
        },
        all_mut(&mut state.output),
    )
}

/// BF16 numbers, one per element of a cached row.
fn exact_row() -> Vec<f32> {
    (0..ROW).map(|i| i as f32 * 0.25 - 1.5).collect()
}

#[test]
fn cache_and_pool_sizes_follow_the_precision() {
    for (precision, element) in [(BF16, 2), (F32, 4)] {
        let cache = ok(geometry(precision).cache_bytes());
        assert_eq!(cache, ROWS * ROW as u64 * element);
        let g = indexer(precision);
        assert_eq!(ok(g.pooled_bytes()), 3 * 8 * element);
        assert_eq!(ok(g.tail_bytes()), 4 * 8 * 4);
        assert_eq!(ok(g.scores_bytes()), 3 * 4);
    }
}

#[test]
fn attention_refuses_a_cache_of_the_other_element_size() {
    let mut b = ReferenceDeviceMemory::new();
    for (precision, other) in [(BF16, F32), (F32, BF16)] {
        let mut state = Caches::new(&mut b, ok(geometry(other).cache_bytes()));
        let result = attend(&mut b, precision, 0, &exact_row(), &mut state);
        assert!(
            matches!(result, Err(BackendError::NumericalSpan { .. })),
            "{precision:?}: {result:?}"
        );
    }
}

#[test]
fn a_value_with_a_low_bit_set_is_refused_before_anything_is_written() {
    let mut b = ReferenceDeviceMemory::new();
    let mut state = Caches::new(&mut b, ok(geometry(BF16).cache_bytes()));
    let mut value = exact_row();
    let exact = value[ROW - 1].to_bits();
    for bit in (0..16).rev() {
        // The very last element: the last of the last head.
        value[ROW - 1] = f32::from_bits(exact | 1 << bit);
        let result = attend(&mut b, BF16, 1, &value, &mut state);
        assert!(
            matches!(result, Err(BackendError::NotExactBf16)),
            "bit {bit}: {result:?}"
        );
        for piece in [&state.keys, &state.values, &state.output] {
            assert!(read(&mut b, piece).iter().all(|byte| *byte == UNTOUCHED));
        }
    }
    // F32 storage takes the same value as it is.
    let mut state = Caches::new(&mut b, ok(geometry(F32).cache_bytes()));
    ok(attend(&mut b, F32, 1, &value, &mut state));
    let stored = floats(&read(&mut b, &state.values));
    assert_eq!(stored[2 * ROW - 1].to_bits(), value[ROW - 1].to_bits());
}

#[test]
fn special_bf16_values_are_stored_and_loaded_unchanged() {
    let mut b = ReferenceDeviceMemory::new();
    let mut state = Caches::new(&mut b, ok(geometry(BF16).cache_bytes()));
    let mut value = exact_row();
    for (slot, bits) in SPECIAL.iter().enumerate() {
        value[slot] = f32::from_bits(*bits);
    }
    let bits = |row: &[f32]| row.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    ok(attend(&mut b, BF16, 0, &value, &mut state));
    let stored = widened(&read(&mut b, &state.values), BF16);
    assert_eq!(bits(&stored[..ROW]), bits(&value));
    // The next token loads row 0 and writes the cache back.
    ok(attend(&mut b, BF16, 1, &exact_row(), &mut state));
    let stored = widened(&read(&mut b, &state.values), BF16);
    assert_eq!(bits(&stored[..ROW]), bits(&value));
    assert_eq!(bits(&stored[ROW..2 * ROW]), bits(&exact_row()));
    // What was loaded reached the sums: the NaN of element 0 is in the output.
    assert!(floats(&read(&mut b, &state.output))[0].is_nan());
}

fn indexer(precision: ActivationPrecision) -> Qwen4IndexerGeometry {
    ok(Qwen4IndexerGeometry::new(
        2,
        8,
        4,
        4,
        1e-6,
        1e4,
        3,
        precision,
        StoredDType::F32,
    ))
}

#[test]
fn the_indexer_appends_to_and_scores_two_byte_pooled_keys() {
    let mut b = ReferenceDeviceMemory::new();
    let g = indexer(BF16);
    let norm = allocation(&mut b, &bytes(&[0.5; 8]));
    let mut tail = allocation(&mut b, &[0; 4 * 8 * 4]);
    // Group 0 is left over from before: the special values, two bytes each.
    let mut pool = vec![0_u8; 3 * 8 * 2];
    for (slot, bits) in SPECIAL.iter().enumerate() {
        pool[2 * slot..2 * slot + 2].copy_from_slice(&((bits >> 16) as u16).to_le_bytes());
    }
    let mut pooled = allocation(&mut b, &pool);
    for position in 4..8_u64 {
        let key = allocation(&mut b, &bytes(&data(position as u32, 8)));
        ok(b.execute_qwen4_indexer_append(
            all(&key),
            all(&norm),
            g,
            position,
            Qwen4IndexerKeys {
                tail: all_mut(&mut tail),
                pooled: all_mut(&mut pooled),
            },
        ));
    }
    let after = read(&mut b, &pooled);
    assert_eq!(after[..16], pool[..16], "group 0 came back unchanged");
    assert_ne!(after[16..32], pool[16..32], "group 1 was written");
    let query = allocation(&mut b, &bytes(&data(5, 16)));
    let mut scores = allocation(&mut b, &[0; 12]);
    ok(b.execute_qwen4_indexer_score(
        all(&query),
        all(&norm),
        g,
        7,
        all(&pooled),
        all_mut(&mut scores),
    ));
    let got = floats(&read(&mut b, &scores));
    assert!(got[1].is_finite() && got[1] != 0.0, "{got:?}");
    // A pooled view of F32 length is refused.
    let wide = allocation(&mut b, &[0; 3 * 8 * 4]);
    let result = b.execute_qwen4_indexer_score(
        all(&query),
        all(&norm),
        g,
        7,
        all(&wide),
        all_mut(&mut scores),
    );
    assert!(
        matches!(result, Err(BackendError::NumericalSpan { .. })),
        "{result:?}"
    );
}
