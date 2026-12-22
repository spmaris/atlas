use super::indexer::{select_groups_into, sorted_groups};

/// A splitmix64 step.
fn next(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn score(state: &mut u64, kind: u64) -> f32 {
    const EDGES: [f32; 8] = [
        0.0,
        -0.0,
        1.0,
        -1.0,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::MIN_POSITIVE,
        -1.0e-45,
    ];
    let r = next(state);
    match kind {
        0 => (r % 4) as f32 - 2.0,
        1 => 0.5,
        2 => EDGES[(r % 8) as usize],
        3 => match r % 16 {
            0 => f32::NAN,
            1 => -f32::NAN,
            _ => EDGES[(r >> 8) as usize % 8],
        },
        // Any finite or infinite bit pattern, subnormals included.
        _ => Some(f32::from_bits(r as u32))
            .filter(|s| !s.is_nan())
            .unwrap_or(0.0),
    }
}

#[test]
fn partial_selection_equals_the_full_sort() {
    let mut state = 7;
    let (mut keys, mut chosen) = (Vec::new(), Vec::new());
    for case in 0..6000_u64 {
        let len = match case % 3 {
            0 => next(&mut state) % 12,
            1 => 500 + next(&mut state) % 30,
            _ => next(&mut state) % 900,
        } as usize;
        // Past 20 entries the full sort may panic on a row that mixes NaN and numbers.
        let len = if case % 5 == 3 { len % 21 } else { len };
        let scores: Vec<f32> = (0..len).map(|_| score(&mut state, case % 5)).collect();
        let some = next(&mut state) as usize % (len + 1);
        let budgets = [0, 1, some, 512, len.saturating_sub(1), len, len + 1];
        for count in budgets {
            select_groups_into(&scores, count, &mut keys, &mut chosen);
            assert_eq!(
                chosen,
                sorted_groups(&scores, count),
                "case {case} len {len} count {count}"
            );
        }
    }
}

#[test]
fn a_long_all_nan_row_selects_the_lowest_indices() {
    let (mut keys, mut chosen) = (Vec::new(), Vec::new());
    select_groups_into(&[f32::NAN; 853], 512, &mut keys, &mut chosen);
    assert_eq!(chosen, (0..512).collect::<Vec<_>>());
}
