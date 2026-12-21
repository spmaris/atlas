use super::*;

/// A table where depth `k` is right with probability `right` in every bin and
/// the next proposal stays in the bin it was in.
fn flat(right: f64) -> Tables {
    let mut next = [[[0.0; BINS]; BINS]; DEPTH - 1];
    for depth in &mut next {
        for (bin, row) in depth.iter_mut().enumerate() {
            row[bin] = 1.0;
        }
    }
    Tables {
        acc: [[right; BINS]; DEPTH],
        next,
    }
}

/// A table where the chance of being right rises with the bin.
fn rising() -> Tables {
    let mut tables = flat(0.0);
    for depth in &mut tables.acc {
        for (bin, cell) in depth.iter_mut().enumerate() {
            *cell = (bin as f64 + 0.5) / BINS as f64;
        }
    }
    tables
}

/// Runs the decisions on proposals of the given bins, as a walk would, and
/// returns the rows it drafts.
fn drafted(policy: &Adaptive, proposals: &[usize], cap: usize) -> usize {
    let (mut bins, mut calls) = (Vec::new(), 0);
    while bins.len() < cap.min(proposals.len()) {
        if !bins.is_empty() {
            if !policy.extends(&bins, calls, cap) {
                break;
            }
            calls += 1;
        }
        if !policy.keeps(&bins, proposals[bins.len()], calls, cap) {
            break;
        }
        bins.push(proposals[bins.len()]);
    }
    bins.len()
}

#[test]
fn bins_follow_the_edges() {
    assert_eq!(bin_of(0.0), 0);
    assert_eq!(bin_of(0.29), 0);
    assert_eq!(bin_of(0.3), 1);
    assert_eq!(bin_of(0.99), 6);
    assert_eq!(bin_of(0.995), 7);
    assert_eq!(bin_of(1.0), 7);
}

#[test]
fn nothing_right_proposes_nothing() {
    let policy = Adaptive::new(flat(0.0));
    for cap in 1..=DEPTH {
        for bin in 0..BINS {
            assert_eq!(drafted(&policy, &[bin; DEPTH], cap), 0);
        }
    }
}

#[test]
fn always_right_proposes_the_most() {
    let policy = Adaptive::new(flat(1.0));
    for cap in 1..=DEPTH {
        assert_eq!(drafted(&policy, &[BINS - 1; DEPTH], cap), cap);
    }
}

#[test]
fn more_confidence_never_proposes_fewer_rows() {
    for (name, tables) in [("rising", rising()), ("prior", Tables::PRIOR)] {
        let policy = Adaptive::new(tables);
        for cap in 1..=DEPTH {
            for first in 0..BINS {
                for second in 0..BINS {
                    for third in 0..BINS {
                        let rows = drafted(&policy, &[first, second, third], cap);
                        if first + 1 < BINS {
                            assert!(drafted(&policy, &[first + 1, second, third], cap) >= rows);
                        }
                        if second + 1 < BINS {
                            assert!(
                                drafted(&policy, &[first, second + 1, third], cap) >= rows,
                                "{name} {first} {second} {third} {cap}"
                            );
                        }
                        if third + 1 < BINS {
                            assert!(drafted(&policy, &[first, second, third + 1], cap) >= rows);
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn a_row_is_never_drafted_past_the_cap() {
    let policy = Adaptive::new(flat(1.0));
    assert_eq!(drafted(&policy, &[BINS - 1; DEPTH], 0), 0);
    assert!(!policy.extends(&[BINS - 1], 0, 1));
}

#[test]
fn outcomes_move_the_estimate_toward_what_was_seen() {
    let mut policy = Adaptive::new(flat(1.0));
    let walk = Walk {
        bins: vec![5, 5],
        calls: 1,
    };
    let before = policy.right(0, 5);
    for _ in 0..50 {
        policy.observe(&walk, 0);
    }
    assert!(policy.right(0, 5) < before - 0.5);
    // Depth 1 was never tried after a wrong first row, so it is unchanged.
    assert!((policy.right(1, 5) - 1.0).abs() < 1e-12);
}

#[test]
fn the_same_outcomes_give_the_same_decisions() {
    let run = || {
        let mut policy = Adaptive::new(Tables::PRIOR);
        let mut rows = Vec::new();
        for turn in 0..40_usize {
            let bins = [turn % BINS, (turn * 3) % BINS, (turn * 5) % BINS];
            let count = drafted(&policy, &bins, DEPTH);
            rows.push(count);
            policy.observe(
                &Walk {
                    bins: bins[..count].to_vec(),
                    calls: count.saturating_sub(1),
                },
                turn % (count + 1),
            );
        }
        rows
    };
    assert_eq!(run(), run());
}

#[test]
fn the_prior_drafts_on_a_confident_head_and_not_on_a_doubtful_one() {
    let policy = Adaptive::new(Tables::PRIOR);
    assert!(drafted(&policy, &[BINS - 1, BINS - 1, BINS - 1], DEPTH) >= 2);
    assert_eq!(drafted(&policy, &[0, 0, 0], DEPTH), 0);
}
