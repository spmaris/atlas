//! Engram row hashing against the official `engram.py` and the oracle.

use atlas_backend::{EngramHashTables, NgramHashTables, engram_row_indices, ngram_row_indices};
use atlas_oracle::deepseek_v41::{TokenClasses, config::EngramConfig, hashing::NgramHash};
use atlas_testkit::ok;

const LAYERS: [usize; 2] = [1, 14];
const CLASSES: u32 = 99_092;
const PAD: u32 = 2;
/// The end-of-sentence token and its class.
const EOS: u32 = 1;

/// The constants of the released model, as the oracle derives them.
fn released() -> NgramHash {
    let config = EngramConfig {
        layer_ids: LAYERS.to_vec(),
        num_embeddings: vec![384_006_168, 384_016_682],
        max_ngram_size: 4,
        vocab_size: 16_000_000,
        n_heads: 8,
        head_dim: 256,
        pad_id: PAD as usize,
        compressed_vocab_size: CLASSES as usize,
    };
    let classes = TokenClasses {
        class_of_token: (0..CLASSES).collect(),
    };
    ok(NgramHash::new(&config, &classes))
}

struct Constants {
    multipliers: Vec<i64>,
    buckets: Vec<u64>,
}

fn constants(hash: &NgramHash, layer: usize) -> Constants {
    Constants {
        multipliers: hash.multipliers[layer].iter().map(|m| *m as i64).collect(),
        buckets: hash.primes[layer].clone(),
    }
}

fn rows(constants: &Constants, pad_class: u32, classes: &[u32]) -> Vec<u64> {
    let tables = EngramHashTables {
        multipliers: &constants.multipliers,
        buckets: &constants.buckets,
        heads: 8,
        pad_class,
    };
    ok(engram_row_indices(tables, classes))
}

/// Classes of the published run and, per position and layer, its rows.
fn published() -> (Vec<u32>, Vec<[Vec<u64>; 2]>) {
    let mut lines = include_str!("engram_rows.txt")
        .lines()
        .filter(|line| !line.starts_with('#'))
        .map(|line| line.split(' ').map(|n| ok(n.parse::<u64>())).collect());
    let mut next = || -> Option<Vec<u64>> { lines.next() };
    let _tokens = next();
    let classes: Vec<u32> = match next() {
        Some(line) => line.into_iter().map(|class| class as u32).collect(),
        None => panic!("the published rows are empty"),
    };
    let rows = classes
        .iter()
        .map(|_| match (next(), next()) {
            (Some(first), Some(second)) => [first, second],
            _ => panic!("a published position has no rows"),
        })
        .collect();
    (classes, rows)
}

#[test]
fn rows_equal_the_official_hash_at_every_position() {
    let hash = released();
    let (classes, published) = published();
    assert_eq!(classes.len(), 20);
    for layer in 0..LAYERS.len() {
        let constants = constants(&hash, layer);
        for (position, expected) in published.iter().enumerate() {
            let found = rows(&constants, PAD, &classes[..=position]);
            assert_eq!(found, expected[layer], "layer {layer}, position {position}");
        }
    }
}

#[test]
fn rows_equal_the_oracle_on_many_texts() {
    let hash = released();
    let mut state = 7_u64;
    let mut classes = Vec::new();
    for position in 0..2_000 {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1);
        // Every seventh token is one of the four lowest ids, eos and pad included.
        let draw = (state >> 33) as u32;
        classes.push(if position % 7 == 3 {
            draw % 4
        } else {
            draw % CLASSES
        });
        for layer in 0..LAYERS.len() {
            assert_eq!(
                rows(&constants(&hash, layer), PAD, &classes),
                hash.rows(layer, &classes)
            );
        }
    }
}

/// Positions of the published run whose rows differ from `candidate`'s.
fn wrong_positions(candidate: impl Fn(&[u32]) -> Vec<u64>) -> Vec<usize> {
    let (classes, published) = published();
    (0..classes.len())
        .filter(|position| candidate(&classes[..=*position]) != published[*position][0])
        .collect()
}

#[test]
fn the_published_rows_tell_wrong_hashes_apart() {
    let hash = released();
    let right = constants(&hash, 0);
    assert!(wrong_positions(|classes| rows(&right, PAD, classes)).is_empty());

    // Another pad changes exactly the positions with fewer than three tokens
    // before them.
    assert_eq!(
        wrong_positions(|classes| rows(&right, EOS, classes)),
        [0, 1, 2]
    );
    // One wrong multiplier changes every position where it meets a class other
    // than zero, whose product is zero with any multiplier.
    let (classes, _) = published();
    for back in 0..4 {
        let mut wrong = constants(&hash, 0);
        wrong.multipliers[back] += 2;
        let met: Vec<usize> = (0..classes.len())
            .filter(|position| *position < back || classes[position - back] != 0)
            .collect();
        assert!(met.len() >= 18);
        assert_eq!(
            wrong_positions(|classes| rows(&wrong, PAD, classes)),
            met,
            "multiplier {back}"
        );
    }
}

#[test]
fn an_eos_inside_the_text_does_not_end_the_look_back() {
    let hash = released();
    let right = constants(&hash, 0);
    let sizes: Vec<i64> = right.buckets.iter().map(|bucket| *bucket as i64).collect();
    let offsets: Vec<i64> = hash.offsets[0].iter().map(|row| *row as i64).collect();
    // Qwen4's hash with the same constants, whose look-back stops at an eos.
    let blocking = |stop: u32| {
        let tables = NgramHashTables {
            multipliers: &right.multipliers,
            head_sizes: &sizes,
            head_offsets: &offsets,
            ngram_size: 4,
            eos_token: stop,
        };
        wrong_positions(|classes| {
            let mut padded = vec![PAD; 3];
            padded.extend_from_slice(classes);
            ok(ngram_row_indices(tables, &padded))
        })
    };
    let (classes, _) = published();
    assert_eq!(classes[7..9], [EOS, EOS]);
    assert_eq!(classes[14], EOS);
    // Every position whose n-grams reach over an eos to another token. The
    // two eos in a row hide each other from position 10.
    assert_eq!(blocking(EOS), [8, 9, 15, 16]);
}

#[test]
fn malformed_tables_are_refused() {
    let tables = |multipliers, buckets, heads| EngramHashTables {
        multipliers,
        buckets,
        heads,
        pad_class: PAD,
    };
    let refused = |tables, classes: &[u32]| engram_row_indices(tables, classes).is_err();
    assert!(!refused(tables(&[3, 5], &[7, 11], 2), &[1]));
    assert!(refused(tables(&[3, 5], &[7, 11], 2), &[]));
    assert!(refused(tables(&[3], &[], 2), &[1]));
    assert!(refused(tables(&[3, 5], &[7, 11, 13], 2), &[1]));
    assert!(refused(tables(&[3, 5], &[], 0), &[1]));
    assert!(refused(tables(&[3, 5], &[7, 0], 2), &[1]));
    assert!(refused(tables(&[3, 5], &[u64::MAX, 7], 2), &[1]));
    assert!(refused(tables(&[i64::MAX, 5], &[7, 11], 2), &[2]));
}
