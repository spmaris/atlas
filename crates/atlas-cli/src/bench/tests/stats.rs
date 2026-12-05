use crate::bench::stats::{fnv1a, hex, latency_stats, percentile, tokens_per_second};

#[test]
fn an_empty_sample_has_no_statistics() {
    assert_eq!(percentile(&[], 50), None);
    assert_eq!(latency_stats(&[]), None);
    assert_eq!(tokens_per_second(&[]), None);
}

#[test]
fn one_element_is_every_statistic() {
    let stats = latency_stats(&[7.0]);
    let stats = match stats {
        Some(value) => value,
        None => panic!("one element has statistics"),
    };
    assert_eq!(
        (stats.mean, stats.p50, stats.p90, stats.p99, stats.max),
        (7.0, 7.0, 7.0, 7.0, 7.0)
    );
}

#[test]
fn percentiles_are_nearest_rank_on_an_unsorted_sample() {
    let values: Vec<f64> = (1..=10).rev().map(f64::from).collect();
    let stats = match latency_stats(&values) {
        Some(value) => value,
        None => panic!("ten elements have statistics"),
    };
    assert_eq!(stats.mean, 5.5);
    assert_eq!(stats.p50, 5.0);
    assert_eq!(stats.p90, 9.0);
    assert_eq!(stats.p99, 10.0);
    assert_eq!(stats.max, 10.0);
    let hundred: Vec<f64> = (1..=100).map(f64::from).collect();
    assert_eq!(percentile(&hundred, 99), Some(99.0));
    assert_eq!(percentile(&hundred, 100), Some(100.0));
    assert_eq!(percentile(&hundred, 0), Some(1.0));
}

#[test]
fn tokens_per_second_divides_the_count_by_the_summed_latency() {
    assert_eq!(tokens_per_second(&[500.0, 500.0]), Some(2.0));
    assert_eq!(tokens_per_second(&[0.0]), None);
}

#[test]
fn fnv1a_matches_known_values() {
    assert_eq!(fnv1a(&[]), 0xcbf2_9ce4_8422_2325);
    // FNV-1a 64 of the eight zero bytes of the little-endian word 0.
    assert_eq!(fnv1a(&[0]), 0xa8c7_f832_281a_39c5);
    assert_ne!(fnv1a(&[1, 2]), fnv1a(&[2, 1]));
    assert_eq!(hex(0xabc), "0000000000000abc");
}
