use atlas_core::WeightGroupId;

use super::weight_eviction::Tier;
use super::weight_ordering::{EvictionOrder, HALF_LIFE_DECISIONS, decayed_key_after_use};

fn id(value: u64) -> WeightGroupId {
    WeightGroupId::new(value)
}

fn direct_value(uses: &[u64], now: u64) -> f64 {
    uses.iter()
        .map(|&at| ((at as f64 - now as f64) / HALF_LIFE_DECISIONS).exp2())
        .sum()
}

fn key_of(uses: &[u64]) -> u64 {
    uses.iter()
        .fold(0, |key, &at| decayed_key_after_use(key, at))
}

#[test]
fn key_order_equals_direct_decayed_value_order_at_every_now() {
    let histories: [&[u64]; 5] = [
        &[1, 2, 3, 4, 5, 6, 7, 8],
        &[900],
        &[10, 400, 800],
        &[300, 301],
        &[1000],
    ];
    let keys: Vec<u64> = histories.iter().map(|h| key_of(h)).collect();
    for now in [1000_u64, 1200, 2000, 5000] {
        let mut by_key: Vec<usize> = (0..histories.len()).collect();
        by_key.sort_by_key(|&i| keys[i]);
        let mut by_value: Vec<usize> = (0..histories.len()).collect();
        by_value.sort_by(|&a, &b| {
            direct_value(histories[a], now).total_cmp(&direct_value(histories[b], now))
        });
        assert_eq!(by_key, by_value, "order at now = {now}");
    }
}

#[test]
fn frequent_old_use_loses_to_one_recent_use_after_enough_half_lives() {
    let frequent = key_of(&[1, 1, 1, 1, 1, 1, 1, 1]);
    let recent = decayed_key_after_use(0, 1000);
    assert!(frequent > recent, "the frequent group still outranks it");
    let recent_late = decayed_key_after_use(0, 1040);
    assert!(
        frequent < recent_late,
        "the frequent group has decayed below it"
    );
}

#[test]
fn never_used_sorts_first_and_ties_break_by_id() {
    let mut order = EvictionOrder::default();
    for group in [id(3), id(1), id(2)] {
        order.index(Tier::Device, group);
    }
    order.record_decision([id(2)]);
    let sorted: Vec<_> = order.indexed(Tier::Device).iter().map(|e| e.1).collect();
    assert_eq!(sorted, vec![id(1), id(3), id(2)]);
    order.record_decision([id(1), id(3)]);
    let sorted: Vec<_> = order.indexed(Tier::Device).iter().map(|e| e.1).collect();
    assert_eq!(sorted, vec![id(2), id(1), id(3)]);
}

#[test]
fn a_decision_without_routed_groups_does_not_advance_the_clock() {
    let mut order = EvictionOrder::default();
    order.record_decision([]);
    order.record_decision([id(7)]);
    assert_eq!(order.key(id(7)), decayed_key_after_use(0, 1));
}

#[test]
fn keys_are_finite_and_nonzero_after_extreme_use_counts() {
    let mut key = 0;
    for at in 1..=100_000_u64 {
        key = decayed_key_after_use(key, at);
    }
    assert!(f64::from_bits(key).is_finite() && key > 0);
}

#[test]
fn decayed_frequency_evicts_the_rarely_used_group_where_lru_evicts_the_older_one() {
    let (often, once) = (id(1), id(2));
    let mut recency = EvictionOrder::default();
    let mut decayed = EvictionOrder::default();
    for order in [&mut recency, &mut decayed] {
        order.index(Tier::Device, often);
        order.index(Tier::Device, once);
    }
    for _ in 0..5 {
        recency.touch_recency(often);
        decayed.record_decision([often]);
    }
    recency.touch_recency(once);
    decayed.record_decision([once]);
    let first = |order: &EvictionOrder| order.indexed(Tier::Device).iter().next().map(|e| e.1);
    assert_eq!(first(&recency), Some(often));
    assert_eq!(first(&decayed), Some(once));
}

#[test]
fn replayed_uses_leave_the_keys_of_the_same_uses_made_in_order() {
    let (a, b) = (id(1), id(2));
    let mut in_order = EvictionOrder::default();
    in_order.record_decision([a]);
    for (first, second) in [([a], [b]), ([b], [a])] {
        in_order.record_decision(first);
        in_order.record_decision(second);
    }
    let mut replayed = EvictionOrder::default();
    replayed.record_decision([a]);
    replayed.defer_use_times();
    for (group, at) in [(b, 3), (a, 5), (a, 2), (b, 4)] {
        replayed.replay_at = Some(at);
        replayed.record_decision([group]);
    }
    replayed.replay_at = None;
    replayed.replay_deferred();
    assert_eq!(replayed.clock(), in_order.clock());
    for group in [a, b] {
        assert_eq!(replayed.key(group), in_order.key(group));
    }
}
