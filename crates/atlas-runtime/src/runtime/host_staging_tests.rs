use super::routed_bytes_within;

/// Experts of 10 bytes whose allocations take 40, beside experts of 1000 bytes
/// that take 1100: the large ones have the larger footprint, but a store filled
/// with the small ones takes the most.
#[test]
fn a_store_of_unequal_experts_fits_whichever_it_holds() {
    let groups = [(1100, 1000), (40, 10)];
    let store = routed_bytes_within(11_000, &groups);
    assert_eq!(store, 2750);
    for (taken, bytes) in groups {
        assert!(store / bytes * taken <= 11_000);
    }
}

#[test]
fn equal_experts_are_counted_whole() {
    assert_eq!(routed_bytes_within(11_000, &[(40, 10); 3]), 2750);
    assert_eq!(routed_bytes_within(79, &[(40, 10); 3]), 10);
    assert_eq!(routed_bytes_within(79, &[]), 79);
}
