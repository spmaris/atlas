use atlas_core::TensorId;

use super::embedding_rows::EmbeddingRowCache;

#[test]
fn a_cached_row_is_returned_and_other_keys_miss() {
    let cache = EmbeddingRowCache::with_bound(4);
    cache.insert(TensorId::new(1), 7, &[1, 2, 3]);
    assert_eq!(cache.get(TensorId::new(1), 7), Some(vec![1, 2, 3]));
    assert_eq!(cache.get(TensorId::new(1), 8), None);
    assert_eq!(cache.get(TensorId::new(2), 7), None);
}

#[test]
fn an_insert_past_the_bound_clears_the_cache_first() {
    let cache = EmbeddingRowCache::with_bound(2);
    cache.insert(TensorId::new(1), 0, &[0]);
    cache.insert(TensorId::new(1), 1, &[1]);
    cache.insert(TensorId::new(1), 1, &[1]);
    assert_eq!(cache.len(), 2);
    cache.insert(TensorId::new(1), 2, &[2]);
    assert_eq!(cache.len(), 1);
    assert_eq!(cache.get(TensorId::new(1), 0), None);
    assert_eq!(cache.get(TensorId::new(1), 2), Some(vec![2]));
}
