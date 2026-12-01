use std::collections::BTreeSet;

use atlas_core::{ActivationId, KvCacheId, TokenId};

#[test]
fn execution_identifiers_preserve_stable_u64_identity() {
    let token = TokenId::new(17);
    let activation = ActivationId::new(29);
    let cache = KvCacheId::new(41);

    assert_eq!(token.value(), 17);
    assert_eq!(activation.value(), 29);
    assert_eq!(cache.value(), 41);
    assert_eq!(format!("{token:?}"), "TokenId(17)");
    assert_eq!(format!("{activation:?}"), "ActivationId(29)");
    assert_eq!(format!("{cache:?}"), "KvCacheId(41)");
    assert!(KvCacheId::new(1) < KvCacheId::new(2));

    let tokens = BTreeSet::from([TokenId::new(3), token, TokenId::new(3)]);
    assert_eq!(
        tokens.into_iter().collect::<Vec<_>>(),
        vec![TokenId::new(3), token]
    );
}
